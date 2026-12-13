"""Typer interface for offline SIAM prediction."""

import os
from contextlib import ExitStack
from typing import Annotated

import typer

from ._nifti import Geometry, resolved_input

app = typer.Typer(
    add_completion=False,
    pretty_exceptions_enable=False,
    context_settings={"help_option_names": ["-h", "--help"]},
)
MIN_FREE_GIB = 6


@app.command()
def main(
    input: Annotated[str, typer.Option("-i", "--input", help="3D NIfTI image or input directory")],
    geometry: Geometry = "auto",
    output: Annotated[str | None, typer.Option("-o", "--output", help="Absolute output directory or suffix")] = None,
    device: Annotated[str, typer.Option("-device", "--device", help="cpu, cuda or cuda:N")] = "cuda",
    verbose: Annotated[bool, typer.Option("--verbose")] = False,
    model: Annotated[int, typer.Option("-m", "--model", help="Model ID; 3 aliases 0 (v0.3)")] = 0,
    nb_fold: Annotated[int, typer.Option("-n", "--nb_fold", min=0, max=5, help="First N folds; 0 uses all")] = 0,
    region: Annotated[str, typer.Option("-r", "--region", help="v4: all, none or comma-separated regions")] = "all",
    lowres: Annotated[bool, typer.Option("--lowres", help="v4: only the first, 1 mm tissue stage")] = False,
    save_proba: Annotated[bool, typer.Option("--save_proba")] = False,
    regroup_regions: Annotated[bool, typer.Option("--regroup_regions")] = False,
    voxelsize: Annotated[float, typer.Option("-voxelsize", "--voxelsize")] = 0,
    nbworker: Annotated[
        int, typer.Option("-nbworker", "--nbworker", min=1, help="Preprocessing/export workers for batches")
    ] = 4,
    hr: Annotated[bool, typer.Option("--HR")] = False,
):
    """Segment it all. Weights must be prepared before inference."""
    import torch

    try:
        selected = torch.device(device)
    except (ValueError, RuntimeError) as error:
        raise typer.BadParameter(str(error)) from error
    if selected.type == "cuda":
        if not torch.cuda.is_available():
            raise typer.BadParameter("CUDA unavailable; use --device cpu for CPU inference")
        if selected.index is None:
            selected = torch.device("cuda", torch.cuda.current_device())
        if selected.index >= torch.cuda.device_count():
            raise typer.BadParameter(f"{selected} is not visible to this process")
        free, _ = torch.cuda.mem_get_info(selected)
        if free < MIN_FREE_GIB * 1024**3:
            raise typer.BadParameter(f"{selected} has {free / 1024**3:.2f} GiB free; {MIN_FREE_GIB} GiB required")
        typer.echo(f"siam: running on {selected} ({free / 1024**3:.2f} GiB free).")
    elif device == "cpu":
        # nnU-Net reads this at import and caps inference threads to it.
        threads = torch.get_num_threads()
        if hasattr(os, "sched_getaffinity"):
            threads = min(threads, len(os.sched_getaffinity(0)))
        os.environ.setdefault("nnUNet_def_n_proc", str(threads))
        typer.echo("siam: running on cpu.")
    else:
        raise typer.BadParameter("use --device cpu, cuda or cuda:N")
    # Apply to worker processes too; missing assets must never trigger network I/O.
    os.environ["SIAM_OFFLINE"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    from SIAMpred.nn_prediction import nn_predict
    from SIAMpred.paths import parse_region_list

    with ExitStack() as inputs:
        def prepare(path):
            try:
                return str(inputs.enter_context(resolved_input(path, geometry)))
            except ValueError as error:
                raise typer.BadParameter(str(error)) from error

        nn_predict(
            input,
            output,
            prepare_input=prepare,
            device=selected,
            num_model=0 if model == 3 else model,
            nb_fold=nb_fold,
            regions=parse_region_list(region),
            lowres=lowres,
            verbose=verbose,
            voxel_size=voxelsize,
            num_process=nbworker,
            save_proba=save_proba,
            save_highres=hr,
            do_merge_regions=regroup_regions,
        )
