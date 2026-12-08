"""Typer interface preserving the deployed CUDA policy and SIAM option names."""

import os
from typing import Annotated

import typer

app = typer.Typer(
    add_completion=False,
    pretty_exceptions_enable=False,
    context_settings={"help_option_names": ["-h", "--help"]},
)
MIN_FREE_GIB = 6


@app.command()
def main(
    input: Annotated[str, typer.Option("-i", "--input", help="3D NIfTI image or input directory")],
    output: Annotated[str | None, typer.Option("-o", "--output", help="Absolute output directory or suffix")] = None,
    device: Annotated[str, typer.Option("-device", "--device")] = "cuda",
    verbose: Annotated[bool, typer.Option("--verbose")] = False,
    model: Annotated[int, typer.Option("-m", "--model", help="Model ID; 3 aliases 0 (v0.3)")] = 0,
    nb_fold: Annotated[int, typer.Option("-n", "--nb_fold", min=0, max=5)] = 0,
    region: Annotated[str, typer.Option("-r", "--region")] = "all",
    lowres: Annotated[bool, typer.Option("--lowres")] = False,
    save_proba: Annotated[bool, typer.Option("--save_proba")] = False,
    regroup_regions: Annotated[bool, typer.Option("--regroup_regions")] = False,
    voxelsize: Annotated[float, typer.Option("-voxelsize", "--voxelsize")] = 0,
    nbworker: Annotated[int, typer.Option("-nbworker", "--nbworker", min=1)] = 4,
    hr: Annotated[bool, typer.Option("--HR")] = False,
):
    """Segment it all. CUDA only; weights must be prepared before inference."""
    import torch

    try:
        selected = torch.device(device)
    except (ValueError, RuntimeError) as error:
        raise typer.BadParameter(str(error)) from error
    if selected.type != "cuda":
        raise typer.BadParameter("inference requires -device cuda or cuda:N")
    if not torch.cuda.is_available():
        raise typer.BadParameter("CUDA unavailable; inference was not started")
    if selected.index is None:
        selected = torch.device("cuda", torch.cuda.current_device())
    if selected.index >= torch.cuda.device_count():
        raise typer.BadParameter(f"{selected} is not visible to this process")
    free, _ = torch.cuda.mem_get_info(selected)
    if free < MIN_FREE_GIB * 1024**3:
        raise typer.BadParameter(f"{selected} has {free / 1024**3:.2f} GiB free; {MIN_FREE_GIB} GiB required")
    # Apply to worker processes too; missing assets must never trigger network I/O.
    os.environ["SIAM_OFFLINE"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    from SIAMpred.nn_prediction import nn_predict
    from SIAMpred.paths import parse_region_list

    typer.echo(f"siam-segment: running on {selected} ({free / 1024**3:.2f} GiB free).")
    nn_predict(
        input,
        output,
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
