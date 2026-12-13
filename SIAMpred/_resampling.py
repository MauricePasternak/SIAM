"""Exact 1 mm ↔ 0.5 mm specializations for SIAM's nnU-Net plans."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from nnunetv2.utilities.plans_handling.plans_handler import ConfigurationManager
from scipy import ndimage
from torch.nn import functional as F


def _cubic_double(data):
    """Evaluate the same SciPy cubic spline in parallel, with no seams between slabs."""
    result = np.empty((len(data), *(2 * n for n in data.shape[1:])), dtype=data.dtype)
    workers = min(torch.get_num_threads(), 8, result.shape[1])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for image, output in zip(data, result):
            # Match scipy.ndimage.zoom(mode='nearest', grid_mode=True): 12 edge
            # samples before the global spline filter, then (i + .5) / 2 - .5.
            pad = 12
            coeff = ndimage.spline_filter(np.pad(image, pad, mode='edge'), order=3, mode='nearest')
            tasks = []
            start = 0
            for slab in np.array_split(output, workers):
                offset = (pad - 0.25 + start / 2, pad - 0.25, pad - 0.25)
                tasks.append(pool.submit(
                    ndimage.affine_transform, coeff, (0.5, 0.5, 0.5), offset,
                    output_shape=slab.shape, output=slab, order=3, mode='nearest', prefilter=False,
                ))
                start += len(slab)
            for task in tasks:
                task.result()
            # skimage.resize clips cubic overshoot to the input channel range.
            np.clip(output, image.min(), image.max(), out=output)
    return result


def _labels_double(data):
    """Interpolate indicators, not label IDs, matching batchgenerators' nearest tie rule."""
    labels = torch.from_numpy(np.ascontiguousarray(data))[None]
    nearest = F.interpolate(labels, scale_factor=2, mode='nearest')
    best = torch.zeros_like(nearest)
    winner = torch.zeros_like(nearest)
    # At 2x the per-axis weights are 1/4 and 3/4, so even float32 represents
    # every possible indicator score exactly. Keep only one class at a time.
    for label in np.unique(data):
        score = F.interpolate((labels == label).float(), scale_factor=2, mode='trilinear', align_corners=False)
        take = (score > best) | ((score == best) & (nearest == label))
        winner.masked_fill_(take, float(label))
        torch.maximum(best, score, out=best)
    return winner[0].numpy()


def _logits_half(data):
    """Half-grid trilinear sampling is the mean of each disjoint 2×2×2 block."""
    logits = torch.as_tensor(data)
    channels, depth, height, width = logits.shape
    result = torch.empty((channels, depth // 2, height // 2, width // 2), dtype=logits.dtype)
    for src, dst in zip(logits, result):
        # Independent slice pairs can be pooled in parallel as channels. Match
        # SciPy's double accumulation, skimage's float32 result, then nnU-Net's half.
        pairs = src.reshape(-1, 2, height, width)
        dst.copy_(F.avg_pool3d(pairs.double(), 2).squeeze(1).float())
    return result.numpy()


class HalfMillimeterConfiguration(ConfigurationManager):
    """Keep the original resampler for any other plan, spacing, shape or dtype."""

    def _specialize(self, key, original, fast, order, *, is_seg=False, down=False):
        expected = dict(order=order, is_seg=is_seg, order_z=0, force_separate_z=None)
        if (self.configuration[key] != 'resample_data_or_seg_to_shape'
                or self.configuration[key + '_kwargs'] != expected):
            return original

        def resample(data, new_shape, current_spacing, new_spacing):
            if down:
                native_shape, model_shape = new_shape, data.shape[1:]
                native_spacing, model_spacing = new_spacing, current_spacing
                supported = data.dtype in (torch.float16, np.float16)
            else:
                native_shape, model_shape = data.shape[1:], new_shape
                native_spacing, model_spacing = current_spacing, new_spacing
                supported = data.dtype == np.float32
            if (supported and tuple(native_spacing) == (1, 1, 1) and tuple(model_spacing) == (0.5, 0.5, 0.5)
                    and tuple(model_shape) == tuple(2 * n for n in native_shape)):
                return fast(data)
            return original(data, new_shape, current_spacing, new_spacing)

        return resample

    @property
    def resampling_fn_data(self):
        return self._specialize('resampling_fn_data', super().resampling_fn_data, _cubic_double, 3)

    @property
    def resampling_fn_seg(self):
        return self._specialize('resampling_fn_seg', super().resampling_fn_seg, _labels_double, 1, is_seg=True)

    @property
    def resampling_fn_probabilities(self):
        return self._specialize('resampling_fn_probabilities', super().resampling_fn_probabilities,
                                _logits_half, 1, down=True)
