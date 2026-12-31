"""Shared frame selection for multi-view calibration evaluation."""
from __future__ import annotations

import numpy as np

GT_PER_FRAME_KEYS = ("R_c2w", "g_roll", "g_pitch", "g_vfov", "g_focal")


def slice_gt(gt_all: dict, sel):
    """Select the ground-truth fields corresponding to this view count from the union of frames."""
    out = dict(gt_all)
    for k in GT_PER_FRAME_KEYS:
        v = gt_all.get(k)
        if isinstance(v, list):
            out[k] = [v[i] for i in sel]
    return out


def build_view_frame_plan(test_view_counts, frame_sampling, view_frame_mode, frame_grid,
                          n_frames_total=81):
    """Return the sorted union of frame IDs and each view count's indices into that union."""
    grid = frame_grid if frame_grid and frame_grid > 0 else max(test_view_counts)
    last = n_frames_total - 1

    def ids_of(n):
        if frame_sampling != "linspace":
            return list(range(n))
        if view_frame_mode == "spread":
            return np.linspace(0, last, n, dtype=int).tolist()
        return np.linspace(0, last, grid, dtype=int).tolist()[:n]

    per_n = {n: ids_of(n) for n in test_view_counts
             if n <= grid or view_frame_mode == "spread"}
    union = sorted({f for v in per_n.values() for f in v})
    pos = {f: i for i, f in enumerate(union)}
    return union, {n: [pos[f] for f in v] for n, v in per_n.items()}
