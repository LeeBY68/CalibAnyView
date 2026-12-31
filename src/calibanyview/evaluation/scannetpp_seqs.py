"""Enumerate ScanNet++ clips and sample them by lens and baseline."""

import json
from pathlib import Path

import numpy as np

from .sequences import read_mp4_frames, seq_vfov_deg, stratified_select as _stratified_select


# ---------------------------------------------------------------------------
# Dataset enumeration
# ---------------------------------------------------------------------------

def enumerate_scannetpp_seqs(data_dir: Path):
    """Expand ScanNet++ scene metadata into individual video records."""
    data_dir = Path(data_dir)
    meta_dir  = data_dir / "meta-test"
    pose_dir  = data_dir / "pose-test"
    video_dir = data_dir / "videos-test"
    if not meta_dir.is_dir():
        raise FileNotFoundError(f"{meta_dir} not found — expected scannetpp-mv layout")

    seqs = []
    for meta_path in sorted(meta_dir.glob("*.json")):
        with open(meta_path) as f:
            groups = json.load(f)
        for g_idx, group in enumerate(groups):
            for v in group["videos"]:
                video_stem = v["video"]
                pose_stem  = v["pose"]
                seqs.append({
                    "type": v["cam_id"],
                    "pano_stem": v["scene"],
                    "group_idx": g_idx,
                    "frames": tuple(group.get("frames", [0, 80])),
                    "video_stem": video_stem,
                    "pose_stem":  pose_stem,
                    "video_path": video_dir / f"{video_stem}.mp4",
                    "pose_path":  pose_dir / f"{pose_stem}.npy",
                    "meta":       v,
                    "scene":    v["scene"],
                    "lens":     v["lens"],
                    "img_size": tuple(v["img_size"]),
                    "baseline_med_m": float(v.get("baseline_med_m", float("nan"))),
                    "baseline_max_m": float(v.get("baseline_max_m", float("nan"))),
                })
    return seqs


#
_BASELINE_BANDS = ((0.10, "b<10cm"), (0.50, "b10-50cm"), (float("inf"), "b>50cm"))


def seq_baseline_band(seq):
    b = seq.get("baseline_max_m", float("nan"))
    if b != b:                      # NaN
        return "b?"
    for hi, name in _BASELINE_BANDS:
        if b < hi:
            return name
    return "b?"


_VFOV_BANDS = ((90.0, "50-90"), (120.0, "90-120"), (float("inf"), "120-180"))


def seq_fov_band(seq):
    """Bin ground-truth vertical field of view for stratification."""
    d = seq_vfov_deg(seq)
    if d is None:
        return "fov?"
    for hi, name in _VFOV_BANDS:
        if d < hi:
            return name
    return "fov?"


def seq_stratum(seq):
    """Return the dataset-specific stratification key for a sequence."""
    return f"{seq_fov_band(seq)}/{seq_baseline_band(seq)}"


def stratified_select(quant_seqs, n):
    """Sample sequences using this dataset's strata."""
    return _stratified_select(quant_seqs, n, seq_stratum)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

QUANT_TYPES = ("OPENCV_FISHEYE",)


def select_quant_seqs(data_dir, num_sequences, seq_sampling="stratified", seed=42):
    """Select quantitative sequences using a fixed manifest or the requested sampler."""
    seqs = enumerate_scannetpp_seqs(Path(data_dir))
    quant_seqs = [s for s in seqs if s["type"] in QUANT_TYPES]

    num_to_test = (len(quant_seqs) if num_sequences == -1
                   else min(num_sequences, len(quant_seqs)))

    if seq_sampling == "head":
        sel = quant_seqs[:num_to_test]
    elif seq_sampling == "random":
        import random as _random
        _idx = sorted(_random.Random(seed).sample(range(len(quant_seqs)), num_to_test))
        sel = [quant_seqs[i] for i in _idx]
    else:  # stratified
        sel = stratified_select(quant_seqs, num_to_test)
    return sel, quant_seqs
