"""Enumerate Aria clips and sample them by device and stream."""

import json
from pathlib import Path

import numpy as np

from .sequences import read_mp4_frames, seq_vfov_deg, stratified_select as _stratified_select


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

def enumerate_aria_seqs(data_dir: Path, streams=("214-1",)):
    """Expand per-stream JSON metadata into individual Aria clip records."""
    meta_dir  = data_dir / "meta-test"
    pose_dir  = data_dir / "pose-test"
    video_dir = data_dir / "videos-test"
    if not meta_dir.is_dir():
        raise FileNotFoundError(f"{meta_dir} not found — expected aria-mv layout")

    keep = set(streams) if streams else None
    seqs = []
    for meta_path in sorted(meta_dir.glob("*.json")):
        pano_stem = meta_path.stem.rsplit("_", 1)[0]
        with open(meta_path) as f:
            groups = json.load(f)
        for g_idx, group in enumerate(groups):
            for v in group["videos"]:
                if keep is not None and v.get("stream") not in keep:
                    continue
                video_stem = v["video"]
                pose_stem  = v["pose"]
                seqs.append({
                    "type": v["cam_id"],
                    "pano_stem": pano_stem,
                    "group_idx": g_idx,
                    "frames": tuple(group.get("frames", [0, 80])),
                    "video_stem": video_stem,
                    "pose_stem":  pose_stem,
                    "video_path": video_dir / f"{video_stem}.mp4",
                    "pose_path":  pose_dir / f"{pose_stem}.npy",
                    "meta":       v,
                    "stream":   v["stream"],
                    "device":   v["device"],
                    "img_size": tuple(v["img_size"]),
                })
    return seqs


def seq_stratum(seq):
    """Return the dataset-specific stratification key for a sequence."""
    return f"{seq.get('device', '?')}/{seq.get('stream', '?')}"


def stratified_select(quant_seqs, n):
    """Sample sequences using this dataset's strata."""
    return _stratified_select(quant_seqs, n, seq_stratum)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

QUANT_TYPES = ("fisheye624",)


def select_quant_seqs(data_dir, num_sequences, seq_sampling="stratified", seed=42,
                      streams=("214-1",), subset_json=None):
    """Select quantitative sequences using a fixed manifest or the requested sampler."""
    seqs = enumerate_aria_seqs(Path(data_dir), streams=tuple(streams))
    quant_seqs = [s for s in seqs if s["type"] in QUANT_TYPES]

    if subset_json:
        with open(subset_json) as f:
            sub = json.load(f)
        want = list(sub["video_stems"])
        have = {s["video_stem"]: s for s in quant_seqs}
        miss = [w for w in want if w not in have]
        if miss:
            raise SystemExit(
                f"Subset {subset_json} contains {len(miss)}/{len(want)} unknown sequence IDs: {miss[:3]}. Selected streams: {list(streams)}.")
        return [have[w] for w in want], quant_seqs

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
