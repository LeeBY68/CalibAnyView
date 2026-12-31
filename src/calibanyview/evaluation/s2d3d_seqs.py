"""Enumerate and sample paired Stanford2D3D benchmark sequences."""

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from .sequences import read_mp4_frames


# ---------------------------------------------------------------------------
# Dataset enumeration
# ---------------------------------------------------------------------------

def enumerate_stanford_seqs(data_dir: Path):
    """Expand paired Stanford2D3D metadata into individual video records."""
    data_dir = Path(data_dir)
    if (data_dir / "meta-test").is_dir():
        meta_dir  = data_dir / "meta-test"
        pose_dir  = data_dir / "pose-test"
        video_dir = data_dir / "videos-test"
    else:
        meta_dir  = data_dir / "meta"
        pose_dir  = data_dir / "pose"
        video_dir = data_dir / "videos"

    seqs = []
    for meta_path in sorted(meta_dir.glob("*.json")):
        pano_stem = meta_path.stem
        with open(meta_path) as f:
            groups = json.load(f)
        for g_idx, group in enumerate(groups):
            for v in group["videos"]:
                video_stem = v["video"]
                pose_stem  = v["pose"]
                seqs.append({
                    "type": v.get("cam_id", v.get("type")),
                    "pano_stem": pano_stem,
                    "group_idx": g_idx,
                    "frames": tuple(group.get("frames", [0, 80])),
                    "video_stem": video_stem,
                    "pose_stem":  pose_stem,
                    "video_path": video_dir / f"{video_stem}.mp4",
                    "pose_path":  pose_dir / f"{pose_stem}.npy",
                    "meta":       v,
                })
    return seqs


def seq_vfov_deg(seq):
    """Convert ground-truth FoV to degrees. Legacy records without params already use degrees."""
    meta = seq.get("meta") or {}
    v = meta.get("vfov")
    if v is None:
        return None
    return math.degrees(float(v)) if "params" in meta else float(v)


def seq_stratum(seq):
    """Return the dataset-specific stratification key for a sequence."""
    t = seq["type"]
    if t != "eucm":
        return t
    d = seq_vfov_deg(seq)
    if d is None:
        return "eucm/?"
    return "eucm/" + ("50-90" if d < 90 else "90-120" if d < 120 else "120-180")


def stratified_select(quant_seqs, n):
    """Allocate the requested sequence count across metadata strata."""
    by_s = defaultdict(list)
    for s in quant_seqs:
        by_s[seq_stratum(s)].append(s)

    total = len(quant_seqs)
    raw = {k: n * len(v) / total for k, v in by_s.items()}
    quota = {k: int(v) for k, v in raw.items()}
    short = n - sum(quota.values())
    for k in sorted(raw, key=lambda k: (-(raw[k] - int(raw[k])), k))[:short]:
        quota[k] += 1

    sel, used_pano = [], set()
    for k in sorted(by_s):
        pool, need = by_s[k], quota[k]
        if need <= 0:
            continue
        step = len(pool) / need
        got = []
        for s in [pool[int(i * step)] for i in range(need)] + pool:
            if len(got) >= need:
                break
            if s["pano_stem"] in used_pano:
                continue
            got.append(s)
            used_pano.add(s["pano_stem"])
        sel.extend(got)

    if len(sel) < n:
        picked = {id(s) for s in sel}
        for s in quant_seqs:
            if len(sel) >= n:
                break
            if id(s) not in picked and s["pano_stem"] not in used_pano:
                sel.append(s)
                used_pano.add(s["pano_stem"])
    return sel


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

QUANT_TYPES = ("pinhole", "simple_radial", "radial:1", "eucm")


def select_quant_seqs(data_dir, num_sequences, seq_sampling="stratified", seed=42):
    """Select quantitative sequences using a fixed manifest or the requested sampler."""
    seqs = enumerate_stanford_seqs(Path(data_dir))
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
