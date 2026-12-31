"""Frame decoding and shared sequence-sampling helpers."""

import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


def read_mp4_frames(video_path: Path, frame_ids):
    """Read requested frame IDs in order and return uint8 RGB arrays of shape (H, W, 3)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    frames = []
    for fid in frame_ids:
        if fid >= total or fid < 0:
            cap.release()
            raise ValueError(f"frame_id {fid} out of range [0,{total})")
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fid))
        ret, frame = cap.read()
        if not ret:
            frame = np.zeros((h, w, 3), dtype=np.uint8)
        else:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
    cap.release()
    return frames, h, w


def seq_vfov_deg(seq):
    """Convert ground-truth FoV from radians to degrees."""
    meta = seq.get("meta") or {}
    v = meta.get("vfov")
    return None if v is None else math.degrees(float(v))


def stratified_select(quant_seqs, n, seq_stratum):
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
        got = []
        step = len(pool) / need
        for s in [pool[int(i * step)] for i in range(need)] + pool:
            if len(got) >= need:
                break
            if s["pano_stem"] in used_pano:
                continue
            got.append(s)
            used_pano.add(s["pano_stem"])
        #
        if len(got) < need:
            picked = {id(x) for x in got}
            rest = [x for x in pool if id(x) not in picked]
            k_need = need - len(got)
            if rest and k_need > 0:
                st = len(rest) / k_need
                got.extend(rest[int(i * st)] for i in range(k_need))
        sel.extend(got)

    if len(sel) < n:
        picked = {id(s) for s in sel}
        for s in quant_seqs:
            if len(sel) >= n:
                break
            if id(s) not in picked:
                sel.append(s)
    return sel
