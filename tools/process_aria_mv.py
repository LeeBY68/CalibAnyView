#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Convert local Aria ADT recordings to aligned MP4 clips, poses and Fisheye624 metadata."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

GT_MODEL = "fisheye624"


def get_provider(seq_dir):
    from projectaria_tools.projects.adt import (
        AriaDigitalTwinDataPathsProvider, AriaDigitalTwinDataProvider)
    paths = AriaDigitalTwinDataPathsProvider(str(seq_dir)).get_datapaths()
    return AriaDigitalTwinDataProvider(paths)


def rot_pt(u, v, W, H, k):
    """Rotate a pixel by k clockwise quarter turns with the discrete pixel-index convention."""
    for _ in range(k % 4):
        u, v = (H - 1 - v), u
        W, H = H, W
    return u, v


def transform_fisheye624_cw90(params15, k, side):
    """Rotate Fisheye624 intrinsics by k clockwise quarter turns and recenter the principal point."""
    p = [float(x) for x in params15]
    p1, p2 = p[9], p[10]
    s1, s2, s3, s4 = p[11], p[12], p[13], p[14]
    for _ in range(k % 4):
        p1, p2 = -p2, p1
        s1, s2, s3, s4 = -s3, -s4, s1, s2
    out = list(p)
    out[1] = side / 2.0
    out[2] = side / 2.0          # cy
    out[9], out[10] = p1, p2
    out[11], out[12], out[13], out[14] = s1, s2, s3, s4
    return out


def gt_project(cal, bearing, W, H, k, sx, sy):
    """Project a camera-frame bearing into the rotated and centered image."""
    p = cal.project(np.asarray(bearing, dtype=float))
    if p is None:
        return None
    ur, vr = rot_pt(float(p[0]), float(p[1]), W, H, k)
    return ur - sx, vr - sy


def measure_vfov(gt_params15_out, side):
    """Return the angle in radians between the top and bottom rays through the principal point."""
    from projectaria_tools.core import calibration as _C
    cam = _C.CameraProjection(_C.FISHEYE624, np.asarray(gt_params15_out, dtype=float))
    c = side / 2.0
    d_top = cam.unproject(np.array([c, 0.5]))
    d_bot = cam.unproject(np.array([c, side - 0.5]))
    if d_top is None or d_bot is None:
        return float("nan")
    d_top = np.asarray(d_top, dtype=float); d_top /= np.linalg.norm(d_top)
    d_bot = np.asarray(d_bot, dtype=float); d_bot /= np.linalg.norm(d_bot)
    return float(math.acos(float(np.clip(d_top @ d_bot, -1.0, 1.0))))


def choose_k_from_gcam(g_cam):
    """Choose the clockwise quarter turns that put gravity closest to image down."""
    best_k, best_dot = 0, -9
    for k in range(4):
        gx, gy = rotate_gvec(g_cam[0], g_cam[1], k)
        n = math.hypot(gx, gy) + 1e-9
        dot = gy / n
        if dot > best_dot:
            best_dot, best_k = dot, k
    return best_k


def rotate_gvec(x, y, k):
    """Rotate an image-plane vector with the same clockwise quarter turns as the image."""
    for _ in range(k % 4):
        x, y = -y, x
    return x, y


def rotate_image(arr, k):
    """Rotate RGB data by k clockwise quarter turns."""
    return np.rot90(arr, k=-k, axes=(0, 1)).copy()


def rotate_intr(cx, cy, W, H, k):
    """Return principal point and image dimensions after k clockwise quarter turns."""
    for _ in range(k % 4):
        cx, cy = (H - 1 - cy), cx
        W, H = H, W
    return cx, cy, W, H


def R_img_rot(k):
    """Return the camera-basis rotation. Update pose with R_c2w @ R_img_rot(k)."""
    th = -k * math.pi / 2
    c, s = math.cos(th), math.sin(th)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def center_pp_square(arr, cx, cy, W, H):
    """Sample the largest even-sided square centered at the principal point without resizing."""
    from PIL import Image
    half = int(math.floor(min(cx, W - cx, cy, H - cy)))
    side = 2 * half
    sx, sy = cx - side / 2.0, cy - side / 2.0
    a, b, c = 1.0, 0.0, sx
    d, e, f = 0.0, 1.0, sy
    img = Image.fromarray(arr)
    out = img.transform((side, side), Image.AFFINE, (a, b, c, d, e, f),
                        resample=Image.BICUBIC)
    return np.asarray(out), side, side / 2.0, side / 2.0, sx, sy


def build_windows(n_frames, N, stride, frame_step, max_windows=None):
    """Build nonoverlapping windows with the requested frame spacing."""
    base = list(range(0, n_frames, frame_step))
    span = (N - 1) * stride
    wins = []
    i = 0
    while i + span < len(base):
        wins.append([base[i + j * stride] for j in range(N)])
        i += N * stride
        if max_windows and len(wins) >= max_windows:
            break
    return wins


def process_stream(gt, seq_name, sid_str, args, variants):
    """Decode and center each source frame once, then write the requested cropped variants."""
    from projectaria_tools.core.stream_id import StreamId
    sid = StreamId(sid_str)
    cal = gt.get_aria_camera_calibration(sid)
    W, H = [int(x) for x in cal.get_image_size()]
    fx, fy = [float(x) for x in cal.get_focal_lengths()]
    cx0, cy0 = [float(x) for x in cal.get_principal_point()]
    params15 = [float(x) for x in cal.get_projection_params()]  # [f,cx,cy,k1..k6,p1,p2,s1..s4]
    T_dev_cam = gt.get_aria_transform_device_camera(sid).to_matrix()
    ts = gt.get_aria_device_capture_timestamps_ns(sid)

    _t_lo, _t_hi = gt.get_start_time_ns(), gt.get_end_time_ns()
    _n_all = len(ts)
    ts = [t for t in ts if _t_lo <= t <= _t_hi]
    if len(ts) < _n_all:
        print(f"  [{sid_str}] Pose coverage retained {len(ts)}/{_n_all} frames.")
    if len(ts) < args.N:
        print(f"  [{sid_str}] Skipping stream with fewer than {args.N} valid frames.")
        return [0] * len(variants)

    mid = ts[len(ts) // 2]
    pd = gt.get_aria_3d_pose_by_timestamp_ns(mid).data()
    Twd = pd.transform_scene_device.to_matrix()
    Rwc0 = (Twd @ T_dev_cam)[:3, :3]
    g_cam0 = -Rwc0[1, :]
    k = choose_k_from_gcam(g_cam0)

    _cxk, _cyk, _Wk, _Hk = rotate_intr(cx0, cy0, W, H, k)
    side_full = int(2 * min(_cxk, _Wk - _cxk, _cyk, _Hk - _cyk)) & ~1
    for var in variants:
        var["side_c"] = None
        var["groups"] = []
        tv = var["target_vfov"]
        if not (tv and tv > 0):
            continue
        lo, hi = 64, side_full
        while hi - lo > 2:
            mid_s = ((lo + hi) // 2) & ~1
            v = math.degrees(measure_vfov(transform_fisheye624_cw90(params15, k, mid_s), mid_s))
            if v > tv: hi = mid_s
            else: lo = mid_s
        var["side_c"] = lo
        _v = math.degrees(measure_vfov(transform_fisheye624_cw90(params15, k, lo), lo))
        print(f"  [{sid_str}] {var['name']}: cropped {side_full} to {lo} pixels for target vFoV {tv}° (actual {_v:.2f}°).")

    wins = build_windows(len(ts), args.N, args.stride, args.frame_step, args.max_windows_per_seq)
    for wi, fr_idx in enumerate(wins):
        vname = f"aria_{seq_name}_{sid_str.replace('-', '')}_win{wi:03d}"
        pname = vname
        frames_out = [[] for _ in variants]
        poses = np.zeros((args.N, 3, 4), dtype=np.float32)
        ok = True
        for j, fi in enumerate(fr_idx):
            t = ts[fi]
            img = gt.get_aria_image_by_timestamp_ns(t, sid)
            arr = img.data().to_numpy_array()
            if arr is None or arr.size == 0:
                ok = False; break
            arr = rotate_image(arr, k)
            cxk, cyk, Wk, Hk = rotate_intr(cx0, cy0, W, H, k)
            out, side, cxo, cyo, sx, sy = center_pp_square(arr, cxk, cyk, Wk, Hk)
            for vi, var in enumerate(variants):
                sc = var["side_c"]
                if sc is not None and sc < side:
                    o = (side - sc) // 2
                    frames_out[vi].append(out[o:o + sc, o:o + sc])
                else:
                    frames_out[vi].append(out)
            pdj = gt.get_aria_3d_pose_by_timestamp_ns(t).data()
            Twdj = pdj.transform_scene_device.to_matrix()
            Twcj = Twdj @ T_dev_cam
            Rwc = Twcj[:3, :3] @ R_img_rot(k)
            twc = Twcj[:3, 3]
            poses[j, :3, :3] = Rwc.astype(np.float32)
            poses[j, :3, 3] = twc.astype(np.float32)
        if not ok or len(frames_out[0]) != args.N:
            continue

        for vi, var in enumerate(variants):
            sc = var["side_c"]
            side_eff = sc if (sc is not None and sc < side) else side
            gt_params15_out = transform_fisheye624_cw90(params15, k, side_eff)
            vfov = measure_vfov(gt_params15_out, side_eff)

            if not args.dry_run:
                _write_mp4(var["dirs"]["videos"] / f"{vname}.mp4", frames_out[vi], fps=args.fps)
                np.save(var["dirs"]["pose"] / f"{pname}.npy", poses)

            var["groups"].append({
                "group_id": wi,
                "frames": [0, args.N - 1],
                "motion": "rotation+translation",
                "videos": [{
                    "video": vname,
                    "pose": pname,
                    "cam_id": GT_MODEL,                  # "fisheye624"
                    "gt_params15": gt_params15_out,
                    "img_size": [int(side_eff), int(side_eff)],
                    "vfov": float(vfov),
                    "upright_k": int(k),
                    "stream": sid_str,
                    "device": seq_name.split("_")[-1],
                }],
            })
    if not args.dry_run:
        for var in variants:
            with open(var["dirs"]["meta"] / f"aria_{seq_name}_{sid_str.replace('-', '')}.json", "w") as f:
                json.dump(var["groups"], f, indent=2)
    return [len(var["groups"]) for var in variants]


def _write_mp4(path, frames, fps=10):
    import imageio
    with imageio.get_writer(str(path), fps=fps, codec="libx264",
                            quality=8, macro_block_size=1) as w:
        for fr in frames:
            w.append_data(fr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--subset", default="subset30.txt")
    ap.add_argument("--streams", nargs="+", default=["214-1"])
    ap.add_argument("--N", type=int, default=81,
                    help='Number of frames per output clip.')
    ap.add_argument("--stride", type=int, default=1,
                    help='Spacing between frames within a clip after frame subsampling.')
    ap.add_argument("--frame_step", type=int, default=1,
                    help='Subsampling stride on the source stream.')
    ap.add_argument("--fps", type=int, default=30, help='Playback rate of the exported MP4.')
    ap.add_argument("--target_vfov", type=float, default=0.0,
                    help='Crop to a target vertical field of view in degrees. Use zero to keep the full centered crop.')
    ap.add_argument("--variants", nargs="+", default=None,
                    help='Write several variants as target_vfov:output_dir pairs. Overrides --out and --target_vfov.')
    ap.add_argument("--max_windows_per_seq", type=int, default=0)
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()
    args.max_windows_per_seq = args.max_windows_per_seq or None

    root = Path(args.root)
    if args.variants:
        specs = []
        for v in args.variants:
            tv, sep, od = v.partition(":")
            if not sep or not od:
                ap.error(f"Expected target_vfov:output_dir for --variants, got {v!r}.")
            try:
                tv = float(tv)
            except ValueError:
                ap.error(f"Expected a numeric target vFoV in {v!r}, got {tv!r}.")
            specs.append((tv, Path(od)))
        if len({str(od) for _, od in specs}) != len(specs):
            ap.error("Output directories for --variants must be different.")
    else:
        specs = [(args.target_vfov, Path(args.out))]

    variants = []
    for tv, od in specs:
        dirs = {k: od / f"{k}-test" for k in ("videos", "meta", "pose")}
        if not args.dry_run:
            for d in dirs.values():
                d.mkdir(parents=True, exist_ok=True)
        variants.append({"target_vfov": tv, "dirs": dirs, "out": od,
                         "name": f"vfov{tv:g}" if tv and tv > 0 else "native",
                         "side_c": None, "groups": []})

    subset = [l.strip() for l in open(root / args.subset) if l.strip()]
    print(f"[aria-mv] {len(subset)} sequences, streams={args.streams}, N={args.N}, stride={args.stride}, step={args.frame_step}{' (dry run)' if args.dry_run else ''}")
    for var in variants:
        print(f"  {var['name']}: target vFoV={var['target_vfov'] or 'uncropped'} -> {var['out']}")
    total = [0] * len(variants)
    for si, name in enumerate(subset):
        seq_dir = root / "data" / name
        if not (seq_dir / "video.vrs").exists():
            print(f"  [{si + 1}/{len(subset)}] Skipping {name}: video.vrs is missing."); continue
        gt = get_provider(seq_dir)
        for sid in args.streams:
            ns = process_stream(gt, name, sid, args, variants)
            total = [a + b for a, b in zip(total, ns)]
            print(f"  [{si+1}/{len(subset)}] {name}  {sid}  → "
                  + "  ".join(f"{v['name']}: {n} clips" for v, n in zip(variants, ns)))
    print(f"[aria-mv] Finished{' (dry run)' if args.dry_run else ''}, N={args.N}")
    for var, n in zip(variants, total):
        print(f"  {var['name']}: {n} clips -> {var['out']}")


if __name__ == "__main__":
    main()
