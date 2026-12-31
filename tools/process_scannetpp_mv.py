#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Convert ScanNet++ DSLR images and COLMAP poses to clips with original lens coefficients."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

M_WORLD = np.array([[1.0, 0.0, 0.0],
                    [0.0, 0.0, -1.0],
                    [0.0, 1.0, 0.0]], dtype=np.float64)

EXCLUDE_SCENES = {"a56eda3549"}
SECONDARY_FX_THRESH = 700.0


def quat2R(qw, qx, qy, qz):
    n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    qw, qx, qy, qz = qw / n, qx / n, qy / n, qz / n
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)],
        [2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx)],
        [2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)],
    ], dtype=np.float64)


def read_cameras(cameras_txt):
    """Read the ScanNet++ OPENCV_FISHEYE camera as (W, H, fx, fy, cx, cy, [k1, ..., k4])."""
    for line in open(cameras_txt):
        if line.startswith("#"):
            continue
        t = line.split()
        if len(t) < 12 or t[1] != "OPENCV_FISHEYE":
            continue
        return (float(t[2]), float(t[3]), float(t[4]), float(t[5]),
                float(t[6]), float(t[7]), [float(x) for x in t[8:12]])
    raise ValueError(f"no OPENCV_FISHEYE camera in {cameras_txt}")


def read_images(images_txt):
    """Read COLMAP world-to-camera poses as per-image camera-to-world rotations and centers."""
    out = {}
    lines = [l for l in open(images_txt) if not l.startswith("#")]
    for pose_line in lines[0::2]:
        t = pose_line.split()
        if len(t) < 10:
            continue
        qw, qx, qy, qz = map(float, t[1:5])
        tx, ty, tz = map(float, t[5:8])
        name = t[9]
        R_w2c = quat2R(qw, qx, qy, qz)
        R_c2w = R_w2c.T
        C = -R_w2c.T @ np.array([tx, ty, tz], dtype=np.float64)
        out[name] = (R_c2w, C)
    return out


def kb_r(theta, k):
    t2 = theta * theta
    return theta * (1.0 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3]))))


def kb_unproject(u, v, fx, fy, cx, cy, k):
    """Use bisection to unproject pixel coordinates to unit KB bearings."""
    x, y = (u - cx) / fx, (v - cy) / fy
    r_pix = np.hypot(x, y)
    lo = np.zeros_like(r_pix)
    hi = np.full_like(r_pix, np.pi / 2 * 1.05)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        go = kb_r(mid, k) < r_pix
        lo = np.where(go, mid, lo)
        hi = np.where(go, hi, mid)
    th = 0.5 * (lo + hi)
    safe = np.maximum(r_pix, 1e-12)
    s = np.sin(th)
    return np.stack([s * x / safe, s * y / safe, np.cos(th)], axis=-1), th


def measure_vfov_kb(half_h_px, fy, k):
    """Measure vertical FoV in radians from the KB rays through the top and bottom image edges."""
    r_pix = np.array([half_h_px / fy])
    lo, hi = np.zeros(1), np.full(1, np.pi / 2 * 1.05)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        go = kb_r(mid, k) < r_pix
        lo = np.where(go, mid, lo)
        hi = np.where(go, hi, mid)
    return float((lo + hi)[0])          # = 2 * theta = 2 * 0.5*(lo+hi)


def center_pp_geometry(W, H, cx, cy, size):
    """Compute an inscribed square crop centered on the principal point and its output scale."""
    half = int(math.floor(min(cx, W - cx, cy, H - cy)))
    side = 2 * half
    sx, sy = cx - side / 2.0, cy - side / 2.0
    return side, sx, sy, size / side


def center_pp_square_resize(arr, side, sx, sy, size):
    """Use a subpixel affine transform to crop and resize around the principal point."""
    from PIL import Image
    img = Image.fromarray(arr)
    centered = img.transform((side, side), Image.AFFINE, (1, 0, sx, 0, 1, sy),
                             resample=Image.BICUBIC)
    scale = size / side
    resample = Image.BOX if scale < 1 else Image.BILINEAR
    return np.asarray(centered.resize((size, size), resample))


def build_windows(n_frames, N, stride, max_windows=None):
    """Build nonoverlapping windows with the requested frame spacing."""
    span = (N - 1) * stride
    wins, i = [], 0
    while i + span < n_frames:
        wins.append([i + j * stride for j in range(N)])
        i += N * stride
        if max_windows and len(wins) >= max_windows:
            break
    return wins


def _rot_angle_deg(R1, R2):
    """Return the relative rotation angle in degrees."""
    c = (np.trace(R1 @ R2.T) - 1.0) / 2.0
    return math.degrees(math.acos(float(np.clip(c, -1.0, 1.0))))


def build_windows_nojump(Cs, Rs, N, stride, jump_thresh, jump_ang, max_windows=None):
    """Split at position and rotation jumps, then sample windows within the contiguous segments."""
    n = len(Cs)
    breaks = set()
    for j in range(n - 1):
        base = float(np.linalg.norm(Cs[j + 1] - Cs[j]))
        if base > jump_thresh and _rot_angle_deg(Rs[j], Rs[j + 1]) > jump_ang:
            breaks.add(j)
    segs, seg_start = [], 0
    for j in range(n - 1):
        if j in breaks:
            segs.append((seg_start, j + 1))
            seg_start = j + 1
    segs.append((seg_start, n))
    wins = []
    for a, b in segs:
        seg_len = b - a
        sub = build_windows(seg_len, N, stride)
        for w in sub:
            wins.append([a + idx for idx in w])
            if max_windows and len(wins) >= max_windows:
                return wins
    return wins


def _write_mp4(path, frames, fps=10):
    import imageio
    with imageio.get_writer(str(path), fps=fps, codec="libx264",
                            quality=8, macro_block_size=1) as w:
        for fr in frames:
            w.append_data(fr)


# ================================================================ selfcheck
def _rp_from_gcam(g):
    """Convert CV camera-frame gravity to roll and pitch in degrees."""
    P = math.degrees(math.asin(float(np.clip(g[2], -1, 1))))
    R = math.degrees(math.atan2(-g[0], -g[1]))
    return R, P


def selfcheck_gravity(R_c2w_scannet, R_c2w_export):
    """Check that image up from the exported pose agrees with ScanNet++ world Z-up."""
    g_consumer = -R_c2w_export[1, :]
    g_truth = R_c2w_scannet[2, :]
    return float(np.linalg.norm(g_consumer - g_truth)), _rp_from_gcam(g_truth), _rp_from_gcam(g_consumer)


def process_scene(scene, root, args, out_dirs):
    from PIL import Image
    dslr = root / scene / "dslr"
    cam_txt = dslr / "colmap" / "cameras.txt"
    img_txt = dslr / "colmap" / "images.txt"
    img_dir = dslr / "resized_images"
    if not (cam_txt.exists() and img_txt.exists() and img_dir.is_dir()):
        print(f"  Skipping {scene}: missing COLMAP data or resized images.")
        return 0

    W, H, fx, fy, cx, cy, k = read_cameras(cam_txt)
    W, H = int(W), int(H)
    poses = read_images(img_txt)
    lens = "secondary" if fx >= SECONDARY_FX_THRESH else "main"

    on_disk = sorted(p.name for p in img_dir.glob("*.JPG"))
    names = [n for n in on_disk if n in poses]
    if len(names) < args.N:
        print(f"  Skipping {scene}: {len(names)} posed frames, fewer than N={args.N}.")
        return 0

    side, sx, sy, scale = center_pp_geometry(W, H, cx, cy, args.size)
    fx_o, fy_o = fx * scale, fy * scale
    cxy_o = args.size / 2.0
    gt_params = [fx_o, fy_o, cxy_o, cxy_o, k[0], k[1], k[2], k[3]]
    vfov = measure_vfov_kb(args.size / 2.0, fy_o, k)

    Cs = np.array([poses[n][1] for n in names])
    Rs = np.array([poses[n][0] for n in names])          # (n,3,3) R_c2w
    if args.jump_thresh > 0:
        wins = build_windows_nojump(Cs, Rs, args.N, args.stride,
                                    args.jump_thresh, args.jump_ang, args.max_windows_per_seq)
        mode = f"nojump(>{args.jump_thresh*100:.0f}cm&>{args.jump_ang:.0f}°)"
    else:
        wins = build_windows(len(names), args.N, args.stride, args.max_windows_per_seq)
        mode = "full"
    if not wins:
        print(f"  Skipping {scene}: no {mode} window of {args.N} frames from {len(names)} posed frames.")
        return 0

    if args.selfcheck:
        R0, _ = poses[names[0]]
        R0_exp = M_WORLD @ R0
        diff, rp_t, rp_c = selfcheck_gravity(R0, R0_exp)
        print(f"  {scene}  [selfcheck] |g_consumer - g_truth|={diff:.2e}  "
              f"truth(roll,pitch)=({rp_t[0]:.1f},{rp_t[1]:.1f})  "
              f"consumer=({rp_c[0]:.1f},{rp_c[1]:.1f})")
        if diff > 1e-5:
            print(f"  {scene}: gravity transform self-check failed.")

    groups = []
    for wi, fr_idx in enumerate(wins):
        vname = f"scannetpp_{scene}_win{wi:03d}"
        frames_out = []
        pose_arr = np.zeros((args.N, 3, 4), dtype=np.float32)
        ok = True
        for j, fi in enumerate(fr_idx):
            name = names[fi]
            R_c2w, C = poses[name]
            pose_arr[j, :3, :3] = (M_WORLD @ R_c2w).astype(np.float32)
            pose_arr[j, :3, 3] = (M_WORLD @ C).astype(np.float32)
            if not args.dry_run:
                try:
                    arr = np.asarray(Image.open(img_dir / name).convert("RGB"))
                except Exception as e:
                    print(f"  {scene}: unable to read frame {name}: {e}")
                    ok = False
                    break
                frames_out.append(center_pp_square_resize(arr, side, sx, sy, args.size))
        if not ok:
            continue
        if not args.dry_run and len(frames_out) != args.N:
            continue

        Cw = pose_arr[:, :3, 3]
        base = np.linalg.norm(np.diff(Cw, axis=0), axis=1)

        if not args.dry_run:
            _write_mp4(out_dirs["videos"] / f"{vname}.mp4", frames_out, fps=args.fps)
            np.save(out_dirs["pose"] / f"{vname}.npy", pose_arr)

        groups.append({
            "group_id": wi,
            "videos": [{
                "video": vname,
                "pose": vname,
                "cam_id": "OPENCV_FISHEYE",
                "gt_params": gt_params,
                "vfov": float(vfov),
                "img_size": [int(args.size), int(args.size)],
                "scene": scene,
                "lens": lens,
                "N": args.N,
                "stride": args.stride,
                "baseline_med_m": float(np.median(base)),
                "baseline_max_m": float(base.max()),
            }],
        })

    if not args.dry_run and groups:
        with open(out_dirs["meta"] / f"scannetpp_{scene}.json", "w") as f:
            json.dump(groups, f, indent=2)
    print(f"  {scene} {lens}: fx {fx:.1f} -> {fx_o:.1f}, vFoV {math.degrees(vfov):.1f}°, side={side}, cxy={cxy_o:.0f}; {len(groups)} {mode} clips from {len(names)} frames.")
    return len(groups)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scenes", nargs="+", default=None, help='Scene names. Defaults to all scenes under the input root.')
    ap.add_argument("--N", type=int, default=81,
                    help='Number of frames per output clip.')
    ap.add_argument("--stride", type=int, default=1,
                    help='Spacing between frames within a clip after frame subsampling.')
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--fps", type=int, default=16, help='Playback rate of the exported MP4.')
    ap.add_argument("--max_windows_per_seq", type=int, default=0)
    ap.add_argument("--jump_thresh", type=float, default=0.0,
                    help='Split on jumps larger than this distance in meters and --jump_ang. Use zero to disable.')
    ap.add_argument("--jump_ang", type=float, default=30.0,
                    help='Rotation threshold in degrees for jump detection.')
    ap.add_argument("--selfcheck", action="store_true", help='Verify the gravity transform on the first frame of each scene.')
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()
    args.max_windows_per_seq = args.max_windows_per_seq or None

    root = Path(args.root)
    out = Path(args.out)
    out_dirs = {kk: out / f"{kk}-test" for kk in ("videos", "meta", "pose")}
    if not args.dry_run:
        for d in out_dirs.values():
            d.mkdir(parents=True, exist_ok=True)

    if args.scenes:
        scenes = args.scenes
    else:
        scenes = sorted(p.name for p in root.iterdir()
                        if p.is_dir() and (p / "dslr" / "colmap" / "cameras.txt").exists())
    scenes = [s for s in scenes if s not in EXCLUDE_SCENES]

    jmode = f"nojump(>{args.jump_thresh*100:.0f}cm&>{args.jump_ang:.0f}°)" if args.jump_thresh > 0 else "full"
    print(f"[scannetpp-mv] {len(scenes)} scenes, N={args.N}, stride={args.stride}, size={args.size}, {jmode}{' (dry run)' if args.dry_run else ''}")
    total = 0
    for si, scene in enumerate(scenes):
        print(f"[{si + 1}/{len(scenes)}]", end=" ")
        total += process_scene(scene, root, args, out_dirs)
    print(f"[scannetpp-mv] Finished {total} clips of {args.N} frames{' (dry run)' if args.dry_run else f' -> {out}'}")


if __name__ == "__main__":
    main()
