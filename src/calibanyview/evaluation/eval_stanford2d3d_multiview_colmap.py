#!/usr/bin/env python3
"""Evaluate colmap on the calibration benchmarks."""
import argparse
import json
import math
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

from importlib import import_module
from ..dependencies import geocalib_dependencies
from .schema import select_from_manifest, write_result

geocalib_dependencies()


def _load_framework(dataset):
    """Load the evaluation helpers for the selected dataset."""
    mod = import_module("." + DATASETS[dataset]["module"], __package__)
    return mod


#
#
_AUTO_BASE = {
    "pinhole":       "SIMPLE_PINHOLE",
    "radial:1":      "SIMPLE_RADIAL",
    "simple_radial": "SIMPLE_RADIAL",
}
_COLMAP_AUTO_MAPS = {
    "auto":     dict(_AUTO_BASE, eucm="SIMPLE_DIVISION"),
    "auto_fe1": dict(_AUTO_BASE, eucm="SIMPLE_RADIAL_FISHEYE"),
    "auto_fe4": dict(_AUTO_BASE, eucm="OPENCV_FISHEYE"),
}
AUTO_CHOICES = sorted(_COLMAP_AUTO_MAPS)

_COLMAP_AUTO_CAMERA_MODEL = _COLMAP_AUTO_MAPS["auto"]


DATASETS = {
    "stanford2d3d": dict(
        module="eval_stanford2d3d_multiview",
        stem="stanford2d3d_multiview",
        enum="enumerate_stanford_seqs",
        quant_types=("pinhole", "simple_radial", "radial:1", "eucm"),
        gt_cams=lambda F, gt, seq, i, H, W, dev: F.build_gt_cams(
            seq["type"], gt["g_focal"][i], 1.0, H, W, H, W,
            gt["k1_hat"], gt["alpha"], gt["beta"], dev),
        groups="by_cam",
        auto_maps=_COLMAP_AUTO_MAPS,
    ),
    "scannetpp": dict(
        module="eval_scannetpp_multiview",
        stem="scannetpp_multiview",
        enum="enumerate_scannetpp_seqs",
        quant_types=("OPENCV_FISHEYE",),
        gt_cams=lambda F, gt, seq, i, H, W, dev: F.build_gt_cams(
            gt["gt_params"], 1.0, H, W, H, W, dev),
        groups="by_lens_baseline",
        auto_maps=None,
    ),
    "aria": dict(
        module="eval_aria_multiview",
        stem="aria_multiview",
        enum="enumerate_aria_seqs",
        # `--data_dir .../aria-mv-v2-rgb102 --streams 214-1`。
        streams=("1201-1", "1201-2"),
        quant_types=("fisheye624",),
        gt_cams=lambda F, gt, seq, i, H, W, dev: F.build_gt_cams(gt, 1.0, dev),
        groups="by_device_stream",
        auto_maps=None,
    ),
}

from geocalib.camera import Radial, SimpleRadial, SimpleDivisional     # noqa: E402
from ..geometry.kb_geocalib_adapter import KannalaBrandtCamera                # noqa: E402

MODE = "colmap_shared"
DEFAULT_COLMAP_PYTHON = sys.executable
WORKER = Path(__file__).parent / "_colmap_worker.py"

#   SIMPLE_RADIAL   vs GeoCalib 1+k₁r²                      max|Δ| = 4.4e-16 ✅
#   SIMPLE_DIVISION vs GeoCalib (1−√(1−4k r²))/(2k r²)      max|Δ| = 1.8e-14 ✅
SUPPORTED_CAMERA_MODELS = ["SIMPLE_PINHOLE", "PINHOLE", "SIMPLE_RADIAL", "RADIAL",
                           "SIMPLE_DIVISION",
                           "SIMPLE_RADIAL_FISHEYE", "OPENCV_FISHEYE"]

def colmap_camera_model_for(args, cam_type, cfg=None):
    """Map Stanford2D3D ground-truth families to COLMAP models when auto is requested."""
    if args.colmap_camera_model not in _COLMAP_AUTO_MAPS:
        return args.colmap_camera_model
    maps = (cfg or {}).get("auto_maps") or {}
    return maps[args.colmap_camera_model].get(cam_type, "SIMPLE_RADIAL")


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

def colmap_to_gc_camera(model_name, params, W, H, device):
    """Convert COLMAP model parameters to the metric camera convention in original-image pixels."""
    p = [float(x) for x in params]
    if model_name == "SIMPLE_PINHOLE":          # f, cx, cy
        fx = fy = p[0]; cx, cy = p[1], p[2]; k1 = k2 = 0.0
    elif model_name == "PINHOLE":               # fx, fy, cx, cy
        fx, fy, cx, cy = p[0], p[1], p[2], p[3]; k1 = k2 = 0.0
    elif model_name == "SIMPLE_RADIAL":         # f, cx, cy, k1
        fx = fy = p[0]; cx, cy = p[1], p[2]; k1 = p[3]; k2 = 0.0
    elif model_name == "RADIAL":                # f, cx, cy, k1, k2
        fx = fy = p[0]; cx, cy = p[1], p[2]; k1, k2 = p[3], p[4]
    elif model_name == "SIMPLE_DIVISION":       # f, cx, cy, k
        fx = fy = p[0]; cx, cy = p[1], p[2]; k1 = p[3]; k2 = 0.0
    elif model_name == "SIMPLE_RADIAL_FISHEYE":  # f, cx, cy, k
        fx = fy = p[0]; cx, cy = p[1], p[2]; k1 = p[3]; k2 = 0.0
    elif model_name == "OPENCV_FISHEYE":         # fx, fy, cx, cy, k1..k4
        fx, fy, cx, cy = p[0], p[1], p[2], p[3]; k1, k2 = p[4], p[5]
    else:
        raise ValueError(f"unsupported COLMAP camera model: {model_name}")

    if model_name in ("SIMPLE_RADIAL_FISHEYE", "OPENCV_FISHEYE"):
        _k = ([k1, k2, p[6], p[7]] if model_name == "OPENCV_FISHEYE"
              else [k1, 0.0, 0.0, 0.0])
        cam = KannalaBrandtCamera(torch.tensor(
            [[float(W), float(H), fx, fy, cx, cy, *_k]],
            dtype=torch.float64, device=device))
    elif model_name == "RADIAL":
        cam = Radial(torch.tensor([[float(W), float(H), fx, fy, cx, cy, k1, k2]],
                                  dtype=torch.float32, device=device))
    elif model_name == "SIMPLE_DIVISION":
        cam = SimpleDivisional(torch.tensor([[float(W), float(H), fx, fy, cx, cy, k1]],
                                            dtype=torch.float32, device=device))
    else:
        cam = SimpleRadial(torch.tensor([[float(W), float(H), fx, fy, cx, cy, k1]],
                                        dtype=torch.float32, device=device))
    return cam, fx, fy, cx, cy


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

def kb_pred_observables(cam, W, H, step=4):
    """Report KB diagnostics without applying additional reconstruction success thresholds."""
    try:
        d = cam._data.reshape(-1)
        fx, fy, cx, cy = (float(d[2]), float(d[3]), float(d[4]), float(d[5]))
        ks = [float(x) for x in d[6:10]]
        corners = [(0.5, 0.5), (W - 0.5, 0.5), (0.5, H - 0.5), (W - 0.5, H - 0.5)]
        th_d_max = max(math.hypot((u - cx) / fx, (v - cy) / fy) for u, v in corners)
        th = np.linspace(1e-9, math.pi / 2, 2048)
        th_d = th * (1.0 + ks[0] * th**2 + ks[1] * th**4 + ks[2] * th**6 + ks[3] * th**8)
        dmono = np.diff(th_d)
        idx = np.searchsorted(th_d, th_d_max)
        idx = int(min(max(idx, 2), len(dmono)))
        nonmono = float((dmono[:idx] <= 0).mean() * 100.0)
        theta_max = float(math.degrees(th[min(idx, len(th) - 1)]))
        return theta_max, nonmono
    except Exception:
        return float("nan"), float("nan")


def _fail(status, n_total):
    return {"ok": False, "status": status, "camera_model": None, "params": None,
            "n_registered": 0, "n_total": n_total, "n_points3d": 0,
            "n_reconstructions": 0, "runtime_s": float("nan"),
            "t_extract_s": float("nan"), "t_match_s": float("nan"),
            "t_map_s": float("nan"), "pycolmap_version": None}


def run_colmap(image_dir: Path, image_names, camera_model: str, args):
    """Run COLMAP on an ordered sequence and return reconstruction status and shared intrinsics."""
    n_total = len(image_names)
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        out_json = Path(tf.name)
    cmd = [args.colmap_python, str(WORKER),
           "--image_dir", str(image_dir),
           "--image_list", ",".join(image_names),
           "--camera_model", camera_model,
           "--out_json", str(out_json)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=args.colmap_timeout)
        if out_json.exists() and out_json.stat().st_size > 0:
            res = json.loads(out_json.read_text())
        elif proc.returncode != 0:
            res = _fail(f"subprocess_crash_exit={proc.returncode}", n_total)
            res["stderr_tail"] = (proc.stderr or "")[-300:]
        else:
            res = _fail("worker_no_output", n_total)
    except subprocess.TimeoutExpired:
        res = _fail("subprocess_timeout", n_total)
    except Exception as e:
        res = _fail(f"launch_error: {type(e).__name__}: {str(e)[:150]}", n_total)
    finally:
        out_json.unlink(missing_ok=True)
    return res


def dump_frames_png(frames, out_dir: Path):
    """Write RGB frames as PNGs for the isolated COLMAP worker."""
    names = []
    for i, fr in enumerate(frames):
        name = f"f{i:04d}.png"
        cv2.imwrite(str(out_dir / name), cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
        names.append(name)
    return names


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

def recon_stats(entries):
    """Summarize reconstruction success, failure reasons and diagnostics."""
    n = len(entries)
    ok = [e for e in entries if e.get("colmap_ok")]
    reg = [e["n_registered"] for e in ok if e.get("n_registered") is not None]
    pts = [e["n_points3d"] for e in ok if e.get("n_points3d") is not None]
    return {
        "n_seq": n,
        "n_ok": len(ok),
        "success_rate": (len(ok) / n) if n else float("nan"),
        "status_counts": dict(Counter(e.get("colmap_status", "?") for e in entries)),
        "n_registered_mean": float(np.mean(reg)) if reg else float("nan"),
        "n_registered_median": float(np.median(reg)) if reg else float("nan"),
        "n_points3d_mean": float(np.mean(pts)) if pts else float("nan"),
        "n_points3d_median": float(np.median(pts)) if pts else float("nan"),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(
        description="COLMAP baseline on 2d3ds-mv / scannetpp-mv (same framework as ours)")
    ap.add_argument("--dataset", type=str, default="stanford2d3d", choices=sorted(DATASETS),
                    help='Dataset to evaluate.')
    ap.add_argument("--data_dir", type=str, required=True)
    ap.add_argument("--sequence_manifest")
    ap.add_argument("--seq_sampling", type=str, default="stratified",
                    choices=["head", "random", "stratified"],
                    help='Sequence selection: stratified by dataset metadata, seeded random, or the first N for legacy runs.')
    ap.add_argument("--num_sequences", type=int, default=-1)
    ap.add_argument("--streams", type=str, default=None,
                    help='Comma-separated stream IDs. Use 214-1 for RGB or 1201-1,1201-2 for grayscale.')
    ap.add_argument("--subset_json", type=str, default=None,
                    help='JSON with the ordered video_stems shared by all methods. Overrides sequence sampling and count.')
    ap.add_argument("--view_steps", type=str, default="1,10")
    ap.add_argument("--frame_sampling", type=str, default="linspace", choices=["linspace", "first"])
    ap.add_argument("--view_frame_mode", type=str, default="prefix",
                    choices=["prefix", "spread"],
                    help='Use a prefix of the common grid or spread each view count across the full clip.')
    ap.add_argument("--frame_grid", type=int, default=0,
                    help='Common frame grid size. Zero uses the largest requested view count. Use 10 for the Table 2 grid.')
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output_dir", type=str, default=None)
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--colmap_camera_model", type=str, default="SIMPLE_RADIAL",
                    choices=SUPPORTED_CAMERA_MODELS + AUTO_CHOICES,
                    help='Fixed COLMAP model. On Stanford2D3D, auto uses the ground-truth family mapping.')
    ap.add_argument("--colmap_python", type=str, default=DEFAULT_COLMAP_PYTHON,
                    help='Local Python interpreter with pycolmap installed.')
    ap.add_argument("--colmap_timeout", type=int, default=600,
                    help='Timeout in seconds per COLMAP sequence.')
    args = ap.parse_args(argv)

    CFG = DATASETS[args.dataset]
    if args.output_dir is None:
        args.output_dir = f"results/{CFG['stem']}"
    F = _load_framework(args.dataset)

    if args.colmap_camera_model in _COLMAP_AUTO_MAPS and CFG["auto_maps"] is None:
        raise SystemExit(
            f"--dataset {args.dataset} requires a fixed --colmap_camera_model.")

    torch.set_num_threads(4)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if not Path(args.colmap_python).exists():
        raise SystemExit(f"pycolmap interpreter not found: {args.colmap_python}")
    if not WORKER.exists():
        raise SystemExit(f"COLMAP worker not found: {WORKER}")

    view_counts = [int(v) for v in args.view_steps.split(",")]
    max_views = max(view_counts)
    VIEW_UNION, VIEW_SEL = F.build_view_frame_plan(
        view_counts, args.frame_sampling, args.view_frame_mode, args.frame_grid)
    print(f"Frames: mode={args.view_frame_mode} grid={args.frame_grid or max_views}, union={VIEW_UNION}")
    for _n in sorted(VIEW_SEL):
        print(f"  views={_n:<3d}: {[VIEW_UNION[j] for j in VIEW_SEL[_n]]}")
    out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)

    if args.dataset == "aria":
        from . import aria_seqs
        _streams = (tuple(s.strip() for s in args.streams.split(",") if s.strip())
                    if args.streams else CFG["streams"])
        quant_seqs, all_quant = aria_seqs.select_quant_seqs(
            args.data_dir, args.num_sequences, args.seq_sampling, args.seed,
            streams=_streams, subset_json=args.subset_json)
        if args.subset_json:
            print(f"Using {len(quant_seqs)} of {len(all_quant)} sequences from {args.subset_json}.")
        n_to_test = len(quant_seqs)
    else:
        seqs = getattr(F, CFG["enum"])(Path(args.data_dir))
        quant_types = CFG["quant_types"]
        all_quant = [s for s in seqs if s["type"] in quant_types]
        quant_seqs = all_quant
        n_to_test = len(quant_seqs) if args.num_sequences == -1 else min(args.num_sequences, len(quant_seqs))
        if args.seq_sampling == "head":
            print("Head sampling groups correlated clips from the same scenes.")
            quant_seqs = quant_seqs[:n_to_test]
        elif args.seq_sampling == "random":
            import random as _rnd
            idx = sorted(_rnd.Random(args.seed).sample(range(len(quant_seqs)), n_to_test))
            quant_seqs = [quant_seqs[i] for i in idx]
        else:
            quant_seqs = F.stratified_select(quant_seqs, n_to_test)
    if args.sequence_manifest:
        quant_seqs = select_from_manifest(all_quant, args.sequence_manifest)
        n_to_test = len(quant_seqs)
        n_to_test = len(quant_seqs)

    _cm_desc = (f"auto → {_COLMAP_AUTO_CAMERA_MODEL}" if args.colmap_camera_model == "auto"
                else f"{args.colmap_camera_model} (fixed)")
    print(f"Model: colmap | Method: {MODE} | camera_model: {_cm_desc}")
    print(f"  worker  : {args.colmap_python} {WORKER.name}")
    print("Reconstruction succeeds when COLMAP returns camera parameters.")
    print(f"Quant: evaluating {n_to_test} sequences (sampling={args.seq_sampling}, "
          f"{len({s['pano_stem'] for s in quant_seqs})} unique panos) "
          f"{dict(Counter(s['type'] for s in quant_seqs))}")
    print(f"  Strata: {dict(sorted(Counter(F.seq_stratum(s) for s in quant_seqs).items()))}")

    per_seq_results = {v: {MODE: []} for v in view_counts}
    pycolmap_version = None
    skipped = 0

    for seq in tqdm(quant_seqs, desc="COLMAP"):
        try:
            frame_ids = VIEW_UNION

            frames, _, _ = F.read_mp4_frames(seq["video_path"], frame_ids)
            gt_all = F.compute_seq_gt(seq, frame_ids)
            gt = gt_all
            orig_h, orig_w = gt_all["orig_h"], gt_all["orig_w"]
            cam_type_seq = seq["type"]
            cm_req = colmap_camera_model_for(args, cam_type_seq, CFG)

            with tempfile.TemporaryDirectory(prefix="colmap_frames_") as td:
                td = Path(td)
                names_all = dump_frames_png(frames, td)

                for n_views in view_counts:
                    if n_views not in VIEW_SEL:
                        continue
                    sel = VIEW_SEL[n_views]
                    gt = F.slice_gt(gt_all, sel)
                    if n_views < 2:
                        res = _fail(f"skip: N={n_views} < 2", n_views)
                        t_ms = float("nan")
                    else:
                        t0 = time.perf_counter()
                        res = run_colmap(td, [names_all[j] for j in sel], cm_req, args)
                        t_ms = (time.perf_counter() - t0) * 1000
                    if res.get("pycolmap_version"):
                        pycolmap_version = res["pycolmap_version"]

                    seq_metrics = {k: [] for k in F.METRIC_KEYS}
                    pred_cam = p_fy = None
                    if res["ok"]:
                        pred_cam, _pfx, p_fy, _pcx, _pcy = colmap_to_gc_camera(
                            res["camera_model"], res["params"], orig_w, orig_h, device)
                        _sz = [float(x) for x in pred_cam.size.reshape(-1)[:2].tolist()]
                        assert _sz == [float(orig_w), float(orig_h)], (
                            f"Prediction size {_sz} differs from original size [{orig_w},{orig_h}] for {seq['video_stem']}.")

                    for i in range(n_views):
                        seq_metrics["roll"].append(float("nan"))
                        seq_metrics["pitch"].append(float("nan"))
                        seq_metrics["up_mae"].append(float("nan"))
                        seq_metrics["lat_mae"].append(float("nan"))

                        if pred_cam is None:
                            seq_metrics["vfov"].append(float("nan"))
                            seq_metrics["focal_rel"].append(float("nan"))
                            seq_metrics["pixel_err"].append(float("nan"))
                            F._append_ac_metrics(seq_metrics, None)
                            continue

                        g_vfov = gt["g_vfov"][i]; g_focal = gt["g_focal"][i]
                        p_vfov = 2.0 * math.atan(orig_h / (2.0 * p_fy))
                        seq_metrics["vfov"].append(math.degrees(abs(p_vfov - g_vfov)))
                        seq_metrics["focal_rel"].append(abs((p_fy - g_focal) / g_focal))

                        _gt_net, _gt_ac = CFG["gt_cams"](
                            F, gt, seq, i, orig_h, orig_w, device)
                        seq_metrics["pixel_err"].append(
                            F.reproj_px_err_gc(_gt_net, pred_cam, orig_h, orig_w, orig_h))
                        F._append_ac_metrics(seq_metrics, (pred_cam, _gt_ac))

                    entry = {"seq": seq["video_stem"], "cam_type": cam_type_seq,
                             "frame_ids": [int(frame_ids[j]) for j in sel],
                             "gt_vfov_deg": math.degrees(gt["g_vfov"][0])}
                    for _k in ("device", "stream", "img_size"):
                        if _k in seq:
                            entry[_k] = (list(seq[_k]) if _k == "img_size" else seq[_k])
                    for _k in ("scene", "lens", "baseline_med_m", "baseline_max_m"):
                        if _k in seq:
                            entry[_k] = seq[_k]
                    for k in F.METRIC_KEYS:
                        valid = [x for x in seq_metrics[k] if not math.isnan(x)]
                        entry[f"{k}_per_frame"] = seq_metrics[k]
                        entry[k] = float(np.mean(valid)) if valid else float("nan")
                    entry["eucm_init_fail_per_frame"] = []
                    entry["eucm_init_fail_n"] = 0
                    entry["colmap_ok"] = bool(res["ok"])
                    entry["colmap_status"] = res["status"]
                    entry["colmap_camera_model_req"] = cm_req
                    entry["colmap_camera_model"] = res.get("camera_model")
                    entry["colmap_params"] = res.get("params")
                    if pred_cam is not None and res.get("camera_model") in (
                            "SIMPLE_RADIAL_FISHEYE", "OPENCV_FISHEYE"):
                        _tm, _nm = kb_pred_observables(pred_cam, orig_w, orig_h)
                        entry["kb_theta_max_deg"] = _tm
                        entry["kb_nonmono_frac"] = _nm
                    entry["n_registered"] = res.get("n_registered", 0)
                    entry["n_points3d"] = res.get("n_points3d", 0)
                    entry["n_reconstructions"] = res.get("n_reconstructions", 0)
                    entry["t_extract_s"] = res.get("t_extract_s", float("nan"))
                    entry["t_match_s"] = res.get("t_match_s", float("nan"))
                    entry["t_map_s"] = res.get("t_map_s", float("nan"))
                    entry["t_inference_ms"] = t_ms
                    entry["ms_per_frame"] = t_ms / n_views if not math.isnan(t_ms) else float("nan")
                    entry["fps"] = (1000.0 * n_views / t_ms
                                    if (not math.isnan(t_ms) and t_ms > 0) else float("nan"))
                    entry["gpu_mem_mb"] = float("nan")
                    per_seq_results[n_views][MODE].append(entry)
        except Exception as e:
            import traceback
            print(f"Skipping seq {seq['video_stem']} due to error: {e}")
            traceback.print_exc()
            skipped += 1
            continue

    summary = {}
    timing_keys = ["t_inference_ms", "ms_per_frame", "fps", "gpu_mem_mb"]
    warmup_skip = 1
    for v in view_counts:
        entries_all = per_seq_results[v][MODE]
        s = F.aggregate_entries(entries_all, F.METRIC_KEYS)
        s["colmap_recon"] = recon_stats(entries_all)
        by_cam = {}
        for c in ("pinhole", "radial:1", "eucm", "simple_radial"):
            sub = [e for e in entries_all if e["cam_type"] == c]
            if not sub:
                continue
            by_cam[c] = F.aggregate_entries(sub, F.METRIC_KEYS)
            by_cam[c]["colmap_recon"] = recon_stats(sub)
            if c == "eucm":
                by_cam[c]["bands"] = {}
                for bname, lo, hi in F.EUCM_BANDS:
                    bsub = [e for e in sub if lo <= e.get("gt_vfov_deg", -1) < hi]
                    if bsub:
                        by_cam[c]["bands"][bname] = F.aggregate_entries(bsub, F.METRIC_KEYS)
                        by_cam[c]["bands"][bname]["colmap_recon"] = recon_stats(bsub)
        s["by_cam"] = by_cam

        if CFG["groups"] == "by_lens_baseline":
            by_lens = {}
            for ln in sorted({e.get("lens") for e in entries_all if e.get("lens")}):
                sub = [e for e in entries_all if e.get("lens") == ln]
                by_lens[ln] = F.aggregate_entries(sub, F.METRIC_KEYS)
                by_lens[ln]["colmap_recon"] = recon_stats(sub)
            s["by_lens"] = by_lens

            def _bb(e):
                b = e.get("baseline_max_m")
                if b is None or b != b:
                    return "b?"
                return "b<10cm" if b < 0.10 else ("b10-50cm" if b < 0.50 else "b>50cm")
            by_bl = {}
            for bn in ("b<10cm", "b10-50cm", "b>50cm", "b?"):
                bsub = [e for e in entries_all if _bb(e) == bn]
                if bsub:
                    by_bl[bn] = F.aggregate_entries(bsub, F.METRIC_KEYS)
                    by_bl[bn]["colmap_recon"] = recon_stats(bsub)
            s["by_baseline"] = by_bl
        elif CFG["groups"] == "by_device_stream":
            for dk, fld in (("by_device", "device"), ("by_stream", "stream")):
                grp = {}
                for gn in sorted({e.get(fld) for e in entries_all if e.get(fld)}):
                    sub = [e for e in entries_all if e.get(fld) == gn]
                    grp[gn] = F.aggregate_entries(sub, F.METRIC_KEYS)
                    grp[gn]["colmap_recon"] = recon_stats(sub)
                s[dk] = grp
        for tk in timing_keys:
            vals = [e[tk] for e in entries_all[warmup_skip:]
                    if not math.isnan(e.get(tk, float("nan")))]
            s[tk] = {"mean": float(np.mean(vals)) if vals else float("nan"),
                     "median": float(np.median(vals)) if vals else float("nan"),
                     "std": float(np.std(vals)) if vals else float("nan"),
                     "n": len(vals)}
        summary[v] = {MODE: s}

    def _block(tag, s, indent="    "):
        r = s["colmap_recon"]
        print(f"{indent}<{tag}>  n_seq={s['n_seq']}")
        print(f"{indent}  Reconstruction success: {r['n_ok']}/{r['n_seq']} ({100 * r['success_rate']:.1f}%). Registered frames: {r['n_registered_mean']:.1f}; 3D points: {r['n_points3d_mean']:.0f}.")
        print(f"{indent}  [ac] vFoV: {s['ac_vfov']['mean']:9.3f}° ({s['ac_vfov']['median']:8.3f}°)"
              f"  AE: {s['ac_ang']['mean']:8.3f}° ({s['ac_ang']['median']:7.3f}°)"
              f"  n={s['ac_vfov']['n']}")
        print(f"{indent}  [ac] RE_ng: {s['ac_reproj_ng']['mean']:11.3f}px ({s['ac_reproj_ng']['median']:10.3f}px); gated RE: {s['ac_reproj']['mean']:9.3f}px; in-image fraction: {s['ac_reproj_vf']['mean']:5.1f}%")
        print(f"{indent}  Relative focal error: {s['focal_rel']['mean']:7.3f}; legacy pixel error: {s['pixel_err']['mean']:9.3f}px")
        if r["status_counts"]:
            print(f"{indent}  status: {r['status_counts']}")

    print(f"\nQuant: evaluated {n_to_test - skipped}, skipped {skipped}")
    print("\n" + "=" * 130)
    print(f"RESULTS SUMMARY ({args.dataset} / COLMAP {args.colmap_camera_model})  "
          f"--- by cam_id --- Format: Mean (Median)")
    print("Accuracy means use successful reconstructions. Report them with the success counts.")
    print("Absolute gravity and perspective-field errors are unavailable for this baseline.")
    print("=" * 130)
    for v in view_counts:
        print(f"\n--- N views = {v} ---")
        s = summary[v][MODE]
        print(f"  [{MODE}]")
        _block("ALL", s)
        for cam, cs in s["by_cam"].items():
            _block(cam, cs)
            for bname, bs in cs.get("bands", {}).items():
                _block(f"eucm vFoV {bname}", bs, indent="      ")
    print("=" * 130)

    print("\nResult checks")
    bad = []
    for v in view_counts:
        for e in per_seq_results[v][MODE]:
            for k in F.METRIC_KEYS:
                if len(e[f"{k}_per_frame"]) != v:
                    bad.append(f"view={v} {e['seq'][:40]} {k} len={len(e[f'{k}_per_frame'])}")
            if e["colmap_ok"] and math.isnan(e["ac_vfov"]):
                bad.append(f"views={v} {e['seq'][:40]} reconstructed but has no vFoV error")
            if (not e["colmap_ok"]) and not math.isnan(e["ac_vfov"]):
                bad.append(f"views={v} {e['seq'][:40]} failed but has a vFoV error")
    print("Frame count and result consistency: "
          + ("passed" if not bad else f"{len(bad)} inconsistencies"))
    for b in bad[:5]:
        print("   ", b)
    for v in view_counts:
        rows = [e for e in per_seq_results[v][MODE] if e["colmap_ok"]]
        inv = [(e["seq"], e["ac_reproj"], e["ac_reproj_ng"], e["ac_reproj_vf"]) for e in rows
               if not math.isnan(e["ac_reproj_ng"]) and not math.isnan(e["ac_reproj"])
               and e["ac_reproj_ng"] < e["ac_reproj"] - 1e-6]
        print(f"  views={v}: ungated mean below gated mean for {len(inv)}/{len(rows)} sequences.")
        for sq, g, ng, vf in inv[:3]:
            print(f"     {sq[-40:]}  gated={g:.3f} ng={ng:.3f} vf={vf:.1f}%")

    suffix = f"_{args.tag}" if args.tag else ""
    out_name = f"{CFG['stem']}_colmap{suffix}.json"
    args_dict = vars(args).copy()
    args_dict["model_type"] = "colmap"
    args_dict["pycolmap_version"] = pycolmap_version
    args_dict["worker"] = str(WORKER)
    write_result(out_dir / out_name, args.dataset, summary, per_seq_results, args_dict)
    print(f"\nQuantitative results → {out_dir / out_name}")
    print(f"Wrote benchmark results for {max_views} views.")


if __name__ == "__main__":
    main()
