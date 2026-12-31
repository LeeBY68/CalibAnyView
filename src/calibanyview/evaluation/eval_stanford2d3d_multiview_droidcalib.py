#!/usr/bin/env python3
"""Evaluate droidcalib on the calibration benchmarks."""

import argparse
from importlib import import_module
import gc
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from tqdm import tqdm

_HERE = Path(__file__).resolve().parent

DATASETS = {
    "stanford2d3d": dict(
        seqs_module="s2d3d_seqs",
        stem="stanford2d3d_multiview",
        auto_map={"pinhole": "pinhole", "radial:1": "pinhole",
                  "simple_radial": "pinhole", "eucm": "mei"},
    ),
    "scannetpp": dict(
        seqs_module="scannetpp_seqs",
        stem="scannetpp_multiview",
        auto_map=None,
    ),
    "aria": dict(
        seqs_module="aria_seqs",
        stem="aria_multiview",
        # `--data_dir .../aria-mv-v2-rgb102 --streams 214-1`。
        streams=("1201-1", "1201-2"),
        auto_map=None,
    ),
}

# ─── DroidCalib path setup ───────────────────────────────────────────────────
def load_dataset_module(name):
    return import_module("." + name, __package__)


def setup_droidcalib(root):
    if not (root / "droid_slam").is_dir():
        raise SystemExit("Provide a local DroidCalib checkout with --droidcalib-root")
    for path in (root / "droid_slam", root / "evaluation_scripts"):
        sys.path.insert(0, str(path))
    return root


import torch
from .schema import select_from_manifest



_TARGET_W, _TARGET_H = 517, 384                      # demo.py:143
_DROID_ARGS = dict(
    beta=0.3, filter_thresh=2.4, warmup=8,           # demo.py:146-149
    keyframe_thresh=4.0, frontend_thresh=16.0,
    frontend_window=25, frontend_radius=2, frontend_nms=1,
    backend_thresh=22.0, backend_radius=2, backend_nms=3,   # demo.py:155-157
)
WARMUP = _DROID_ARGS["warmup"]



def dc_camera_model_for(dc_camera_model, cam_type, auto_map):
    """Use the Stanford2D3D model mapping when auto is requested."""
    if dc_camera_model != "auto":
        return dc_camera_model
    return (auto_map or {}).get(cam_type, "pinhole")



def resize_shape(h0, w0):
    """Match DroidCalib's area-based resize, rounding image dimensions down to multiples of eight."""
    scale = np.sqrt((_TARGET_H * _TARGET_W) / (h0 * w0))
    h1 = int(h0 * scale); w1 = int(w0 * scale)
    h1 -= h1 % 8; w1 -= w1 % 8
    return h1, w1, w1 / w0, h1 / h0


def _image_stream(frames_bgr, camera_model):
    """Yield BGR frames because DroidCalib converts them to RGB internally."""
    import cv2
    for t, bgr in enumerate(frames_bgr):
        h0, w0 = bgr.shape[:2]
        h1, w1, sf_w, sf_h = resize_shape(h0, w0)
        img = cv2.resize(bgr, (w1, h1))
        f0 = (h1 + w1) / 2.0
        base = [f0, f0, w1 / 2.0, h1 / 2.0]
        if camera_model == "mei":
            base = base + [0.0]
        elif camera_model not in ("pinhole", "focal"):
            raise ValueError(f"unsupported camera_model: {camera_model}")
        intr = torch.as_tensor(base, dtype=torch.float32).cuda()
        yield (t, torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)[None],
               intr, (sf_w, sf_h))


def _snap_observables(droid, out):
    """Read initialization state and keyframe count before termination without changing success criteria."""
    if droid is None or out.get("n_keyframes") is not None:
        return
    try:
        out["is_initialized"] = bool(getattr(droid.frontend, "is_initialized", False))
    except Exception:
        pass
    try:
        out["n_keyframes"] = int(droid.video.counter.value)
    except Exception:
        pass


def run_droidcalib(frames_bgr, camera_model, cuda_id=0, buffer=64, weights=None):
    """Predict intrinsics for an ordered sequence and record failures as status values."""
    from droid import Droid

    h0, w0 = frames_bgr[0].shape[:2]
    h1, w1, sf_w, sf_h = resize_shape(h0, w0)
    out = {"sf": [sf_w, sf_h], "net_size": [h1, w1],
           "dc_camera_model": camera_model,
           "ok": False, "status": "?", "intr_orig": None,
           "is_initialized": None, "n_keyframes": None,
           "runtime_s": float("nan")}

    args_ns = SimpleNamespace(
        weights=str(weights or (_DC_ROOT / "droidcalib.pth")),
        image_size=[h1, w1], opt_intr=True, camera_model=camera_model,
        stereo=False, depth=False, disable_vis=True, upsample=False,
        plot_curve=False, id=-1, cuda=cuda_id, buffer=buffer,
        **_DROID_ARGS,
    )

    droid = None
    try:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        droid = Droid(args_ns)
        for t, img, intr, _sf in _image_stream(frames_bgr, camera_model):
            droid.track(t, img, intrinsics=intr)

        _snap_observables(droid, out)
        _, intr_est = droid.terminate(_image_stream(frames_bgr, camera_model))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        out["runtime_s"] = time.perf_counter() - t0

        intr = np.asarray(intr_est, dtype=np.float64).copy()
        intr[0:4:2] /= sf_w
        intr[1:4:2] /= sf_h
        out["intr_orig"] = [float(x) for x in intr]

        if not np.all(np.isfinite(intr)):
            out["status"] = "nan_intr"
        elif not (intr[0] > 0 and intr[1] > 0):
            out["status"] = "invalid_intr"
        elif camera_model == "mei" and abs(1.0 + float(intr[4])) < 1e-6:
            out["status"] = "nan_intr"
        else:
            out["ok"] = True
            out["status"] = "ok"
    except Exception as e:
        _snap_observables(droid, out)
        out["status"] = f"exception:{type(e).__name__}:{str(e)[:120]}"
        out["traceback"] = traceback.format_exc()[-800:]
    finally:
        if droid is not None:
            try:
                del droid
            except Exception:
                pass
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
    return out


def _subproc_worker(q, frames_bgr, camera_model, cuda_id, buffer, weights):
    """Run one sequence in an isolated process so its GPU allocations are released on exit."""
    try:
        q.put(run_droidcalib(frames_bgr, camera_model, cuda_id, buffer, weights))
    except Exception as e:
        q.put({"ok": False, "status": f"exception:subproc:{type(e).__name__}:{str(e)[:100]}",
               "intr_orig": None, "runtime_s": float("nan")})


def run_one(frames_bgr, camera_model, args):
    if not args.dc_subprocess:
        return run_droidcalib(frames_bgr, camera_model, args.cuda,
                              args.dc_buffer, args.weights)
    ctx = torch.multiprocessing.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_subproc_worker,
                    args=(q, frames_bgr, camera_model, args.cuda,
                          args.dc_buffer, args.weights))
    p.start()
    try:
        res = q.get(timeout=args.dc_timeout_s)
    except Exception:
        res = {"ok": False, "status": "exception:subproc_timeout",
               "intr_orig": None, "runtime_s": float("nan")}
    finally:
        p.join(timeout=30)
        if p.is_alive():
            p.terminate()
    return res


# ─── main ────────────────────────────────────────────────────────────────────

def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Predict per-sequence intrinsics with DroidCalib (stage 1)")
    ap.add_argument("--dataset", default="stanford2d3d", choices=sorted(DATASETS),
                    help='Dataset to evaluate.')
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--droidcalib-root", required=True)
    ap.add_argument("--sequence_manifest")
    ap.add_argument("--num_sequences", type=int, default=100,
                    help='Number of test sequences. Use -1 for all sequences.')
    ap.add_argument("--seq_sampling", default="stratified",
                    choices=["stratified", "head", "random"],
                    help='Sequence selection: stratified by dataset metadata, seeded random, or the first N for legacy runs.')
    ap.add_argument("--seed", type=int, default=42, help='Random sequence sampling seed.')
    ap.add_argument("--streams", default=None,
                    help='Comma-separated stream IDs. Use 214-1 for RGB or 1201-1,1201-2 for grayscale.')
    ap.add_argument("--subset_json", default=None,
                    help='JSON with the ordered video_stems shared by all methods. Overrides sequence sampling and count.')
    ap.add_argument("--view_steps", default="10",
                    help='Comma-separated view counts. DroidCalib requires at least eight views.')
    ap.add_argument("--frame_sampling", default="linspace", choices=["linspace", "first"])
    ap.add_argument("--view_frame_mode", default="spread", choices=["prefix", "spread"],
                    help='Use a prefix of the common grid or spread each view count across the full clip.')
    ap.add_argument("--frame_grid", type=int, default=0,
                    help='Common frame grid size. Zero uses the largest requested view count. Use 10 for the Table 2 grid.')
    ap.add_argument("--dc_camera_model", default="auto",
                    choices=["pinhole", "mei", "focal", "auto"],
                    help='DroidCalib model. On Stanford2D3D, auto uses the ground-truth family mapping.')
    ap.add_argument("--dc_buffer", type=int, default=64,
                    help='Number of keyframes to preallocate.')
    ap.add_argument("--dc_subprocess", action="store_true",
                    help='Run each sequence in a separate process to release GPU memory between runs.')
    ap.add_argument("--dc_timeout_s", type=float, default=1800.0)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--cuda", type=int, default=0)
    ap.add_argument("--output_dir", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args(argv)
    global _DC_ROOT
    _DC_ROOT = setup_droidcalib(Path(args.droidcalib_root))
    if not Path(args.weights).is_file():
        ap.error("--weights must be a local DroidCalib checkpoint")
    torch.set_num_threads(4)

    try:
        torch.multiprocessing.set_start_method("spawn")
    except RuntimeError:
        pass

    CFG = DATASETS[args.dataset]
    if args.output_dir is None:
        args.output_dir = f"results/{CFG['stem']}"
    _sq = load_dataset_module(CFG["seqs_module"])
    select_quant_seqs, read_mp4_frames = _sq.select_quant_seqs, _sq.read_mp4_frames
    seq_stratum = _sq.seq_stratum
    if args.dc_camera_model == "auto" and CFG["auto_map"] is None:
        raise SystemExit(
            f"--dataset {args.dataset} requires a fixed --dc_camera_model (pinhole or mei).")

    view_steps = [int(x) for x in args.view_steps.split(",")]
    from .view_frame_plan import build_view_frame_plan as _bvfp
    VIEW_UNION, VIEW_SEL = _bvfp(
        view_steps, args.frame_sampling, args.view_frame_mode, args.frame_grid)
    print(f"Frames: mode={args.view_frame_mode} grid={args.frame_grid or max(view_steps)}, union={VIEW_UNION}")
    for _n in sorted(VIEW_SEL):
        print(f"  views={_n:<3d}: {[VIEW_UNION[j] for j in VIEW_SEL[_n]]}")
    out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""
    out_path = out_dir / f"droidcalib_pred{suffix}.json"

    if args.dataset == "aria":
        _streams = (tuple(x.strip() for x in args.streams.split(",") if x.strip())
                    if args.streams else CFG["streams"])
        sel, all_quant = select_quant_seqs(args.data_dir, args.num_sequences,
                                           args.seq_sampling, args.seed,
                                           streams=_streams, subset_json=args.subset_json)
        if args.subset_json:
            print(f"Using {len(sel)} sequences from {args.subset_json}.")
    else:
        sel, all_quant = select_quant_seqs(args.data_dir, args.num_sequences,
                                           args.seq_sampling, args.seed)
    if args.sequence_manifest:
        sel = select_from_manifest(all_quant, args.sequence_manifest)
    from collections import Counter
    print(f"Selected {len(sel)}/{len(all_quant)} sequences ({args.seq_sampling}).")
    print(f"  Strata: {dict(sorted(Counter(seq_stratum(s) for s in sel).items()))}")
    print(f"  view_steps={view_steps}  camera_model={args.dc_camera_model}  "
          f"buffer={args.dc_buffer}")

    config = dict(vars(args))
    config.update(method="droidcalib", droid_args=dict(_DROID_ARGS),
                  target_wh=[_TARGET_W, _TARGET_H], dc_root=str(_DC_ROOT),
                  n_seqs=len(sel), warmup=WARMUP,
                  auto_camera_model_map=dict(CFG["auto_map"] or {}))
    # Match the stored JSON structure when comparing configuration on resume.
    config = json.loads(json.dumps(config))

    preds = {str(n): {} for n in view_steps}
    if args.resume and out_path.exists():
        with out_path.open() as file:
            saved = json.load(file)
        previous = saved["config"].copy()
        current = config.copy()
        # Older protocol files store disabled diagnostic options.
        for key in ("dc_all_frames", "dc_init_json", "dc_init_arm", "dc_frozen", "dc_save_traj"):
            if not previous.get(key):
                previous.pop(key, None)
        for information in (previous, current):
            information.pop("resume", None)
        sequence_ids = [s["video_stem"] for s in sel]
        if previous != current or saved.get("seq_order") != sequence_ids:
            raise ValueError("Cannot resume DroidCalib with different settings or sequence identities")
        for n in view_steps:
            preds[str(n)] = saved.get("preds", {}).get(str(n), {})
        print(f"Resumed with {sum(len(v) for v in preds.values())} predictions.")

    def _save():
        with open(out_path, "w") as f:
            json.dump({"config": config,
                       "seq_order": [s["video_stem"] for s in sel],
                       "preds": preds}, f, indent=2)

    for n_views in view_steps:
        print(f"\n=== N={n_views} ===")
        n_done = 0
        for s in tqdm(sel, desc=f"N={n_views}"):
            stem = s["video_stem"]
            if stem in preds[str(n_views)]:
                continue
            cam_type = s["type"]
            cm = dc_camera_model_for(args.dc_camera_model, cam_type, CFG["auto_map"])
            entry = {"cam_type": cam_type, "dc_camera_model": cm}

            if n_views < WARMUP:
                entry.update(ok=False, status="skip_lt_warmup", intr_orig=None,
                             runtime_s=float("nan"), frame_ids=[])
                preds[str(n_views)][stem] = entry
                continue

            try:
                frame_ids = [VIEW_UNION[j] for j in VIEW_SEL[n_views]]
                frames_rgb, _, _ = read_mp4_frames(s["video_path"], frame_ids)
                frames_bgr = [np.ascontiguousarray(f[:, :, ::-1]) for f in frames_rgb]
                res = run_one(frames_bgr, cm, args)
                entry.update(res)
                entry["frame_ids"] = frame_ids
            except Exception as e:
                entry.update(ok=False, intr_orig=None, runtime_s=float("nan"),
                             status=f"exception:outer:{type(e).__name__}:{str(e)[:110]}",
                             frame_ids=[])

            preds[str(n_views)][stem] = entry
            n_done += 1
            if n_done % 10 == 0:
                _save()
                if torch.cuda.is_available():
                    print(f"  [{n_done}] gpu_alloc="
                          f"{torch.cuda.memory_allocated()/1024**2:.0f}MB "
                          f"peak={torch.cuda.max_memory_allocated()/1024**2:.0f}MB")
        _save()

    print("\n" + "=" * 96)
    print(f"DroidCalib stage-1  tag={args.tag or '(none)'}  →  {out_path}")
    print("=" * 96)
    for n in view_steps:
        rows = list(preds[str(n)].values())
        if not rows:
            continue
        print(f"\n--- N={n} ---")
        stem2str = {s["video_stem"]: seq_stratum(s) for s in sel}
        for label in ["ALL"] + sorted(set(stem2str.values())):
            sub = [v for k, v in preds[str(n)].items()
                   if label == "ALL" or stem2str.get(k) == label]
            if not sub:
                continue
            n_ok = sum(1 for r in sub if r.get("ok"))
            n_na = sum(1 for r in sub if r.get("status") == "skip_lt_warmup")
            init = sum(1 for r in sub if r.get("is_initialized"))
            kf = [r["n_keyframes"] for r in sub if r.get("n_keyframes") is not None]
            rt = [r["runtime_s"] for r in sub
                  if r.get("runtime_s") == r.get("runtime_s") and r.get("ok")]
            line = (f"  {label:<14} succ={n_ok:3d}/{len(sub):<3d} "
                    f"({100.0*n_ok/len(sub):5.1f}%)")
            if n_na:
                line += f"  n/a={n_na}"
            if kf:
                line += (f"  keyframes med={int(np.median(kf))}"
                         f" min={min(kf)}  init={init}/{len(sub)}")
            if rt:
                line += f"  {np.median(rt):.1f}s/seq"
            print(line)
            bad = {}
            for r in sub:
                if not r.get("ok"):
                    bad[str(r.get("status", "?")).split(":")[0]] = \
                        bad.get(str(r.get("status", "?")).split(":")[0], 0) + 1
            if bad:
                print(f"                 by_status(fail): {bad}")
    print(f"\nSaved → {out_path}")
    print(f"Pass {out_path} to --dc_pred_json for DroidCalib scoring with the same sequence and frame plan.")


if __name__ == "__main__":
    main()
