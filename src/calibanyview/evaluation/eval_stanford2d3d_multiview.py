"""Evaluate stanford2d3d calibration."""

import argparse
import json
import math
import random
import sys
import time
from collections import defaultdict, Counter
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from tqdm import tqdm

from ..dependencies import geocalib_dependencies, ucpe_camera_control

geocalib_dependencies()

from .model_names import canonical_model_type
from .baselines import load_main_model
from .g3t import upstream_g3t
from .schema import diagnostic_suffix, droid_diagnostic, select_from_manifest, validate_droid_frames, write_result
from ..inference import extract_fields as _extract_field_pred
from .metrics import _AC_KEYS, _append_ac_metrics, ac_reproj_dual, _mask_or_true

from .preprocessing import preprocess_frames_backbone_crop, preprocess_frames_g3t_pad
from calibanyview.geometry.pose_encoding import pose_encoding_to_extri_intri
from geocalib.lm_optimizer import LMOptimizer
from geocalib.utils import focal2fov
from geocalib.perspective_fields import get_perspective_field
from geocalib.camera import Pinhole, SimpleRadial
from .metrics import (
    agnostic_vfov_error, agnostic_angular_error, angular_error, _annulus_init,
    angle_diff, auc_metric, eucm_vfov_from_params, reproj_px_err_eucm, reproj_px_err_gc,
)
from geocalib.gravity import Gravity

from siclib.geometry.gravity import Gravity

from ..geometry.eucm_solver import solve_eucm_batch, solve_eucm, solve_eucm_lm, solve_eucm_lm_shared, EUCM, _rp_to_up  # noqa: E402
from ..geometry.eucm_geocalib_adapter import EUCMCamera  # noqa: E402


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
EUCM_INIT_ARMS = ("annulus", "const_eucm", "const_pinhole", "random",
                  "gt_params")


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
from .s2d3d_seqs import (  # noqa: E402
    enumerate_stanford_seqs, seq_vfov_deg, seq_stratum,
    stratified_select, read_mp4_frames,
)


from .view_frame_plan import (  # noqa: E402,F401
    GT_PER_FRAME_KEYS, slice_gt, build_view_frame_plan)


def compute_seq_gt(seq: dict, frame_ids):
    """Load per-frame poses and intrinsics in original-image pixels. Gravity angles and vertical FoV are in radians."""
    poses = np.load(seq["pose_path"])  # (81, 3, 4)
    if poses.shape[0] <= int(max(frame_ids)):
        raise ValueError(f"pose has {poses.shape[0]} frames, requested up to {max(frame_ids)}")

    cam_type = seq["type"]
    meta = seq["meta"]
    orig_h, orig_w = 640, 640
    is_new = "params" in meta

    R_list, g_rolls, g_pitches, g_vfovs, g_focals = [], [], [], [], []
    for fid in frame_ids:
        R_c2w = poses[int(fid), :3, :3].astype(np.float32)
        R_list.append(R_c2w)

        # gravity GT: g_cam = R_w2c @ [0,-1,0] = -R_c2w[1, :]
        g_cam = -torch.from_numpy(R_c2w).float()[1, :]
        grav = Gravity(g_cam)
        g_rolls.append(float(grav.roll.item()))
        g_pitches.append(float(grav.pitch.item()))

        # vfov / focal GT
        if is_new:
            g_vfov_rad = float(meta["vfov"])
            g_focal = float(meta["params"][1])
        elif cam_type == "ucm":
            x_fov_deg = float(meta["x_fov"])
            xi = float(meta["xi"])
            fx = ucpe_camera_control().compute_fx_from_fov_xi(x_fov_deg, xi, orig_w)
            if hasattr(fx, "item"):
                fx = float(fx.item())
            else:
                fx = float(fx)
            vfov_deg_t = ucpe_camera_control().compute_fov_from_fx_xi(
                torch.tensor([fx]), torch.tensor([xi]), orig_h)
            g_vfov_rad = math.radians(float(vfov_deg_t.item()))
            g_focal = fx
        else:
            vfov_deg = float(meta["vfov"])
            g_vfov_rad = math.radians(vfov_deg)
            g_focal = orig_h / (2.0 * math.tan(g_vfov_rad / 2.0))
        g_vfovs.append(g_vfov_rad)
        g_focals.append(g_focal)

    return {
        "R_c2w":   R_list,
        "g_roll":  g_rolls,
        "g_pitch": g_pitches,
        "g_vfov":  g_vfovs,
        "g_focal": g_focals,
        "orig_h":  orig_h,
        "orig_w":  orig_w,
        "cam_type": cam_type,
        "x_fov": float(meta["x_fov"]) if cam_type == "ucm" else None,
        "xi":    float(meta["xi"])    if cam_type == "ucm" else None,
        "k1":    (float(meta["params"][4]) if (is_new and cam_type == "radial:1"
                  and len(meta["params"]) > 4) else float(meta.get("k1", 0.0))),
        "k1_hat": float(meta.get("k1_hat", 0.0)),
        "alpha": (float(meta["params"][4]) if (is_new and cam_type == "eucm") else None),
        "beta":  (float(meta["params"][5]) if (is_new and cam_type == "eucm"
                  and len(meta["params"]) > 5) else None),
        "eucm_params": (list(meta["params"]) if (is_new and cam_type == "eucm") else None),
    }


# Metrics / AUC
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
#
# ---------------------------------------------------------------------------


def build_gt_cams(cam_type, g_focal, sy, Hn, Wn, orig_h, orig_w,
                  k1_hat, alpha, beta, device):
    """Build the dataset ground-truth camera at network and original-image resolutions."""
    if cam_type == "eucm":
        net = EUCMCamera(torch.tensor(
            [float(Wn), float(Hn), g_focal * sy, g_focal * sy,
             Wn / 2.0, Hn / 2.0, alpha, beta],
            dtype=torch.float64, device=device))
        ac = EUCMCamera(torch.tensor(
            [float(orig_w), float(orig_h), g_focal, g_focal,
             orig_w / 2.0, orig_h / 2.0, alpha, beta],
            dtype=torch.float64, device=device))
        return net, ac
    f_net = g_focal * sy
    k1 = k1_hat * (f_net / Hn) ** 2 if cam_type == "radial:1" else 0.0
    net = SimpleRadial(torch.tensor(
        [[float(Wn), float(Hn), f_net, f_net, Wn / 2.0, Hn / 2.0, k1]],
        dtype=torch.float32, device=device))
    return net, net.scale(1.0 / sy)


from .baseline_cams import build_droidcalib_pred_cam, build_anycalib_pred_cam  # noqa: E402,F401


def build_gt_field(cam_type, g_focal, sy, Hn, Wn, k1_hat, alpha, beta,
                   roll, pitch, device):
    """Render ground-truth up (1, 2, H, W) and latitude (1, 1, H, W) fields for evaluation."""
    if cam_type == "eucm":
        _params = torch.tensor(
            [g_focal * sy, g_focal * sy, Wn / 2.0, Hn / 2.0, alpha, beta],
            device=device, dtype=torch.float32)
        _upc = _rp_to_up(torch.tensor(float(roll), device=device),
                         torch.tensor(float(pitch), device=device))
        with torch.no_grad():
            up, lat, _ = EUCM.compute_up_lat_field(_params, Hn, Wn, _upc, device=device)
    else:
        f_net = g_focal * sy
        k1 = k1_hat * (f_net / Hn) ** 2 if cam_type == "radial:1" else 0.0
        cam = SimpleRadial(torch.tensor(
            [[float(Wn), float(Hn), f_net, f_net, Wn / 2.0, Hn / 2.0, k1]],
            dtype=torch.float32, device=device))
        grav = Gravity.from_rp(
            torch.tensor([float(roll)], device=device, dtype=torch.float32),
            torch.tensor([float(pitch)], device=device, dtype=torch.float32))
        with torch.no_grad():
            up, lat = get_perspective_field(cam, grav)
    if up.dim() == 3:
        up = up.unsqueeze(0)
    if lat.dim() == 3:
        lat = lat.unsqueeze(0)
    return up, lat


# ---------------------------------------------------------------------------
#
# ---------------------------------------------------------------------------
METRIC_KEYS = ["roll", "pitch", "vfov", "focal_rel", "up_mae", "lat_mae", "pixel_err",
               # AnyCalib-aligned model-agnostic metrics (distortion-aware),
               # Include legacy metric columns in the same record.
               "ac_vfov", "ac_reproj", "ac_ang",
               "ac_reproj_ng", "ac_reproj_vf",
               # legacy AE (angular_error, N=40 corner grid) — old-vs-new pair
               "ae_old"]

AUC_THRESHOLDS = [1, 5, 10]
AUC_KEYS = ["roll", "pitch", "vfov"]
EUCM_BANDS = [("50-90", 50.0, 90.0), ("90-120", 90.0, 120.0), ("120-180", 120.0, 180.001)]


def aggregate_entries(entries, metric_keys=None, auc_keys=None, auc_thresholds=None):
    """Aggregate per-sequence errors and per-frame AUC for a group."""
    metric_keys = METRIC_KEYS if metric_keys is None else metric_keys
    auc_keys = AUC_KEYS if auc_keys is None else auc_keys
    auc_thresholds = AUC_THRESHOLDS if auc_thresholds is None else auc_thresholds

    out = {"n_seq": len(entries)}
    for k in metric_keys:
        data = [e[k] for e in entries if not math.isnan(e.get(k, float("nan")))]
        _nan = float("nan")
        out[k] = {
            "mean":   float(np.mean(data))   if data else _nan,
            "median": float(np.median(data)) if data else _nan,
            "std":    float(np.std(data))    if data else _nan,
            "n":      len(data),
        }
    for k in auc_keys:
        all_pf = []
        for e in entries:
            all_pf.extend([x for x in e.get(f"{k}_per_frame", []) if not math.isnan(x)])
        aucs = (auc_metric(np.array(all_pf), auc_thresholds, min_error=1.0)
                if all_pf else [0.0] * len(auc_thresholds))
        for t, a in zip(auc_thresholds, aucs):
            out[f"auc_{k}@{t}"] = a
    _if = [x for e in entries for x in e.get("eucm_init_fail_per_frame", [])]
    out["eucm_init_fail"] = {
        "n_frame": len(_if),
        "n_fail": int(sum(_if)),
        "rate": (float(np.mean(_if)) if _if else float("nan")),
        "n_seq_any": sum(1 for e in entries if e.get("eucm_init_fail_n", 0) > 0),
    }
    if any("dc_ok" in e for e in entries):
        _st = Counter(str(e.get("dc_status", "?")).split(":")[0] for e in entries)
        _nok = sum(1 for e in entries if e.get("dc_ok"))
        out["succ"] = {
            "n_seq": len(entries),
            "n_ok": _nok,
            "rate": (_nok / len(entries)) if entries else float("nan"),
            "n_na": int(_st.get("skip_lt_warmup", 0)),
            "by_status": dict(_st),
            "n_initialized": sum(1 for e in entries if e.get("dc_initialized")),
            "keyframes_median": (float(np.median([e["dc_n_keyframes"] for e in entries
                                                  if e.get("dc_n_keyframes") is not None]))
                                 if any(e.get("dc_n_keyframes") is not None for e in entries)
                                 else float("nan")),
        }
    return out


_GC_AUTO_CAMERA_MODEL = {
    "pinhole":       "pinhole",
    "radial:1":      "simple_radial",
    "simple_radial": "simple_radial",
    "eucm":          "simple_divisional",
}


def gc_camera_model_for(args, cam_type):
    """Map Stanford2D3D ground-truth families to GeoCalib models when auto is requested."""
    if args.gc_camera_model != "auto":
        return args.gc_camera_model
    return _GC_AUTO_CAMERA_MODEL.get(cam_type, "pinhole")


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
#
# ---------------------------------------------------------------------------


def select_eval_seqs(quant_seqs, args, verbose=True):
    """Select quantitative sequences deterministically for a given seed and input order."""
    if getattr(args, "sequence_manifest", None):
        return select_from_manifest(quant_seqs, args.sequence_manifest)
    if getattr(args, "seq_list", None):
        import csv as _csv
        with open(args.seq_list) as _f:
            want = {r["video"] for r in _csv.DictReader(_f)}
        sel = [s for s in quant_seqs if s["video_stem"] in want]
        missing = want - {s["video_stem"] for s in sel}
        if missing:
            raise SystemExit(f"--seq_list contains {len(missing)} unknown IDs: {sorted(missing)[:2]}.")
        if verbose:
            print(f"Using {len(sel)} sequences from {args.seq_list}.")
        return sel
    n = (len(quant_seqs) if args.num_sequences == -1
         else min(args.num_sequences, len(quant_seqs)))
    if args.seq_sampling == "head":
        if verbose:
            print(f"Head sampling covers about {max(1, n // 6)} panoramas; clips from one panorama are correlated.")
        return quant_seqs[:n]
    if args.seq_sampling == "random":
        _idx = sorted(random.Random(args.seed).sample(range(len(quant_seqs)), n))
        return [quant_seqs[i] for i in _idx]
    return stratified_select(quant_seqs, n)


# ---------------------------------------------------------------------------
# Quantitative inference helpers (extracted to keep main() readable)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description="Stanford2D3D Multi-view Eval")
    parser.add_argument("--sequence_manifest", type=Path)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--config", type=Path, help="Local model configuration")
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--seq_sampling", type=str, default="stratified",
                        choices=["head", "random", "stratified"],
                        help='Sequence selection: stratified by dataset metadata, seeded random, or the first N for legacy runs.')
    parser.add_argument("--num_sequences", type=int, default=-1,
                        help="Number of sequences to evaluate (-1 = all)")
    parser.add_argument("--view_steps", type=str, default="1,5,10,20",
                        help="Comma-separated list of N values: take first N frames per sequence")
    parser.add_argument("--frame_sampling", type=str, default="linspace",
                        choices=["linspace", "first"],
                        help='Select evenly spaced frames or the first N frames.')
    parser.add_argument("--view_frame_mode", type=str, default="prefix",
                        choices=["prefix", "spread"],
                        help='Use a prefix of the common grid or spread each view count across the full clip.')
    parser.add_argument("--frame_grid", type=int, default=0,
                        help='Common frame grid size. Zero uses the largest requested view count. Use 10 for the Table 2 grid.')
    parser.add_argument("--img_size", type=int, default=518)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str,
                        default="results/stanford2d3d_multiview")
    parser.add_argument("--tag", type=str, default="")

    parser.add_argument("--model_type", type=canonical_model_type, default="ours",
                        choices=["ours", "vggt", "g3t", "geocalib", "anycalib",
                                 "droidcalib"],
                        help="vggt: original VGGT pinhole baseline")
    parser.add_argument("--dc_pred_json", type=str, default=None,
                        help='DroidCalib stage-1 JSON with intrinsics in original-image pixels.')
    parser.add_argument("--pred_mode", type=str, default="single-pred,multi-pred")
    parser.add_argument("--optim_mode", type=str, default="single-optim,multi-optim")
    parser.add_argument("--num_steps", type=int, default=30)
    parser.add_argument("--no_early_stop", action="store_false", dest="early_stop")
    parser.set_defaults(early_stop=True)
    parser.add_argument("--solver_scale", type=float, default=1.0,
                        help='Resize fields before fitting and restore intrinsics to network resolution. Use 1.0 for full resolution.')
    parser.add_argument("--field_interp", type=str, default="bilinear",
                        choices=["bilinear", "bicubic"])
    parser.add_argument("--cam_id", type=str, default=None,
                        help='Override the camera ID inferred from the AnyCalib checkpoint name.')
    parser.add_argument("--g3t-source", type=Path, help="Local upstream G3T source checkout")
    parser.add_argument("--g3t_preproc", type=str, default="native",
                        choices=["native", "vggt_crop"],
                        help='Use native square padding or the VGGT crop for G3T inputs.')
    parser.add_argument("--g3t_load_res", type=int, default=1024,
                        help='Intermediate square size for native G3T preprocessing.')
    parser.add_argument("--g3t_focal_mode", type=str, default="anisotropic",
                        choices=["anisotropic", "fx", "fy", "mean"],
                        help='Keep independent focal lengths, tie them to fx or fy, or use their mean.')
    parser.add_argument("--g3t_up_sign", type=float, default=-1.0,
                        help='Convert the second column of the gravity-to-camera rotation to camera up. G3T uses -1.')
    parser.add_argument("--g3t_no_amp", action="store_true",
                        help='Disable reduced-precision autocast for the G3T forward pass.')
    parser.add_argument("--gc_camera_model", type=str, default="auto",
                        choices=["pinhole", "simple_radial", "radial",
                                 "simple_divisional", "auto"],
                        help='GeoCalib camera model. On Stanford2D3D, auto uses the ground-truth family mapping.')
    parser.add_argument("--eucm_solver", type=str, default="lm",
                        choices=["lm", "lbfgs"],
                        help='EUCM solver, Levenberg–Marquardt or L-BFGS.')
    parser.add_argument("--eucm_max_iter", type=int, default=60,
                        help='Maximum EUCM solver iterations.')
    parser.add_argument("--eucm_no_conf", action="store_true",
                        help='Fit EUCM without confidence weights.')
    parser.add_argument("--eucm_jac_mode", type=str, default="analytic_batch",
                        choices=["dense", "blocked", "analytic", "analytic_batch"],
                        help='EUCM Jacobian: batched analytic, per-view analytic, blocked autodiff, or dense autodiff.')
    parser.add_argument("--eucm_damping", type=str, default="identity",
                        choices=["identity", "diag"],
                        help='LM damping matrix: scaled identity or scaled diagonal of the normal matrix.')
    parser.add_argument("--eucm_robust", type=str, default="none",
                        choices=["none", "huber"],
                        help='Use squared residuals or Huber robust weighting.')
    parser.add_argument("--eucm_robust_scale", type=float, default=1e-2,
                        help='Huber scale shared by the up and latitude residuals.')
    parser.add_argument("--seq_list", type=str, default=None,
                        help='CSV with a video column. Evaluates the listed sequences in dataset order.')


    args = parser.parse_args(argv)

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)

    seqs = enumerate_stanford_seqs(data_dir)
    quant_types = ("pinhole", "simple_radial", "radial:1", "eucm")
    quant_seqs = [s for s in seqs if s["type"] in quant_types]
    from collections import Counter as _Counter
    _byc = _Counter(s["type"] for s in quant_seqs)
    _n_ucm = sum(1 for s in seqs if s["type"] == "ucm")
    print(f"Total sequences: {len(seqs)} | quant: {len(quant_seqs)} {dict(_byc)}")
    if _n_ucm:
        print(f"Excluding {_n_ucm} legacy UCM clips. The GT field renderer supports pinhole, simple radial and EUCM.")

    # ---------- comparison_modes ----------
    pred_modes  = [m.strip() for m in args.pred_mode.split(",") if m.strip()]
    optim_modes = [m.strip() for m in args.optim_mode.split(",") if m.strip()]
    comparison_modes = []
    if args.model_type == "vggt":
        for p in pred_modes:
            comparison_modes.append(("single" if "single" in p else "multi") + "_vggt")
    elif args.model_type == "g3t":
        for p in pred_modes:
            comparison_modes.append(("single" if "single" in p else "multi") + "_g3t")
    elif args.model_type == "geocalib":
        for o in optim_modes:
            if "multi" in o or "shared" in o:
                comparison_modes.append("geocalib_shared")
            elif "single" in o or "non" in o:
                comparison_modes.append("geocalib_non_shared")
    elif args.model_type == "anycalib":
        comparison_modes.append("anycalib_non_shared")
    elif args.model_type == "droidcalib":
        comparison_modes.append("droidcalib_shared")
    else:  # ours
        for p in pred_modes:
            prefix = "single" if "single" in p else "multi"
            for o in optim_modes:
                if "multi" in o or "shared" in o:
                    comparison_modes.append(f"{prefix}_shared")
                elif "single" in o or "non" in o:
                    comparison_modes.append(f"{prefix}_non_shared")
    comparison_modes = list(dict.fromkeys(comparison_modes))
    print(f"Model: {args.model_type} | Methods: {comparison_modes}")
    if args.model_type == "geocalib":
        _cm = args.gc_camera_model
        _cm_desc = (f"auto → {_GC_AUTO_CAMERA_MODEL}" if _cm == "auto" else f"{_cm} (fixed)")
        print(f"GeoCalib camera model: {_cm_desc}\nGeoCalib weights: {args.checkpoint}")

    model, anycalib_cam_id = load_main_model(args, device)

    summary = None
    per_seq_results = None
    summary, per_seq_results = run_quant_eval(
        quant_seqs, model, comparison_modes, args, device, anycalib_cam_id
    )

    def _fmt_block(tag, s, indent="    "):
        n = s.get("n_seq", "?")
        _sc = s.get("succ")
        if _sc:
            _hd = (f"  succ={_sc['n_ok']}/{_sc['n_seq']} "
                   f"({100.0 * _sc['rate']:.1f}%)")
            if _sc.get("n_na"):
                _hd += f"  n/a={_sc['n_na']}(N<warmup)"
            _hd += (f"  init={_sc['n_initialized']}/{_sc['n_seq']}"
                    f"  kf_med={_sc['keyframes_median']:.0f}")
            print(f"{indent}<{tag}>  n_seq={n}{_hd}")
            _bad = {k: v for k, v in _sc["by_status"].items() if k != "ok"}
            if _bad:
                print(f"{indent}    fail_by_status: {_bad}")
        else:
            print(f"{indent}<{tag}>  n_seq={n}")
        for mk, lab in [("roll", "Roll "), ("pitch", "Pitch"), ("vfov", "VFOV ")]:
            ak = f"auc_{mk}"
            print(f"{indent}  {lab}: {s[mk]['mean']:6.3f}° ({s[mk]['median']:5.3f}°) "
                  f"  AUC@1/5/10 = {s[f'{ak}@1']:.1f}/{s[f'{ak}@5']:.1f}/{s[f'{ak}@10']:.1f}")
        print(f"{indent}  Focal: {s['focal_rel']['mean']:6.3f}  ({s['focal_rel']['median']:5.3f})")
        if "pixel_err" in s:
            print(f"{indent}  Pixel: {s['pixel_err']['mean']:6.3f}px ({s['pixel_err']['median']:5.3f}px)")
        # AnyCalib-aligned model-agnostic metrics (coexist with legacy above)
        if "ac_vfov" in s:
            print(f"{indent}  [ac] vFoV: {s['ac_vfov']['mean']:6.3f}° ({s['ac_vfov']['median']:5.3f}°)"
                  f"  RE: {s['ac_reproj']['mean']:6.3f}px ({s['ac_reproj']['median']:5.3f}px)"
                  f"  AE: {s['ac_ang']['mean']:6.3f}° ({s['ac_ang']['median']:5.3f}°)")
        if "ac_reproj_ng" in s:
            print(f"{indent}  [ac] RE_ng: {s['ac_reproj_ng']['mean']:6.3f}px ({s['ac_reproj_ng']['median']:5.3f}px); in-image fraction: {s['ac_reproj_vf']['mean']:5.1f}% ({s['ac_reproj_vf']['median']:5.1f}%)")
        _timing = ("t_inference_ms", "ms_per_frame", "fps", "gpu_mem_mb")
        _short = [f"{k}={v['n']}" for k, v in s.items()
                  if isinstance(v, dict) and "n" in v and k not in _timing
                  and v["n"] != s.get("n_seq")]
        if _short:
            print(f"{indent}  Fewer valid samples than sequences: {', '.join(_short)}")
        # legacy AE (N=40 corner grid) — old-vs-new AE pair
        if "ae_old" in s:
            print(f"{indent}  [old] AE: {s['ae_old']['mean']:6.3f}° ({s['ae_old']['median']:5.3f}°)")

    print("\n" + "=" * 130)
    print(f"RESULTS SUMMARY (2d3ds-mv / {args.model_type.upper()})  "
          f"--- by cam_id --- Format: Mean (Median)  [eucm solver={args.eucm_solver}]")
    print("=" * 130)
    for v in sorted(summary.keys()):
        print(f"\n--- N views = {v} ---")
        for mode in comparison_modes:
            s = summary[v][mode]
            print(f"  [{mode}]  (combined n_seq={s.get('n_seq','?')})")
            _fmt_block("ALL", s, indent="    ")
            for cam, cs in s.get("by_cam", {}).items():
                _fmt_block(cam, cs, indent="    ")
                if cam == "eucm" and cs.get("bands"):
                    for bname, bs in cs["bands"].items():
                        _fmt_block(f"eucm vFoV {bname}", bs, indent="      ")
    print("=" * 130)

    suffix = f"_{args.tag}" if args.tag else ""
    out_name = f"stanford2d3d_multiview_{args.model_type}{suffix}{diagnostic_suffix(vars(args))}.json"
    write_result(output_path / out_name, "stanford2d3d",
                 summary, per_seq_results, vars(args))
    print(f"Quantitative results → {output_path / out_name}")


# ---------------------------------------------------------------------------
# Quantitative evaluation — separated for readability
# ---------------------------------------------------------------------------

def run_quant_eval(quant_seqs, model, comparison_modes, args, device, anycalib_cam_id):
    test_view_counts = [int(v) for v in args.view_steps.split(",")]
    max_views = max(test_view_counts)
    VIEW_UNION, VIEW_SEL = build_view_frame_plan(
        test_view_counts, args.frame_sampling, args.view_frame_mode, args.frame_grid)
    print(f"Frames: mode={args.view_frame_mode} grid={args.frame_grid or max_views}, union={VIEW_UNION}")
    for _n in sorted(VIEW_SEL):
        print(f"  views={_n:<3d}: {[VIEW_UNION[j] for j in VIEW_SEL[_n]]}")

    metric_keys = METRIC_KEYS

    global_results  = {v: {m: {k: [] for k in metric_keys} for m in comparison_modes}
                       for v in test_view_counts}
    per_seq_results = {v: {m: [] for m in comparison_modes} for v in test_view_counts}

    quant_seqs = select_eval_seqs(quant_seqs, args)
    num_to_test = len(quant_seqs)

    _n_pano = len({s["pano_stem"] for s in quant_seqs})
    _by_cam = Counter(s["type"] for s in quant_seqs)
    _by_str = Counter(seq_stratum(s) for s in quant_seqs)
    print(f"Quant: evaluating {num_to_test} sequences "
          f"(sampling={args.seq_sampling}, {_n_pano} unique panos) {dict(_by_cam)}")
    print(f"  Strata: {dict(sorted(_by_str.items()))}")

    dc_pred = None
    if args.model_type == "droidcalib":
        if not args.dc_pred_json:
            raise SystemExit("DroidCalib scoring requires --dc_pred_json from stage 1.")
        _dc = json.load(open(args.dc_pred_json))
        dc_pred = _dc["preds"]
        args._droidcalib_diagnostic = droid_diagnostic(_dc)
        validate_droid_frames(dc_pred, VIEW_UNION, VIEW_SEL)
        _want = [s["video_stem"] for s in quant_seqs]
        _got = _dc.get("seq_order", [])
        if list(_got) != list(_want):
            _miss = set(_want) - set(_got); _extra = set(_got) - set(_want)
            raise SystemExit(
                f"DroidCalib stages use different sequence IDs. Missing from stage 1: {len(_miss)},e.g. {list(_miss)[:3]}; only in stage 1: {len(_extra)}, e.g. {list(_extra)[:3]}.")
        print(f"Loaded matching stage-1 DroidCalib predictions for {len(_got)} sequences.")

    skipped = 0
    total_evaluated = 0
    eucm_fail_count = [0]

    for s_idx in tqdm(range(num_to_test), desc="Quant"):
        seq = quant_seqs[s_idx]
        seq_name = f"{seq['video_stem']}"
        cam_type_seq = seq["type"]   # 'pinhole' or 'simple_radial'
        if anycalib_cam_id == "auto":
            _AUTO_MAP = {"pinhole": "pinhole", "radial:1": "radial:1", "eucm": "eucm"}
            if cam_type_seq not in _AUTO_MAP:
                raise ValueError(
                    f"--cam_id auto does not map {cam_type_seq!r} for {seq_name}; known families: {sorted(_AUTO_MAP)}.")
            ac_cid_seq = _AUTO_MAP[cam_type_seq]
        else:
            ac_cid_seq = anycalib_cam_id

        try:
            frame_ids = VIEW_UNION

            frames, _, _ = read_mp4_frames(seq["video_path"], frame_ids)
            gt_all = compute_seq_gt(seq, frame_ids)
            gt = gt_all
            orig_h = gt_all["orig_h"]

            preprocessed_batch = None
            gc_imgs_all = []
            any_imgs_all = []
            scale_xs, scale_ys, H_nets, W_nets = [], [], [], []
            if args.model_type in ("ours", "vggt", "g3t"):
                if args.model_type == "g3t" and args.g3t_preproc == "native":
                    preprocessed_batch, H_n, W_n, sx, sy, _Ho, _Wo = preprocess_frames_g3t_pad(
                        frames, target_size=args.img_size, load_res=args.g3t_load_res, source=args.g3t_source)
                else:
                    preprocessed_batch, H_n, W_n, sx, sy, _Ho, _Wo = preprocess_frames_backbone_crop(
                        frames, target_size=args.img_size)
                H_nets = [H_n] * len(frames); W_nets = [W_n] * len(frames)
                scale_xs = [sx] * len(frames); scale_ys = [sy] * len(frames)
            else:
                _is_640 = args.model_type in ("geocalib", "droidcalib", "anycalib")
                H_nets = [orig_h if _is_640 else 0] * len(frames)
                W_nets = [gt["orig_w"] if _is_640 else 0] * len(frames)
                scale_xs = [1.0] * len(frames); scale_ys = [1.0] * len(frames)
                for fr in frames:
                    if args.model_type == "geocalib":
                        gc_imgs_all.append(
                            torch.from_numpy(fr).float().permute(2, 0, 1).to(device) / 255.0)
                    elif args.model_type == "anycalib":
                        any_imgs_all.append(
                            torch.from_numpy(fr).float().permute(2, 0, 1).to(device) / 255.0)

            for n_views in test_view_counts:
                if n_views not in VIEW_SEL:
                    continue
                sel = VIEW_SEL[n_views]
                gt = slice_gt(gt_all, sel)
                gc_imgs = [gc_imgs_all[j] for j in sel] if gc_imgs_all else []
                any_imgs = [any_imgs_all[j] for j in sel] if any_imgs_all else []

                imgs_batch = None; Hi = Wi = 0
                if args.model_type in ("ours", "vggt", "g3t"):
                    imgs_batch = preprocessed_batch[sel].to(device)
                    Hi, Wi = imgs_batch.shape[-2:]

                # ---- timing init ----
                mode_inference_ms = {}
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()

                # Independent calibration and VGGT baseline prediction
                merged_fields = merged_confs = None
                single_pose_enc = []
                uses_calibration_backbone = args.model_type in ("ours", "vggt")
                if uses_calibration_backbone and any("single" in m for m in comparison_modes):
                    if torch.cuda.is_available(): torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    list_f, list_c = [], []
                    for i in range(n_views):
                        with torch.no_grad():
                            out = model(imgs_batch[i:i+1].unsqueeze(0))
                        if "pose_enc" in out:
                            single_pose_enc.append(out["pose_enc"].squeeze(0))
                        if "uni_camera_fields" in out:
                            f_i, c_i = _extract_field_pred(out, Hi, Wi, args.field_interp)
                            list_f.append(f_i); list_c.append(c_i)
                    if list_f:
                        merged_fields = torch.cat(list_f, dim=0)
                        merged_confs  = torch.cat(list_c, dim=0)
                    if single_pose_enc:
                        single_pose_enc = torch.cat(single_pose_enc, dim=0).unsqueeze(0)
                    if torch.cuda.is_available(): torch.cuda.synchronize()
                    t_single = (time.perf_counter() - t0) * 1000
                    for m in comparison_modes:
                        if "single" in m: mode_inference_ms[m] = t_single

                # Joint calibration and VGGT baseline prediction
                fields_multi = confs_multi = None
                multi_pose_enc = None
                if uses_calibration_backbone and any("multi" in m for m in comparison_modes):
                    if torch.cuda.is_available(): torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    with torch.no_grad():
                        out_m = model(imgs_batch.unsqueeze(0))
                    if "pose_enc" in out_m:
                        multi_pose_enc = out_m["pose_enc"]
                    if "uni_camera_fields" in out_m:
                        fields_multi, confs_multi = _extract_field_pred(out_m, Hi, Wi, args.field_interp)
                    if torch.cuda.is_available(): torch.cuda.synchronize()
                    t_multi = (time.perf_counter() - t0) * 1000
                    for m in comparison_modes:
                        if "multi" in m: mode_inference_ms[m] = t_multi

                # ---- G3T inference ----
                g3t_enc_single = None
                g3t_enc_multi = None
                if args.model_type == "g3t":
                    _amp_dtype = None
                    if (not args.g3t_no_amp) and torch.cuda.is_available():
                        _amp_dtype = (torch.bfloat16
                                      if torch.cuda.get_device_capability()[0] >= 8
                                      else torch.float16)

                    def _g3t_forward(x):
                        """x: (B,N,3,H,W) → local_pose_enc (B,N,6)。"""
                        if _amp_dtype is not None:
                            with torch.amp.autocast("cuda", dtype=_amp_dtype):
                                preds = model(images=x)
                        else:
                            preds = model(images=x)
                        enc = preds["local_pose_enc"]
                        return enc[-1] if isinstance(enc, (list, tuple)) else enc

                    if any("single" in m for m in comparison_modes):
                        if torch.cuda.is_available(): torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        _arr = []
                        for i in range(n_views):
                            with torch.no_grad():
                                _arr.append(_g3t_forward(imgs_batch[i:i+1].unsqueeze(0)))
                        g3t_enc_single = torch.cat(_arr, dim=1)     # (1, N, 6)
                        if torch.cuda.is_available(): torch.cuda.synchronize()
                        _t = (time.perf_counter() - t0) * 1000
                        for m in comparison_modes:
                            if "single" in m: mode_inference_ms[m] = _t

                    if any("multi" in m for m in comparison_modes):
                        if torch.cuda.is_available(): torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        with torch.no_grad():
                            g3t_enc_multi = _g3t_forward(imgs_batch.unsqueeze(0))  # (1,N,6)
                        if torch.cuda.is_available(): torch.cuda.synchronize()
                        _t = (time.perf_counter() - t0) * 1000
                        for m in comparison_modes:
                            if "multi" in m: mode_inference_ms[m] = _t

                # ---- GeoCalib calibrate ----
                gc_results_single = gc_results_shared = None
                gc_cm = None
                if any("geocalib" in m for m in comparison_modes):
                    gc_cm = gc_camera_model_for(args, cam_type_seq)
                    if "geocalib_non_shared" in comparison_modes:
                        if torch.cuda.is_available(): torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        gc_results_single = [model.calibrate(gc_imgs[i], camera_model=gc_cm)
                                             for i in range(n_views)]
                        if torch.cuda.is_available(): torch.cuda.synchronize()
                        mode_inference_ms["geocalib_non_shared"] = (time.perf_counter() - t0) * 1000
                    if "geocalib_shared" in comparison_modes:
                        if torch.cuda.is_available(): torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        gc_batch = torch.stack(gc_imgs[:n_views])
                        gc_results_shared = model.calibrate(
                            gc_batch, camera_model=gc_cm, shared_intrinsics=True)
                        if torch.cuda.is_available(): torch.cuda.synchronize()
                        mode_inference_ms["geocalib_shared"] = (time.perf_counter() - t0) * 1000

                # ---- AnyCalib predict ----
                anycalib_intrinsics = None
                if any("anycalib" in m for m in comparison_modes):
                    if torch.cuda.is_available(): torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    arr = []
                    for i in range(n_views):
                        with torch.no_grad():
                            res = model.predict(any_imgs[i], cam_id=ac_cid_seq)
                        arr.append(res["intrinsics"])
                    anycalib_intrinsics = torch.stack(arr)
                    if torch.cuda.is_available(): torch.cuda.synchronize()
                    mode_inference_ms["anycalib_non_shared"] = (time.perf_counter() - t0) * 1000

                gpu_mem_mb = (torch.cuda.max_memory_allocated() / 1024 ** 2
                              if torch.cuda.is_available() else 0.0)

                for mode_name in comparison_modes:
                    seq_metrics = {k: [] for k in metric_keys}
                    eucm_init_fail = []
                    dc_entry_meta = None

                    _OURS_MODES = ["single_shared", "single_non_shared",
                                   "multi_shared", "multi_non_shared"]
                    if mode_name in _OURS_MODES and cam_type_seq == "eucm":
                        is_shared = "shared" in mode_name and "non_shared" not in mode_name
                        f_in = merged_fields if "single" in mode_name else fields_multi
                        c_src = merged_confs if "single" in mode_name else confs_multi
                        _Hi_f, _Wi_f = f_in.shape[-2], f_in.shape[-1]
                        if torch.cuda.is_available(): torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        _ss = args.solver_scale
                        if _ss != 1.0:
                            _Hs, _Ws = int(round(_Hi_f * _ss)), int(round(_Wi_f * _ss))
                            f_sol = F.interpolate(f_in.float(), size=(_Hs, _Ws), mode="bilinear",
                                                  align_corners=False)
                            c_sol = (None if c_src is None else
                                     F.interpolate(c_src.float(), size=(_Hs, _Ws), mode="bilinear",
                                                   align_corners=False))
                        else:
                            _Hs, _Ws, f_sol, c_sol = _Hi_f, _Wi_f, f_in, c_src
                        _sx, _sy = _Wi_f / _Ws, _Hi_f / _Hs

                        def _up_params(pp):
                            """Restore focal lengths and principal points to network pixels; keep alpha and beta unchanged."""
                            if _ss == 1.0:
                                return pp
                            return pp * pp.new_tensor([_sx, _sy, _sx, _sy, 1.0, 1.0])

                        shared_params = None   # list[(6,)] per view, or None
                        shared_upc = None
                        if is_shared:
                            valid_s = torch.ones((n_views, _Hs, _Ws), dtype=torch.bool,
                                                 device=f_in.device)
                            upc0 = torch.tensor([0.0, -1.0, 0.0], device=f_in.device,
                                                dtype=torch.float32).expand(n_views, 3)
                            w_s = (c_sol[:n_views, 0].float()
                                   if (args.eucm_solver == "lm" and c_sol is not None
                                       and not args.eucm_no_conf) else None)


                            if (args.eucm_solver == "lm" and args.eucm_jac_mode.startswith("analytic")):
                                try:
                                    _pb, _ub, _ib = solve_eucm_batch(
                                        f_sol[:n_views, :2].float(), f_sol[:n_views, 2:3].float(), valid_s,
                                        _Hs, _Ws, _Ws / 2.0, _Hs / 2.0, shared_intrinsics=True,
                                        weights=w_s, max_iter=args.eucm_max_iter,
                                        jac_mode=args.eucm_jac_mode, damping_mode=args.eucm_damping,
                                        robust=args.eucm_robust,
                                        robust_scale_up=args.eucm_robust_scale,
                                        robust_scale_lat=args.eucm_robust_scale)
                                    eucm_init_fail = _ib["init_fail"]
                                    shared_params = [_up_params(_pb[0])] * n_views
                                    shared_upc = [_ub[i] for i in range(n_views)]
                                except Exception as _e:
                                    if eucm_fail_count[0] < 5:
                                        print(f"  [eucm-shared-fail] {seq_name[:40]}: "
                                              f"{type(_e).__name__}: {str(_e)[:120]}")
                                    eucm_fail_count[0] += 1
                                    solver_diagnostics["exception"] = f"{type(_e).__name__}: {str(_e)[:200]}"
                            else:
                                _per = [_annulus_init(f_sol[j, 2:3].float(), valid_s[j],
                                                      _Ws / 2.0, _Hs / 2.0)
                                        for j in range(n_views)]
                                eucm_init_fail = [1.0 if p is None else 0.0 for p in _per]
                                _ok = [p for p in _per if p is not None]
                                _sh_init = None
                                if _ok:
                                    import statistics as _st
                                    _sh_init = {
                                        "fx": _st.median([p["fx"] for p in _ok]),
                                        "fy": _st.median([p["fy"] for p in _ok]),
                                        "alpha": _st.median([p["alpha"] for p in _ok]),
                                        "beta": _st.median([p["beta"] for p in _ok]),
                                        "roll": [(_per[j] or {}).get("roll", 0.0) for j in range(n_views)],
                                        "pitch": [(_per[j] or {}).get("pitch", 0.0) for j in range(n_views)],
                                    }
                                try:
                                    p_sh, upc_sh, _hist_sh = solve_eucm_lm_shared(
                                        f_sol[:n_views, :2].float(), f_sol[:n_views, 2:3].float(),
                                        valid_s, upc0, _Hs, _Ws, _Ws / 2.0, _Hs / 2.0,
                                        init=_sh_init,
                                        estimate_gravity=True, max_iter=args.eucm_max_iter,
                                        weights=w_s,
                                        jac_mode=args.eucm_jac_mode,
                                        damping_mode=args.eucm_damping,
                                        robust=args.eucm_robust,
                                        robust_scale_up=args.eucm_robust_scale,
                                        robust_scale_lat=args.eucm_robust_scale,
                                    )
                                    shared_params = [_up_params(p_sh)] * n_views
                                    shared_upc = [upc_sh[i] for i in range(n_views)]
                                except Exception as _e:
                                    if eucm_fail_count[0] < 5:
                                        print(f"  [eucm-shared-fail] {seq_name[:40]}: "
                                              f"{type(_e).__name__}: {str(_e)[:120]}")
                                    eucm_fail_count[0] += 1
                                    solver_diagnostics["exception"] = f"{type(_e).__name__}: {str(_e)[:200]}"

                        _sb = None
                        if (not is_shared and args.eucm_solver == "lm"
                                and args.eucm_jac_mode.startswith("analytic")):
                            _vb = torch.ones((n_views, _Hs, _Ws), dtype=torch.bool, device=f_in.device)
                            _wb = (c_sol[:n_views, 0].float()
                                   if (c_sol is not None and not args.eucm_no_conf) else None)
                            try:
                                _pb, _ub, _ib = solve_eucm_batch(
                                    f_sol[:n_views, :2].float(), f_sol[:n_views, 2:3].float(), _vb,
                                    _Hs, _Ws, _Ws / 2.0, _Hs / 2.0, shared_intrinsics=False,
                                    weights=_wb, max_iter=args.eucm_max_iter,
                                    damping_mode=args.eucm_damping)
                                _sb = (_pb, _ub, _ib["init_fail"])
                            except Exception as _e:
                                if eucm_fail_count[0] < 5:
                                    print(f"  Retrying EUCM one frame at a time for {seq_name[:40]}: {type(_e).__name__}: {str(_e)[:120]}")
                        for i in range(n_views):
                            if is_shared and shared_params is None:
                                for k in metric_keys:
                                    seq_metrics[k].append(float("nan"))
                                continue
                            if is_shared:
                                params_est = shared_params[i]
                                up_c_est = shared_upc[i]
                            elif _sb is not None:
                                params_est, up_c_est = _sb[0][i], _sb[1][i]
                                eucm_init_fail.append(_sb[2][i])
                            else:
                                valid_i = torch.ones((_Hs, _Ws), dtype=torch.bool,
                                                     device=f_in.device)
                                dummy_up = torch.tensor([0.0, -1.0, 0.0],
                                                        device=f_in.device, dtype=torch.float32)
                                # Perspective-field confidence → soft weights (LM only;
                                # solve_eucm/LBFGS has no `weights` arg). None ⇒ unweighted.
                                w_i = (c_sol[i, 0].float()
                                       if (args.eucm_solver == "lm" and c_sol is not None
                                           and not args.eucm_no_conf)
                                       else None)
                                # Two-stage: annulus closed-form init (α,β,fx from
                                # lat field) → LM refine. Without this the bare
                                # solver starts at α=0.5,β=1 and gets stuck in a
                                # local min for wide-FoV (>120°) EUCM.
                                _init = _annulus_init(f_sol[i, 2:3].float(), valid_i,
                                                      _Ws / 2.0, _Hs / 2.0)
                                eucm_init_fail.append(1.0 if _init is None else 0.0)
                                try:
                                    _eucm_solve = (solve_eucm_lm if args.eucm_solver == "lm"
                                                   else solve_eucm)
                                    _extra = ({"weights": w_i,
                                               "damping_mode": args.eucm_damping,
                                               "jac_mode": ("analytic" if args.eucm_jac_mode.startswith("analytic")
                                                            else "autograd")}
                                              if args.eucm_solver == "lm" else {})
                                    params_est, up_c_est, _ = _eucm_solve(
                                        f_sol[i, :2].float(), f_sol[i, 2:3].float(), valid_i, dummy_up,
                                        _Hs, _Ws, _Ws / 2.0, _Hs / 2.0,
                                        init=_init,
                                        estimate_gravity=True,
                                        max_iter=args.eucm_max_iter,
                                        **_extra,
                                    )
                                except Exception as _e:
                                    if eucm_fail_count[0] < 5:
                                        print(f"  [eucm-solve-fail] {seq_name[:40]} f{i}: "
                                              f"{type(_e).__name__}: {str(_e)[:120]}")
                                    eucm_fail_count[0] += 1
                                    for k in metric_keys:
                                        seq_metrics[k].append(float("nan"))
                                    continue
                            if not is_shared:
                                params_est = _up_params(params_est)
                            sy_i = scale_ys[i]
                            p_focal_orig = float(params_est[1]) / sy_i
                            p_vfov = eucm_vfov_from_params(params_est, _Hi_f, _Wi_f)
                            _pg = Gravity(up_c_est.float().view(3))
                            p_roll  = float(_pg.roll.item())
                            p_pitch = float(_pg.pitch.item())
                            g_vfov  = gt["g_vfov"][i]; g_focal = gt["g_focal"][i]
                            seq_metrics["roll"].append(math.degrees(angle_diff(p_roll,  gt["g_roll"][i])))
                            seq_metrics["pitch"].append(math.degrees(abs(p_pitch - gt["g_pitch"][i])))
                            seq_metrics["vfov"].append(math.degrees(abs(p_vfov - g_vfov)))
                            seq_metrics["focal_rel"].append(abs((p_focal_orig - g_focal) / g_focal))
                            # up/lat MAE (network space): render GT eucm PF via
                            # EUCM.compute_up_lat_field(GT params + GT gravity),
                            # compare to predicted field. Isolates *field prediction*
                            # quality from *solver* quality (which drives vfov/focal).
                            try:
                                _gt_eucm_mae = torch.tensor(
                                    [g_focal * sy_i, g_focal * sy_i, _Wi_f / 2.0, _Hi_f / 2.0,
                                     gt["alpha"], gt["beta"]],
                                    device=f_in.device, dtype=torch.float32)
                                _gt_upc_i = _rp_to_up(
                                    torch.tensor(float(gt["g_roll"][i]), device=f_in.device),
                                    torch.tensor(float(gt["g_pitch"][i]), device=f_in.device))
                                with torch.no_grad():
                                    _gu, _gl, _ = EUCM.compute_up_lat_field(
                                        _gt_eucm_mae, _Hi_f, _Wi_f, _gt_upc_i, device=f_in.device)
                                    _up_mae_e = (f_in[i, :2] - _gu).abs().mean().item()
                                    _lat_mae_e = (f_in[i, 2:3] - _gl).abs().mean().item()
                                seq_metrics["up_mae"].append(float(_up_mae_e))
                                seq_metrics["lat_mae"].append(float(_lat_mae_e))
                            except Exception:
                                seq_metrics["up_mae"].append(float("nan"))
                                seq_metrics["lat_mae"].append(float("nan"))
                            _gt_eucm_net = torch.tensor(
                                [g_focal * sy_i, g_focal * sy_i, _Wi_f / 2.0, _Hi_f / 2.0,
                                 gt["alpha"], gt["beta"]],
                                device=f_in.device, dtype=torch.float32)
                            seq_metrics["pixel_err"].append(
                                reproj_px_err_eucm(_gt_eucm_net, params_est,
                                                   _Hi_f, _Wi_f, orig_h))
                            # AnyCalib-aligned ac_* metrics (distortion-aware).
                            # Build EUCMCamera (._data = [W,H,fx,fy,cx,cy,α,β]) for
                            # pred & GT; A(solver)==B(EUCMCamera) verified (fp64).
                            _ac_cams = None
                            try:
                                _pe = params_est
                                _inv_s = 1.0 / sy_i
                                _ow, _oh = float(gt["orig_w"]), float(orig_h)
                                pred_cam = EUCMCamera(torch.tensor(
                                    [_ow, _oh,
                                     float(_pe[0]) * _inv_s, float(_pe[1]) * _inv_s,
                                     float(_pe[2]) * _inv_s, float(_pe[3]) * _inv_s,
                                     float(_pe[4]), float(_pe[5])],
                                    dtype=torch.float64, device=f_in.device))
                                gt_cam = EUCMCamera(torch.tensor(
                                    [_ow, _oh, g_focal, g_focal,
                                     _ow / 2.0, _oh / 2.0, gt["alpha"], gt["beta"]],
                                    dtype=torch.float64, device=f_in.device))
                                _ac_cams = (pred_cam, gt_cam)
                            except Exception:
                                pass
                            _append_ac_metrics(seq_metrics, _ac_cams)
                        if torch.cuda.is_available(): torch.cuda.synchronize()
                        mode_inference_ms[mode_name] = mode_inference_ms.get(mode_name, 0.0) + \
                            (time.perf_counter() - t0) * 1000

                    elif mode_name in _OURS_MODES:
                        is_shared = "shared" in mode_name and "non_shared" not in mode_name
                        f_in = merged_fields if "single" in mode_name else fields_multi
                        c_in = merged_confs  if "single" in mode_name else confs_multi
                        optimizer = LMOptimizer({
                            "camera_model": {"radial:1": "simple_radial"}.get(cam_type_seq, cam_type_seq),
                            "num_steps":    args.num_steps,
                            "shared_intrinsics": is_shared,
                            "early_stop":   args.early_stop,
                        }).to(device)
                        _ss = args.solver_scale
                        if _ss != 1.0:
                            _Hs = int(round(f_in.shape[-2] * _ss)); _Ws = int(round(f_in.shape[-1] * _ss))
                            f_in_s = F.interpolate(f_in.float(), size=(_Hs, _Ws), mode="bilinear", align_corners=False)
                            c_in_s = (None if c_in is None else
                                      F.interpolate(c_in.float(), size=(_Hs, _Ws), mode="bilinear", align_corners=False))
                        else:
                            f_in_s, c_in_s = f_in, c_in
                        solver_input = {
                            "up_field":       f_in_s[:, :2],
                            "latitude_field": f_in_s[:, 2:3],
                            "up_confidence":  c_in_s,
                            "latitude_confidence": c_in_s,
                            "image":          imgs_batch,
                            "scales":         torch.ones((n_views, 2), device=device),
                        }
                        if torch.cuda.is_available(): torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        res_opt = optimizer(solver_input)
                        if _ss != 1.0:
                            res_opt["camera"] = res_opt["camera"].scale(
                                (f_in.shape[-1] / _Ws, f_in.shape[-2] / _Hs))
                        if torch.cuda.is_available(): torch.cuda.synchronize()
                        t_lm = (time.perf_counter() - t0) * 1000
                        mode_inference_ms[mode_name] = mode_inference_ms.get(mode_name, 0.0) + t_lm

                        _Hi_f, _Wi_f = f_in.shape[-2], f_in.shape[-1]

                        for i in range(n_views):
                            sy_i = scale_ys[i]; H_n_i = H_nets[i]
                            p_roll = res_opt["gravity"].roll[i].item()
                            p_pitch = res_opt["gravity"].pitch[i].item()
                            p_vfov_net = res_opt["camera"].vfov[i].item()
                            p_focal_net  = (H_n_i / 2.0) / math.tan(p_vfov_net / 2.0)
                            p_focal_orig = p_focal_net / sy_i
                            p_vfov       = 2.0 * math.atan(orig_h / (2.0 * p_focal_orig))

                            g_vfov  = gt["g_vfov"][i]
                            g_focal = gt["g_focal"][i]
                            seq_metrics["roll"].append(math.degrees(angle_diff(p_roll,  gt["g_roll"][i])))
                            seq_metrics["pitch"].append(math.degrees(abs(p_pitch - gt["g_pitch"][i])))
                            seq_metrics["vfov"].append(math.degrees(abs(p_vfov - g_vfov)))
                            seq_metrics["focal_rel"].append(abs((p_focal_orig - g_focal) / g_focal))

                            _g_focal_net_i = g_focal * sy_i
                            # GeoCalib k1 = k1_hat*(f/h)^2（siclib base_camera.py:80）；
                            _k1_gc = (gt["k1_hat"] * (_g_focal_net_i / _Hi_f) ** 2
                                      if cam_type_seq == "radial:1" else 0.0)
                            _gt_cam_i = SimpleRadial(torch.tensor(
                                [[_Wi_f, _Hi_f, _g_focal_net_i, _g_focal_net_i,
                                  _Wi_f / 2.0, _Hi_f / 2.0, _k1_gc]],
                                device=f_in.device, dtype=f_in.dtype))
                            _gt_grav_i = Gravity.from_rp(
                                torch.tensor([gt["g_roll"][i]], device=f_in.device, dtype=f_in.dtype),
                                torch.tensor([gt["g_pitch"][i]], device=f_in.device, dtype=f_in.dtype),
                            )
                            with torch.no_grad():
                                _gt_up_i, _gt_lat_i = get_perspective_field(_gt_cam_i, _gt_grav_i)
                                _up_mae_i = (f_in[i:i+1, :2] - _gt_up_i).abs().mean().item()
                                _lat_mae_i = (f_in[i:i+1, 2:3] - _gt_lat_i).abs().mean().item()
                            seq_metrics["up_mae"].append(float(_up_mae_i))
                            seq_metrics["lat_mae"].append(float(_lat_mae_i))

                            _gt_cam_px = SimpleRadial(torch.tensor(
                                [[_Wi_f, _Hi_f, _g_focal_net_i, _g_focal_net_i,
                                  _Wi_f / 2.0, _Hi_f / 2.0, _k1_gc]],
                                device=f_in.device, dtype=torch.float32))
                            seq_metrics["pixel_err"].append(
                                reproj_px_err_gc(_gt_cam_px, res_opt["camera"][i:i + 1],
                                                 _Hi_f, _Wi_f, orig_h))
                            # AnyCalib-aligned ac_* metrics (pinhole/radial: reduce
                            # to legacy vfov/RE/AE up to grid/offset, but reported
                            # under unified ac_* keys for cross-model comparison).
                            _pred_cam_i = res_opt["camera"][i:i + 1]
                            if not isinstance(_pred_cam_i, SimpleRadial):
                                _pred_cam_i = SimpleRadial(_pred_cam_i._data)
                            _ac_cams = None
                            try:
                                _s_orig = 1.0 / sy_i
                                _ac_cams = (_pred_cam_i.scale(_s_orig),
                                            _gt_cam_px.scale(_s_orig))
                            except Exception:
                                pass
                            _append_ac_metrics(seq_metrics, _ac_cams)

                    elif mode_name in ["single_vggt", "multi_vggt"]:
                        curr_enc = single_pose_enc if "single" in mode_name else multi_pose_enc
                        if curr_enc is None or (isinstance(curr_enc, list) and not curr_enc):
                            continue
                        _, intri = pose_encoding_to_extri_intri(curr_enc, image_size_hw=(Hi, Wi))
                        for i in range(n_views):
                            sy_i = scale_ys[i]
                            _K = intri[0, i]
                            p_fx_net = float(_K[0, 0]); p_fy_net = float(_K[1, 1])
                            p_cx_net = float(_K[0, 2]); p_cy_net = float(_K[1, 2])
                            p_focal_orig = p_fy_net / sy_i
                            p_vfov       = 2.0 * math.atan(orig_h / (2.0 * p_focal_orig))

                            g_vfov  = gt["g_vfov"][i]; g_focal = gt["g_focal"][i]
                            seq_metrics["roll"].append(float("nan"))
                            seq_metrics["pitch"].append(float("nan"))
                            seq_metrics["vfov"].append(math.degrees(abs(p_vfov - g_vfov)))
                            seq_metrics["focal_rel"].append(abs((p_focal_orig - g_focal) / g_focal))
                            seq_metrics["up_mae"].append(float("nan"))
                            seq_metrics["lat_mae"].append(float("nan"))

                            _gt_net, _gt_ac = build_gt_cams(
                                cam_type_seq, g_focal, sy_i, Hi, Wi, orig_h, gt["orig_w"],
                                gt["k1_hat"], gt["alpha"], gt["beta"], device)
                            _pred_net = SimpleRadial(torch.tensor(
                                [[float(Wi), float(Hi), p_fx_net, p_fy_net,
                                  p_cx_net, p_cy_net, 0.0]],
                                dtype=torch.float32, device=device))
                            seq_metrics["pixel_err"].append(
                                reproj_px_err_gc(_gt_net, _pred_net, Hi, Wi, orig_h))
                            _ac_cams = None
                            try:
                                _ac_cams = (_pred_net.scale(1.0 / sy_i), _gt_ac)
                            except Exception:
                                pass
                            _append_ac_metrics(seq_metrics, _ac_cams)

                    elif mode_name in ["single_g3t", "multi_g3t"]:
                        curr_enc = g3t_enc_single if "single" in mode_name else g3t_enc_multi
                        if curr_enc is None:
                            continue
                        _g3t_pose_dec = upstream_g3t(args.g3t_source).decode_pose
                        g2c_ext, intri = _g3t_pose_dec(
                            curr_enc.float(), image_size_hw=(Hi, Wi),
                            pose_encoding_type="noT_quaR_FoV", build_intrinsics=True)
                        for i in range(n_views):
                            sy_i = scale_ys[i]
                            _K = intri[0, i]
                            p_fx_net = float(_K[0, 0]); p_fy_net = float(_K[1, 1])
                            p_cx_net = float(_K[0, 2]); p_cy_net = float(_K[1, 2])
                            _fm = args.g3t_focal_mode
                            if _fm == "fx":
                                p_fy_net = p_fx_net
                            elif _fm == "fy":
                                p_fx_net = p_fy_net
                            elif _fm == "mean":
                                p_fx_net = p_fy_net = 0.5 * (p_fx_net + p_fy_net)
                            p_focal_orig = p_fy_net / sy_i
                            p_vfov       = 2.0 * math.atan(orig_h / (2.0 * p_focal_orig))

                            _up_cam = (float(args.g3t_up_sign)
                                       * g2c_ext[0, i, :3, :3][:, 1]).detach().float().cpu()
                            _p_grav = Gravity(_up_cam)
                            p_roll  = float(_p_grav.roll.item())
                            p_pitch = float(_p_grav.pitch.item())

                            g_vfov  = gt["g_vfov"][i]; g_focal = gt["g_focal"][i]
                            seq_metrics["roll"].append(
                                math.degrees(angle_diff(p_roll, gt["g_roll"][i])))
                            seq_metrics["pitch"].append(
                                math.degrees(abs(p_pitch - gt["g_pitch"][i])))
                            seq_metrics["vfov"].append(math.degrees(abs(p_vfov - g_vfov)))
                            seq_metrics["focal_rel"].append(abs((p_focal_orig - g_focal) / g_focal))
                            seq_metrics["up_mae"].append(float("nan"))
                            seq_metrics["lat_mae"].append(float("nan"))

                            _gt_net, _gt_ac = build_gt_cams(
                                cam_type_seq, g_focal, sy_i, Hi, Wi, orig_h, gt["orig_w"],
                                gt["k1_hat"], gt["alpha"], gt["beta"], device)
                            _pred_net = SimpleRadial(torch.tensor(
                                [[float(Wi), float(Hi), p_fx_net, p_fy_net,
                                  p_cx_net, p_cy_net, 0.0]],
                                dtype=torch.float32, device=device))
                            seq_metrics["pixel_err"].append(
                                reproj_px_err_gc(_gt_net, _pred_net, Hi, Wi, orig_h))
                            _ac_cams = None
                            try:
                                _ac_cams = (_pred_net.scale(1.0 / sy_i), _gt_ac)
                            except Exception:
                                pass
                            _append_ac_metrics(seq_metrics, _ac_cams)

                    elif mode_name in ["geocalib_non_shared", "geocalib_shared"]:
                        for i in range(n_views):
                            if mode_name == "geocalib_non_shared":
                                _res_i = gc_results_single[i]
                                cam_i  = _res_i["camera"]
                                grav_i = _res_i["gravity"]
                                _f_up  = _res_i.get("up_field")
                                _f_lat = _res_i.get("latitude_field")
                            else:
                                _res_i = gc_results_shared
                                cam_i  = _res_i["camera"][i:i+1]
                                grav_i = _res_i["gravity"][i:i+1]
                                _f_up  = (_res_i["up_field"][i:i+1]
                                          if "up_field" in _res_i else None)
                                _f_lat = (_res_i["latitude_field"][i:i+1]
                                          if "latitude_field" in _res_i else None)
                            sy_i  = scale_ys[i]                     # ≡ 1.0
                            H_n_i = H_nets[i]; W_n_i = W_nets[i]    # ≡ 640
                            p_roll  = grav_i.roll.item()
                            p_pitch = grav_i.pitch.item()
                            p_focal_orig = cam_i.f[..., 1].item()
                            p_vfov  = 2.0 * math.atan(orig_h / (2.0 * p_focal_orig))

                            g_vfov  = gt["g_vfov"][i]; g_focal = gt["g_focal"][i]
                            seq_metrics["roll"].append(math.degrees(angle_diff(p_roll,  gt["g_roll"][i])))
                            seq_metrics["pitch"].append(math.degrees(abs(p_pitch - gt["g_pitch"][i])))
                            seq_metrics["vfov"].append(math.degrees(abs(p_vfov - g_vfov)))
                            seq_metrics["focal_rel"].append(abs((p_focal_orig - g_focal) / g_focal))

                            _gt_net, _gt_ac = build_gt_cams(
                                cam_type_seq, g_focal, sy_i, H_n_i, W_n_i,
                                orig_h, gt["orig_w"], gt["k1_hat"],
                                gt["alpha"], gt["beta"], device)

                            try:
                                _gu, _gl = build_gt_field(
                                    cam_type_seq, g_focal, sy_i, H_n_i, W_n_i,
                                    gt["k1_hat"], gt["alpha"], gt["beta"],
                                    gt["g_roll"][i], gt["g_pitch"][i], device)
                                seq_metrics["up_mae"].append(
                                    float((_f_up.float() - _gu.float()).abs().mean().item()))
                                seq_metrics["lat_mae"].append(
                                    float((_f_lat.float() - _gl.float()).abs().mean().item()))
                            except Exception:
                                seq_metrics["up_mae"].append(float("nan"))
                                seq_metrics["lat_mae"].append(float("nan"))

                            _pred_cam_i = cam_i.float()
                            if isinstance(_pred_cam_i, Pinhole):
                                _pred_cam_i = SimpleRadial(_pred_cam_i._data)
                            seq_metrics["pixel_err"].append(
                                reproj_px_err_gc(_gt_net, _pred_cam_i, H_n_i, W_n_i, orig_h))
                            _ac_cams = None
                            try:
                                _ac_cams = (_pred_cam_i.scale(1.0 / sy_i), _gt_ac)
                            except Exception:
                                pass
                            _append_ac_metrics(seq_metrics, _ac_cams)

                    elif mode_name == "droidcalib_shared":
                        _dc_e = (dc_pred or {}).get(str(n_views), {}).get(seq_name)
                        dc_entry_meta = _dc_e
                        _pred_cam = None
                        if _dc_e is not None and _dc_e.get("ok") and _dc_e.get("intr_orig"):
                            _pred_cam, _dc_xi, _dc_alpha = build_droidcalib_pred_cam(
                                _dc_e["intr_orig"], _dc_e.get("dc_camera_model", "pinhole"),
                                gt["orig_w"], orig_h, device)
                        if _pred_cam is None:
                            for i in range(n_views):
                                for k in metric_keys:
                                    seq_metrics[k].append(float("nan"))
                        else:
                            _gt_net, _gt_ac = build_gt_cams(
                                cam_type_seq, gt["g_focal"][0], 1.0, orig_h, gt["orig_w"],
                                orig_h, gt["orig_w"], gt["k1_hat"],
                                gt["alpha"], gt["beta"], device)
                            _is_mei = _dc_e.get("dc_camera_model") == "mei"
                            for i in range(n_views):
                                g_vfov = gt["g_vfov"][i]; g_focal = gt["g_focal"][i]
                                if _is_mei:
                                    _p6 = torch.tensor(
                                        [float(_pred_cam._data[2]), float(_pred_cam._data[3]),
                                         float(_pred_cam._data[4]), float(_pred_cam._data[5]),
                                         float(_pred_cam._data[6]), float(_pred_cam._data[7])],
                                        dtype=torch.float64, device=device)
                                    p_vfov = eucm_vfov_from_params(_p6, orig_h, gt["orig_w"])
                                    p_focal_orig = float(_pred_cam._data[3])
                                else:
                                    p_focal_orig = float(_pred_cam.f[..., 1].item())
                                    p_vfov = 2.0 * math.atan(orig_h / (2.0 * p_focal_orig))
                                seq_metrics["roll"].append(float("nan"))
                                seq_metrics["pitch"].append(float("nan"))
                                seq_metrics["vfov"].append(math.degrees(abs(p_vfov - g_vfov)))
                                seq_metrics["focal_rel"].append(
                                    abs((p_focal_orig - g_focal) / g_focal))
                                seq_metrics["up_mae"].append(float("nan"))
                                seq_metrics["lat_mae"].append(float("nan"))
                                try:
                                    seq_metrics["pixel_err"].append(reproj_px_err_gc(
                                        _gt_net, _pred_cam.float() if not _is_mei else _pred_cam,
                                        orig_h, gt["orig_w"], orig_h))
                                except Exception:
                                    seq_metrics["pixel_err"].append(float("nan"))
                                _append_ac_metrics(seq_metrics, (_pred_cam, _gt_ac))

                    elif mode_name == "anycalib_non_shared":
                        #
                        #
                        _ac_base = ac_cid_seq.partition(":")[0]
                        _ac_base = _ac_base[len("simple_"):] if _ac_base.startswith("simple_") else _ac_base
                        _vfov_ok = _ac_base in ("pinhole", "radial")
                        for i in range(n_views):
                            sy_i  = scale_ys[i]                     # ≡ 1.0
                            H_n_i = H_nets[i]; W_n_i = W_nets[i]    # ≡ 640
                            g_vfov  = gt["g_vfov"][i]; g_focal = gt["g_focal"][i]
                            _pred_cam = build_anycalib_pred_cam(
                                anycalib_intrinsics[i], ac_cid_seq,
                                gt["orig_w"], orig_h, device)
                            if _pred_cam is None:
                                for _k in metric_keys:
                                    seq_metrics[_k].append(float("nan"))
                                continue
                            _sz = [float(x) for x in _pred_cam.size.reshape(-1)[:2].tolist()]
                            assert _sz == [float(gt["orig_w"]), float(orig_h)], (
                                f"AnyCalib prediction size {_sz} differs from original size [{gt['orig_w']},{orig_h}].")
                            _gt_net, _gt_ac = build_gt_cams(
                                cam_type_seq, g_focal, sy_i, H_n_i, W_n_i,
                                orig_h, gt["orig_w"], gt["k1_hat"],
                                gt["alpha"], gt["beta"], device)
                            seq_metrics["roll"].append(float("nan"))
                            seq_metrics["pitch"].append(float("nan"))
                            seq_metrics["up_mae"].append(float("nan"))
                            seq_metrics["lat_mae"].append(float("nan"))
                            if _vfov_ok:
                                p_focal_orig = float(_pred_cam.f[..., 1].reshape(-1)[0])
                                p_vfov = 2.0 * math.atan(orig_h / (2.0 * p_focal_orig))
                                seq_metrics["vfov"].append(math.degrees(abs(p_vfov - g_vfov)))
                                seq_metrics["focal_rel"].append(
                                    abs((p_focal_orig - g_focal) / g_focal))
                            else:
                                seq_metrics["vfov"].append(float("nan"))
                                seq_metrics["focal_rel"].append(float("nan"))
                            seq_metrics["pixel_err"].append(
                                reproj_px_err_gc(_gt_net, _pred_cam,
                                                 H_n_i, W_n_i, orig_h))
                            _append_ac_metrics(seq_metrics, (_pred_cam, _gt_ac))

                    entry = {"seq": seq_name, "cam_type": cam_type_seq,
                             "frame_ids": [int(frame_ids[j]) for j in sel],
                             "gt_vfov_deg": math.degrees(gt["g_vfov"][0])}
                    for k in metric_keys:
                        valid = [x for x in seq_metrics[k] if not math.isnan(x)]
                        val = float(np.mean(valid)) if valid else float("nan")
                        global_results[n_views][mode_name][k].append(val)
                        entry[f"{k}_per_frame"] = seq_metrics[k]
                        entry[k] = val
                    entry["eucm_init_fail_per_frame"] = eucm_init_fail
                    entry["eucm_init_fail_n"] = int(sum(eucm_init_fail))
                    if gc_cm is not None:
                        entry["gc_camera_model"] = gc_cm
                    if dc_entry_meta is not None:
                        _i = dc_entry_meta.get("intr_orig") or []
                        entry["dc_ok"] = bool(dc_entry_meta.get("ok"))
                        entry["dc_status"] = dc_entry_meta.get("status")
                        entry["dc_camera_model"] = dc_entry_meta.get("dc_camera_model")
                        entry["dc_initialized"] = dc_entry_meta.get("is_initialized")
                        entry["dc_n_keyframes"] = dc_entry_meta.get("n_keyframes")
                        entry["dc_runtime_s"] = dc_entry_meta.get("runtime_s")
                        entry["dc_xi"] = float(_i[4]) if len(_i) > 4 else None
                        entry["dc_alpha"] = (float(_i[4]) / (1.0 + float(_i[4]))
                                             if len(_i) > 4 and abs(1.0 + float(_i[4])) > 1e-6
                                             else None)
                    t_inf = mode_inference_ms.get(mode_name, float("nan"))
                    entry["t_inference_ms"] = t_inf
                    entry["ms_per_frame"]   = t_inf / n_views if not math.isnan(t_inf) else float("nan")
                    entry["fps"]            = (1000.0 * n_views / t_inf
                                               if (not math.isnan(t_inf) and t_inf > 0) else float("nan"))
                    entry["gpu_mem_mb"]     = gpu_mem_mb
                    per_seq_results[n_views][mode_name].append(entry)

            total_evaluated += 1

        except Exception as e:
            import traceback
            print(f"Skipping seq {seq['video_stem']} due to error: {e}")
            traceback.print_exc()
            skipped += 1
            continue

    # ---- aggregation ----
    summary = {}
    timing_keys = ["t_inference_ms", "ms_per_frame", "fps", "gpu_mem_mb"]
    warmup_skip = 1
    auc_thresholds = AUC_THRESHOLDS
    auc_keys = AUC_KEYS
    eucm_bands = EUCM_BANDS

    def _agg(entries):
        return aggregate_entries(entries, metric_keys, auc_keys, auc_thresholds)

    for v in test_view_counts:
        summary[v] = {}
        for mode in comparison_modes:
            entries_all = per_seq_results[v][mode]
            summary[v][mode] = _agg(entries_all)
            cams_present = [c for c in ("pinhole", "radial:1", "eucm", "simple_radial")
                            if any(e["cam_type"] == c for e in entries_all)]
            by_cam = {}
            for c in cams_present:
                sub = [e for e in entries_all if e["cam_type"] == c]
                by_cam[c] = _agg(sub)
                if c == "eucm":
                    by_cam[c]["bands"] = {}
                    for bname, lo, hi in eucm_bands:
                        bsub = [e for e in sub if lo <= e.get("gt_vfov_deg", -1) < hi]
                        if bsub:
                            by_cam[c]["bands"][bname] = _agg(bsub)
            summary[v][mode]["by_cam"] = by_cam
            timed = entries_all[warmup_skip:]
            for tk in timing_keys:
                vals = [s[tk] for s in timed if not math.isnan(s.get(tk, float("nan")))]
                summary[v][mode][tk] = {
                    "mean":   float(np.mean(vals))   if vals else float("nan"),
                    "median": float(np.median(vals)) if vals else float("nan"),
                    "std":    float(np.std(vals))    if vals else float("nan"),
                    "n":      len(vals),
                }

    print(f"\nQuant: evaluated {total_evaluated}, skipped {skipped}")
    for v in test_view_counts:
        for mode in comparison_modes:
            f = summary.get(v, {}).get(mode, {}).get("eucm_init_fail")
            if f and f["n_frame"] and f["n_fail"]:
                print(f"  [views={v}/{mode}] Annulus initialization fell back to alpha=0.5 and beta=1 for {f['n_fail']}/{f['n_frame']} frames across {f['n_seq_any']} sequences.")
    return summary, per_seq_results


if __name__ == "__main__":
    main()
