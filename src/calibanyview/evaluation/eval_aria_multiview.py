"""Evaluate aria calibration."""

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

from ..dependencies import geocalib_dependencies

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
    aggregate_entries as _aggregate_entries,
)
from geocalib.gravity import Gravity

from siclib.geometry.gravity import Gravity

from ..geometry.eucm_solver import solve_eucm_batch, solve_eucm, solve_eucm_lm, solve_eucm_lm_shared, EUCM, _rp_to_up  # noqa: E402
from ..geometry.eucm_geocalib_adapter import EUCMCamera  # noqa: E402

from .fisheye624_camera import Fisheye624Camera  # noqa: E402

from .fisheye624_fields import lat_field as _f624_lat_field  # noqa: E402
from .fisheye624_fields import up_field as _f624_up_field    # noqa: E402


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
#
#


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
#
#
PRED_CAM_MODELS = ("pinhole", "simple_radial", "eucm")


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
METRIC_KEYS = ["roll", "pitch", "vfov", "focal_rel", "up_mae", "lat_mae", "pixel_err",
               # AnyCalib-aligned model-agnostic metrics (distortion-aware),
               # Include legacy metric columns in the same record.
               "ac_vfov", "ac_reproj", "ac_ang",
               "ac_reproj_ng", "ac_reproj_vf",
               # legacy AE (angular_error, N=40 corner grid) — old-vs-new pair
               "ae_old"]

_DC_SEQ_ORDER = []

AUC_THRESHOLDS = [1, 5, 10]
AUC_KEYS = ["roll", "pitch", "vfov"]


def aggregate_entries(entries, metric_keys=None, auc_keys=None, auc_thresholds=None):
    """Aggregate metrics using this dataset's default keys and thresholds."""
    return _aggregate_entries(
        entries,
        METRIC_KEYS if metric_keys is None else metric_keys,
        AUC_KEYS if auc_keys is None else auc_keys,
        AUC_THRESHOLDS if auc_thresholds is None else auc_thresholds,
    )


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
BLACK_MASK_R = 1.06


def fisheye_valid_mask(n, H, W, device, radius=BLACK_MASK_R):
    """Return a fixed boolean (N, H, W) mask for the circular support of the centered fisheye."""
    yy, xx = torch.meshgrid(
        torch.arange(H, device=device, dtype=torch.float32),
        torch.arange(W, device=device, dtype=torch.float32), indexing="ij")
    r = torch.hypot(xx - (W - 1) / 2.0, yy - (H - 1) / 2.0) / (min(H, W) / 2.0)
    return (r <= radius).unsqueeze(0).expand(n, H, W).contiguous()


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
from .aria_seqs import (  # noqa: E402
    enumerate_aria_seqs, seq_vfov_deg, seq_stratum, stratified_select, read_mp4_frames,
)
from .baseline_cams import build_droidcalib_pred_cam, build_anycalib_pred_cam  # noqa: E402


from .view_frame_plan import (  # noqa: E402,F401
    GT_PER_FRAME_KEYS, slice_gt, build_view_frame_plan)


def compute_seq_gt(seq: dict, frame_ids):
    """Load per-frame poses and Fisheye624 targets with original sizes from each clip. The metadata vFoV is in radians."""
    poses = np.load(seq["pose_path"])  # (81, 3, 4)
    if poses.shape[0] <= int(max(frame_ids)):
        raise ValueError(f"pose has {poses.shape[0]} frames, requested up to {max(frame_ids)}")

    cam_type = seq["type"]
    meta = seq["meta"]
    if cam_type != "fisheye624":
        raise ValueError(f"aria-mv expects cam_id='fisheye624', got {cam_type!r}")
    if "params" in meta:
        raise ValueError(
            "meta unexpectedly has `params` — this eval assumes the true-value aria "
            "schema (gt_params15 only). Check the dataset version.")

    orig_w, orig_h = int(meta["img_size"][0]), int(meta["img_size"][1])
    gt_params15 = [float(x) for x in meta["gt_params15"]]
    g_vfov_rad = float(meta["vfov"])
    g_focal_val = gt_params15[0]

    R_list, g_rolls, g_pitches, g_vfovs, g_focals = [], [], [], [], []
    for fid in frame_ids:
        R_c2w = poses[int(fid), :3, :3].astype(np.float32)
        R_list.append(R_c2w)

        g_cam = torch.from_numpy(R_c2w).float()[1, :]
        grav = Gravity(g_cam)
        g_rolls.append(float(grav.roll.item()))
        g_pitches.append(float(grav.pitch.item()))

        g_vfovs.append(g_vfov_rad)
        g_focals.append(g_focal_val)

    return {
        "R_c2w":   R_list,
        "g_roll":  g_rolls,
        "g_pitch": g_pitches,
        "g_vfov":  g_vfovs,
        "g_focal": g_focals,
        "orig_h":  orig_h,
        "orig_w":  orig_w,
        "cam_type": cam_type,
        "gt_params15": gt_params15,
        "img_size": (orig_w, orig_h),
        "device":   meta.get("device"),
        "stream":   meta.get("stream"),
        "x_fov": None, "xi": None,
        "k1": 0.0, "k1_hat": 0.0,
        "alpha": None, "beta": None, "eucm_params": None,
    }


# Metrics / AUC
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
#
# ---------------------------------------------------------------------------


def build_gt_cams(gt, sy, device, dtype=torch.float64):
    """Build the dataset ground-truth camera at network and original-image resolutions."""
    W = float(gt["orig_w"])
    H = float(gt["orig_h"])
    ac = Fisheye624Camera.from_params15(gt["gt_params15"], W, H,
                                       device=device, dtype=dtype)
    return ac.scale(sy), ac


def build_gt_field(gt_cam_net, roll, pitch, Hn, Wn):
    """Render ground-truth up (1, 2, H, W) and latitude (1, 1, H, W) fields for evaluation."""
    grav = Gravity.from_rp(torch.tensor(float(roll)), torch.tensor(float(pitch)))
    g_cam = grav.vec3d.reshape(3)
    with torch.no_grad():
        up = _f624_up_field(gt_cam_net, g_cam, Hn, Wn)      # (2, Hn, Wn)
        lat = _f624_lat_field(gt_cam_net, g_cam, Hn, Wn)
    return up.unsqueeze(0), lat.reshape(1, 1, Hn, Wn)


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
    num_to_test = (len(quant_seqs) if args.num_sequences == -1
                   else min(args.num_sequences, len(quant_seqs)))

    if args.subset_json:
        with open(args.subset_json) as _f:
            _sub = json.load(_f)
        _want = list(_sub["video_stems"])
        _have = {s["video_stem"]: s for s in quant_seqs}
        _miss = [w for w in _want if w not in _have]
        if _miss:
            raise SystemExit(
                f"Subset {args.subset_json} contains {len(_miss)}/{len(_want)} IDs absent from the selected data root or streams: {_miss[:3]}.")
        if verbose:
            print(f"Using {len(_want)} sequences from {args.subset_json}.")
        return [_have[w] for w in _want]
    if args.seq_sampling == "head":
        if verbose:
            _n_src = len({s["pano_stem"] for s in quant_seqs[:num_to_test]})
            _n_dev = len({s.get("device") for s in quant_seqs[:num_to_test]})
            print(f"Head sampling selects {num_to_test} clips from {_n_src} source sequences and {_n_dev} devices; nearby clips are correlated.")
            if _n_dev < 3:
                print("Fewer than three devices are represented.")
        return quant_seqs[:num_to_test]
    if args.seq_sampling == "random":
        _idx = sorted(random.Random(args.seed).sample(range(len(quant_seqs)), num_to_test))
        return [quant_seqs[i] for i in _idx]
    return stratified_select(quant_seqs, num_to_test)


# ---------------------------------------------------------------------------
# Quantitative inference helpers (extracted to keep main() readable)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description="Aria-ADT (aria-mv) Multi-view Eval")
    parser.add_argument("--sequence_manifest", type=Path)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--config", type=Path, help="Local model configuration")
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--solver_scale", type=float, default=1.0,
                        help='Resize fields before fitting and restore intrinsics to network resolution. Use 1.0 for full resolution.')
    parser.add_argument("--pred_cam_model", type=str, default="eucm",
                        choices=list(PRED_CAM_MODELS),
                        help='Predicted camera family. The ground-truth camera is defined by the dataset.')
    #
    #   `flat_idx_list[i] = base[vi[base]]`
    #
    #
    parser.add_argument("--black_mask", action="store_true", default=False,
                        help='Exclude pixels outside the fisheye circle from the EUCM fit.')
    parser.add_argument("--no_black_mask", dest="black_mask", action="store_false",
                        help='Disable the fisheye mask (default).')
    parser.add_argument("--black_mask_r", type=float, default=BLACK_MASK_R,
                        help='Fisheye mask radius in units of half the image side.')
    parser.add_argument("--only_valid_pose", action="store_true", default=True,
                        help='Exclude clips with constant ground-truth poses.')
    parser.add_argument("--keep_bad_pose", dest="only_valid_pose", action="store_false",
                        help='Retain clips with constant ground-truth poses for legacy evaluations.')
    parser.add_argument("--streams", type=str, default="214-1",
                        help='Comma-separated stream IDs. Use 214-1 for RGB or 1201-1,1201-2 for grayscale.')
    parser.add_argument("--seq_sampling", type=str, default="stratified",
                        choices=["head", "random", "stratified"],
                        help='Sequence selection: stratified by dataset metadata, seeded random, or the first N for legacy runs.')
    parser.add_argument("--num_sequences", type=int, default=-1,
                        help="Number of sequences to evaluate (-1 = all)")
    parser.add_argument("--subset_json", type=str, default=None,
                        help='JSON with the ordered video_stems shared by all methods. Overrides sequence sampling and count.')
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
                        default="results/aria_multiview")
    parser.add_argument("--tag", type=str, default="")

    parser.add_argument("--model_type", type=canonical_model_type, default="ours",
                        choices=["ours", "vggt", "g3t", "geocalib", "anycalib",
                                 "droidcalib"],
                        help="vggt: original VGGT pinhole baseline")
    parser.add_argument("--pred_mode", type=str, default="single-pred,multi-pred")
    parser.add_argument("--optim_mode", type=str, default="single-optim,multi-optim")
    parser.add_argument("--num_steps", type=int, default=30)
    parser.add_argument("--no_early_stop", action="store_false", dest="early_stop")
    parser.set_defaults(early_stop=True)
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
    #
    parser.add_argument("--dc_pred_json", type=str, default=None,
                        help='DroidCalib stage-1 JSON with intrinsics in original-image pixels.')
    parser.add_argument("--gc_camera_model", type=str, default=None,
                        choices=["pinhole", "simple_radial", "radial", "simple_divisional"],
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
    parser.add_argument("--dump_pred_params", action="store_true",
                        help='Record estimated shared intrinsics in original-image pixels.')


    args = parser.parse_args(argv)

    if args.model_type == "geocalib":
        if args.gc_camera_model is None:
            parser.error("GeoCalib on Aria requires an explicit --gc_camera_model.")
        print(f"GeoCalib camera model: {args.gc_camera_model}. --black_mask applies only to the Ours EUCM solver.")

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)

    _streams = tuple(s.strip() for s in args.streams.split(",") if s.strip())
    seqs = enumerate_aria_seqs(data_dir, streams=_streams)
    quant_types = ("fisheye624",)
    quant_seqs = [s for s in seqs if s["type"] in quant_types]
    if args.only_valid_pose:
        _n0 = len(quant_seqs)
        _keep = []
        for _s in quant_seqs:
            _P = np.load(_s["pose_path"])
            if not np.allclose(_P, _P[0], atol=1e-7):
                _keep.append(_s)
        quant_seqs = _keep
        print(f"Constant-pose filtering reduced the clip count from {_n0} to {len(quant_seqs)}.")
    from collections import Counter as _Counter
    _byc = _Counter(s["type"] for s in quant_seqs)
    _bys = _Counter(s["stream"] for s in quant_seqs)
    _byd = _Counter(s["device"] for s in quant_seqs)
    _bysz = _Counter(s["img_size"] for s in quant_seqs)
    print(f"Total sequences: {len(seqs)} | quant: {len(quant_seqs)} {dict(_byc)}")
    print(f"  streams={dict(_bys)}  devices={dict(_byd)}")
    print(f"  Image sizes: {dict(_bysz)}")
    if not quant_seqs:
        raise SystemExit(
            f"no sequences matched streams={_streams}. aria-mv streams are "
            "'214-1' (RGB) / '1201-1' / '1201-2' (SLAM).")

    # ---------- comparison_modes ----------
    pred_modes  = [m.strip() for m in args.pred_mode.split(",") if m.strip()]
    optim_modes = [m.strip() for m in args.optim_mode.split(",") if m.strip()]
    dc_pred = None
    if args.model_type == "droidcalib":
        if not args.dc_pred_json:
            parser.error("DroidCalib scoring requires --dc_pred_json from stage 1.")
        with open(args.dc_pred_json) as _f:
            _dcj = json.load(_f)
        dc_pred = _dcj["preds"]
        args._droidcalib_diagnostic = droid_diagnostic(_dcj)
        globals()["_DC_SEQ_ORDER"] = list(_dcj.get("seq_order", []))
        print(f"Reading DroidCalib stage-1 predictions from {args.dc_pred_json}.")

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
    elif args.model_type == "droidcalib":
        comparison_modes.append("droidcalib_shared")
    elif args.model_type == "anycalib":
        comparison_modes.append("anycalib_non_shared")
    else:
        for p in pred_modes:
            prefix = "single" if "single" in p else "multi"
            for o in optim_modes:
                if "multi" in o or "shared" in o:
                    comparison_modes.append(f"{prefix}_shared")
                elif "single" in o or "non" in o:
                    comparison_modes.append(f"{prefix}_non_shared")
    comparison_modes = list(dict.fromkeys(comparison_modes))
    print(f"Model: {args.model_type} | Methods: {comparison_modes}")
    if args.model_type == "ours":
        print(f"  pred camera model: {args.pred_cam_model}  (GT is always true Fisheye624)")

    model, anycalib_cam_id = load_main_model(args, device)

    summary = None
    per_seq_results = None
    summary, per_seq_results = run_quant_eval(
        quant_seqs, model, comparison_modes, args, device, anycalib_cam_id,
        dc_pred=dc_pred
    )

    def _fmt_block(tag, s, indent="    "):
        n = s.get("n_seq", "?")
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
    print(f"RESULTS SUMMARY (aria-mv / {args.model_type.upper()})  "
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
    out_name = f"aria_multiview_{args.model_type}{suffix}{diagnostic_suffix(vars(args))}.json"
    write_result(output_path / out_name, "aria",
                 summary, per_seq_results, vars(args))
    print(f"Quantitative results → {output_path / out_name}")


# ---------------------------------------------------------------------------
# Quantitative evaluation — separated for readability
# ---------------------------------------------------------------------------

def run_quant_eval(quant_seqs, model, comparison_modes, args, device, anycalib_cam_id,
                   dc_pred=None):
    test_view_counts = [int(v) for v in args.view_steps.split(",")]
    max_views = max(test_view_counts)
    VIEW_UNION, VIEW_SEL = build_view_frame_plan(
        test_view_counts, args.frame_sampling, args.view_frame_mode, args.frame_grid)
    if args.model_type == "droidcalib":
        validate_droid_frames(dc_pred or {}, VIEW_UNION, VIEW_SEL)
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

    if args.model_type == "droidcalib" and dc_pred is not None:
        _s1 = list(_DC_SEQ_ORDER)
        _s2 = [s["video_stem"] for s in quant_seqs]
        if set(_s1) != set(_s2):
            raise SystemExit(
                f"DroidCalib stages use different sequences. Only in stage 1: {sorted(set(_s1) - set(_s2))[:3]}; only in stage 2: {sorted(set(_s2) - set(_s1))[:3]}.")
        print(f"DroidCalib stage 1 has the same {len(_s2)} sequence IDs.")

    skipped = 0
    total_evaluated = 0
    eucm_fail_count = [0]

    for s_idx in tqdm(range(num_to_test), desc="Quant"):
        seq = quant_seqs[s_idx]
        seq_name = f"{seq['video_stem']}"
        cam_type_seq = seq["type"]
        pred_model = args.pred_cam_model    # 'pinhole' | 'simple_radial' | 'eucm'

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
                #
                _oh = int(orig_h); _ow = int(gt["orig_w"])
                H_nets = [_oh] * len(frames); W_nets = [_ow] * len(frames)
                scale_xs = [1.0] * len(frames); scale_ys = [1.0] * len(frames)
                for fr in frames:
                    if args.model_type == "droidcalib":
                        break
                    if args.model_type == "geocalib":
                        gc_imgs_all.append(
                            torch.from_numpy(fr).float().permute(2, 0, 1).to(device) / 255.0)
                    else:  # anycalib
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
                    gc_cm = args.gc_camera_model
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
                            res = model.predict(any_imgs[i], cam_id=anycalib_cam_id)
                        arr.append(res["intrinsics"])
                    anycalib_intrinsics = torch.stack(arr)
                    if torch.cuda.is_available(): torch.cuda.synchronize()
                    mode_inference_ms["anycalib_non_shared"] = (time.perf_counter() - t0) * 1000

                gpu_mem_mb = (torch.cuda.max_memory_allocated() / 1024 ** 2
                              if torch.cuda.is_available() else 0.0)

                for mode_name in comparison_modes:
                    seq_metrics = {k: [] for k in metric_keys}
                    dc_entry_meta = None
                    eucm_init_fail = []
                    predicted_intrinsics = None

                    _OURS_MODES = ["single_shared", "single_non_shared",
                                   "multi_shared", "multi_non_shared"]
                    if mode_name in _OURS_MODES and pred_model == "eucm":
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
                            valid_s = (fisheye_valid_mask(n_views, _Hs, _Ws,
                                                          f_in.device, args.black_mask_r)
                                       if args.black_mask else
                                       torch.ones((n_views, _Hs, _Ws), dtype=torch.bool,
                                                  device=f_in.device))
                            upc0 = torch.tensor([0.0, -1.0, 0.0], device=f_in.device,
                                                dtype=torch.float32).expand(n_views, 3)
                            w_s = (c_sol[:n_views, 0].float()
                                   if (args.eucm_solver == "lm" and c_src is not None
                                       and not args.eucm_no_conf) else None)
                            if args.black_mask and w_s is not None:
                                w_s = w_s * valid_s.to(w_s.dtype)
                            # Two-stage: per-frame annulus init → median shared
                            # intrinsics + per-frame gravity → joint LM refine.
                            if args.eucm_solver == "lm" and args.eucm_jac_mode.startswith("analytic"):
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
                                    p_sh, upc_sh, _ = solve_eucm_lm_shared(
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

                        if is_shared and shared_params is not None and args.dump_pred_params:
                            p_sh = shared_params[0]
                            _inv = 1.0 / scale_ys[0]
                            _p = [float(x) for x in p_sh.detach().cpu()]
                            predicted_intrinsics = {
                                "model": "eucm",
                                "frame_ids": [int(VIEW_UNION[j]) for j in sel],
                                "orig_hw": [int(orig_h), int(gt["orig_w"])],
                                "fx": _p[0] * _inv, "fy": _p[1] * _inv,
                                "cx": _p[2] * _inv, "cy": _p[3] * _inv,
                                "alpha": _p[4], "beta": _p[5],
                            }

                        _sb = None
                        if (not is_shared and args.eucm_solver == "lm"
                                and args.eucm_jac_mode.startswith("analytic")):
                            _vb = (fisheye_valid_mask(n_views, _Hs, _Ws, f_in.device, args.black_mask_r)
                                   if args.black_mask else
                                   torch.ones((n_views, _Hs, _Ws), dtype=torch.bool, device=f_in.device))
                            _wb = (c_sol[:n_views, 0].float()
                                   if (c_sol is not None and not args.eucm_no_conf) else None)
                            if args.black_mask and _wb is not None:
                                _wb = _wb * _vb.to(_wb.dtype)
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
                                valid_i = (fisheye_valid_mask(1, _Hs, _Ws, f_in.device,
                                                              args.black_mask_r)[0]
                                           if args.black_mask else
                                           torch.ones((_Hs, _Ws), dtype=torch.bool,
                                                      device=f_in.device))
                                dummy_up = torch.tensor([0.0, -1.0, 0.0],
                                                        device=f_in.device, dtype=torch.float32)
                                # Perspective-field confidence → soft weights (LM only;
                                # solve_eucm/LBFGS has no `weights` arg). None ⇒ unweighted.
                                w_i = (c_sol[i, 0].float()
                                       if (args.eucm_solver == "lm" and c_src is not None
                                           and not args.eucm_no_conf)
                                       else None)
                                if args.black_mask and w_i is not None:
                                    w_i = w_i * valid_i.to(w_i.dtype)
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
                                               "jac_mode": ("analytic" if args.eucm_jac_mode.startswith("analytic") else "autograd")}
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
                            seq_metrics["up_mae"].append(float("nan"))
                            seq_metrics["lat_mae"].append(float("nan"))
                            try:
                                _gt_net_px, _ = build_gt_cams(gt, sy_i, f_in.device)
                                _pe_n = params_est
                                _pred_net_px = EUCMCamera(torch.tensor(
                                    [_Wi_f, _Hi_f,
                                     float(_pe_n[0]), float(_pe_n[1]),
                                     float(_pe_n[2]), float(_pe_n[3]),
                                     float(_pe_n[4]), float(_pe_n[5])],
                                    dtype=torch.float64, device=f_in.device))
                                seq_metrics["pixel_err"].append(
                                    reproj_px_err_gc(_gt_net_px, _pred_net_px,
                                                     _Hi_f, _Wi_f, orig_h))
                            except Exception:
                                seq_metrics["pixel_err"].append(float("nan"))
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
                                _, gt_cam = build_gt_cams(gt, sy_i, f_in.device)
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
                            "camera_model": pred_model,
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

                            _gt_net_i, _gt_ac_i = build_gt_cams(gt, sy_i, f_in.device)

                            seq_metrics["up_mae"].append(float("nan"))
                            seq_metrics["lat_mae"].append(float("nan"))

                            try:
                                seq_metrics["pixel_err"].append(
                                    reproj_px_err_gc(_gt_net_i, res_opt["camera"][i:i + 1],
                                                     _Hi_f, _Wi_f, orig_h))
                            except Exception:
                                seq_metrics["pixel_err"].append(float("nan"))
                            # AnyCalib-aligned ac_* metrics (pinhole/radial: reduce
                            # to legacy vfov/RE/AE up to grid/offset, but reported
                            # under unified ac_* keys for cross-model comparison).
                            _pred_cam_i = res_opt["camera"][i:i + 1]
                            if not isinstance(_pred_cam_i, SimpleRadial):
                                _pred_cam_i = SimpleRadial(_pred_cam_i._data)
                            _ac_cams = None
                            try:
                                _s_orig = 1.0 / sy_i
                                _ac_cams = (_pred_cam_i.scale(_s_orig), _gt_ac_i)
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

                            _gt_net, _gt_ac = build_gt_cams(gt, sy_i, device)
                            _pred_net = SimpleRadial(torch.tensor(
                                [[float(Wi), float(Hi), p_fx_net, p_fy_net,
                                  p_cx_net, p_cy_net, 0.0]],
                                dtype=torch.float32, device=device))
                            try:
                                seq_metrics["pixel_err"].append(
                                    reproj_px_err_gc(_gt_net, _pred_net, Hi, Wi, orig_h))
                            except Exception:
                                seq_metrics["pixel_err"].append(float("nan"))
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

                            _gt_net, _gt_ac = build_gt_cams(gt, sy_i, device)
                            _pred_net = SimpleRadial(torch.tensor(
                                [[float(Wi), float(Hi), p_fx_net, p_fy_net,
                                  p_cx_net, p_cy_net, 0.0]],
                                dtype=torch.float32, device=device))
                            try:
                                seq_metrics["pixel_err"].append(
                                    reproj_px_err_gc(_gt_net, _pred_net, Hi, Wi, orig_h))
                            except Exception:
                                seq_metrics["pixel_err"].append(float("nan"))
                            _ac_cams = None
                            try:
                                _ac_cams = (_pred_net.scale(1.0 / sy_i), _gt_ac)
                            except Exception:
                                pass
                            _append_ac_metrics(seq_metrics, _ac_cams)

                    elif mode_name in ["geocalib_non_shared", "geocalib_shared"]:
                        for i in range(n_views):
                            if mode_name == "geocalib_non_shared":
                                cam_i  = gc_results_single[i]["camera"]
                                grav_i = gc_results_single[i]["gravity"]
                            else:
                                cam_i  = gc_results_shared["camera"][i:i+1]
                                grav_i = gc_results_shared["gravity"][i:i+1]
                                if args.dump_pred_params and i == 0:
                                    predicted_intrinsics = {
                                        "model": gc_cm,
                                        "frame_ids": [int(VIEW_UNION[j]) for j in sel],
                                        "orig_hw": [int(orig_h), int(gt["orig_w"])],
                                        "data": [float(x) for x in
                                                 cam_i._data.reshape(-1).detach().cpu()],
                                    }
                            sy_i  = scale_ys[i]                     # ≡ 1.0
                            H_n_i = H_nets[i]; W_n_i = W_nets[i]
                            p_roll  = grav_i.roll.item()
                            p_pitch = grav_i.pitch.item()
                            p_focal_orig = cam_i.f[..., 1].item()
                            p_vfov  = 2.0 * math.atan(orig_h / (2.0 * p_focal_orig))

                            g_vfov  = gt["g_vfov"][i]; g_focal = gt["g_focal"][i]
                            seq_metrics["roll"].append(math.degrees(angle_diff(p_roll,  gt["g_roll"][i])))
                            seq_metrics["pitch"].append(math.degrees(abs(p_pitch - gt["g_pitch"][i])))
                            seq_metrics["vfov"].append(math.degrees(abs(p_vfov - g_vfov)))
                            seq_metrics["focal_rel"].append(abs((p_focal_orig - g_focal) / g_focal))

                            _gt_net_i, _gt_ac_i = build_gt_cams(gt, sy_i, device)

                            seq_metrics["up_mae"].append(float("nan"))
                            seq_metrics["lat_mae"].append(float("nan"))

                            _pred_cam_i = cam_i.float()
                            if isinstance(_pred_cam_i, Pinhole):
                                _pred_cam_i = SimpleRadial(_pred_cam_i._data)

                            try:
                                seq_metrics["pixel_err"].append(
                                    reproj_px_err_gc(_gt_net_i, _pred_cam_i,
                                                     H_n_i, W_n_i, orig_h))
                            except Exception:
                                seq_metrics["pixel_err"].append(float("nan"))
                            _ac_cams = None
                            try:
                                _ac_cams = (_pred_cam_i.scale(1.0 / sy_i), _gt_ac_i)
                            except Exception:
                                pass
                            _append_ac_metrics(seq_metrics, _ac_cams)

                    elif mode_name == "droidcalib_shared":
                        _dc_e = (dc_pred or {}).get(str(n_views), {}).get(seq["video_stem"])
                        dc_entry_meta = _dc_e
                        _ow = int(gt["orig_w"])
                        _pred_cam = None
                        if _dc_e is not None and _dc_e.get("ok") and _dc_e.get("intr_orig"):
                            _pred_cam, _dc_xi, _dc_alpha = build_droidcalib_pred_cam(
                                _dc_e["intr_orig"], _dc_e.get("dc_camera_model", "pinhole"),
                                _ow, orig_h, device)
                        if _pred_cam is None:
                            for i in range(n_views):
                                for k in METRIC_KEYS:
                                    seq_metrics[k].append(float("nan"))
                        else:
                            _sz = [float(x) for x in _pred_cam.size.reshape(-1)[:2].tolist()]
                            assert _sz == [float(_ow), float(orig_h)], (
                                f"DroidCalib prediction size {_sz} differs from original size [{_ow},{orig_h}] for {seq['video_stem']}.")
                            _gt_net, _gt_ac = build_gt_cams(gt, 1.0, device)
                            _is_mei = _dc_e.get("dc_camera_model") == "mei"
                            for i in range(n_views):
                                g_vfov = gt["g_vfov"][i]; g_focal = gt["g_focal"][i]
                                if _is_mei:
                                    _p6 = torch.tensor(
                                        [float(_pred_cam._data[2]), float(_pred_cam._data[3]),
                                         float(_pred_cam._data[4]), float(_pred_cam._data[5]),
                                         float(_pred_cam._data[6]), float(_pred_cam._data[7])],
                                        dtype=torch.float64, device=device)
                                    p_vfov = eucm_vfov_from_params(_p6, orig_h, _ow)
                                else:
                                    p_vfov = 2.0 * math.atan(
                                        orig_h / (2.0 * float(_pred_cam.f[..., 1].reshape(-1)[0])))
                                seq_metrics["roll"].append(float("nan"))
                                seq_metrics["pitch"].append(float("nan"))
                                seq_metrics["up_mae"].append(float("nan"))
                                seq_metrics["lat_mae"].append(float("nan"))
                                seq_metrics["vfov"].append(math.degrees(abs(p_vfov - g_vfov)))
                                _pf = float(_pred_cam.f[..., 1].reshape(-1)[0])
                                seq_metrics["focal_rel"].append(abs((_pf - g_focal) / g_focal))
                                seq_metrics["pixel_err"].append(
                                    reproj_px_err_gc(_gt_net, _pred_cam, orig_h, _ow, orig_h))
                                _append_ac_metrics(seq_metrics, (_pred_cam, _gt_ac))

                    elif mode_name == "anycalib_non_shared":
                        #
                        _ow = int(gt["orig_w"])
                        _ac_base = anycalib_cam_id.partition(":")[0]
                        _ac_base = _ac_base[len("simple_"):] if _ac_base.startswith("simple_") else _ac_base
                        _vfov_ok = _ac_base in ("pinhole", "radial")
                        _gt_net, _gt_ac = build_gt_cams(gt, 1.0, device)
                        for i in range(n_views):
                            g_vfov  = gt["g_vfov"][i]; g_focal = gt["g_focal"][i]
                            _pred_cam = build_anycalib_pred_cam(
                                anycalib_intrinsics[i], anycalib_cam_id,
                                _ow, orig_h, device)
                            if _pred_cam is None:
                                for _k in metric_keys:
                                    seq_metrics[_k].append(float("nan"))
                                continue
                            _sz = [float(x) for x in _pred_cam.size.reshape(-1)[:2].tolist()]
                            assert _sz == [float(_ow), float(orig_h)], (
                                f"AnyCalib prediction size {_sz} differs from original size [{_ow},{orig_h}] for {seq['video_stem']}.")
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
                                                 orig_h, _ow, orig_h))
                            _append_ac_metrics(seq_metrics, (_pred_cam, _gt_ac))

                    entry = {"seq": seq_name, "cam_type": cam_type_seq,
                             "frame_ids": [int(frame_ids[j]) for j in sel],
                             "device": seq.get("device"), "stream": seq.get("stream"),
                             "img_size": list(seq.get("img_size", ())),
                             "pred_cam_model": pred_model,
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
                    if predicted_intrinsics is not None:
                        entry["exp3_pred"] = predicted_intrinsics
                    if mode_name == "droidcalib_shared":
                        _m = dc_entry_meta or {}
                        entry["dc_ok"] = bool(_m.get("ok", False))
                        entry["dc_status"] = _m.get("status", "missing")
                        entry["dc_camera_model"] = _m.get("dc_camera_model")
                        entry["dc_initialized"] = _m.get("is_initialized")
                        entry["dc_n_keyframes"] = _m.get("n_keyframes")
                        entry["dc_runtime_s"] = _m.get("runtime_s", float("nan"))
                        entry["dc_sf"] = _m.get("sf")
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
    def _agg(entries):
        return aggregate_entries(entries, metric_keys)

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
            for _dk, _fld in (("by_device", "device"), ("by_stream", "stream")):
                _grp = {}
                for _gn in sorted({e.get(_fld) for e in entries_all if e.get(_fld)}):
                    _grp[_gn] = _agg([e for e in entries_all if e.get(_fld) == _gn])
                if _grp:
                    summary[v][mode][_dk] = _grp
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
