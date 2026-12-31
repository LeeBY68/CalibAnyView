"""Ray metrics aligned with AnyCalib and adapted in the GeoCalib evaluation fork."""
from __future__ import annotations

import math
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F

from ..dependencies import geocalib_dependencies
from ..geometry.eucm_solver import EUCM
from ..geometry.fov import agnostic_vfov
from ..geometry.pf2eucm_annulus import annulus_init_from_lat

geocalib_dependencies()

from siclib.models.utils.metrics import angular_error
from siclib.utils.conversions import rad2deg
from siclib.geometry.base_camera import BaseCamera

_AC_KEYS = ("ac_vfov", "ac_reproj", "ac_ang", "ae_old", "ac_reproj_ng", "ac_reproj_vf")


def agnostic_vfov_error(pred_cam: BaseCamera, target_cam: BaseCamera) -> torch.Tensor:
    """|vFoV_pred - vFoV_gt| in degrees, both via boundary-ray unprojection."""
    return rad2deg(torch.abs(agnostic_vfov(pred_cam) - agnostic_vfov(target_cam)))



def _full_pixel_grid(cam: BaseCamera) -> torch.Tensor:
    """Full H*W grid of pixel *centers* (offset 0.5), shape (H*W, 2).

    Matches AnyCalib pixel_grid_coords(offset=0.5): origin at top-left corner
    of the top-left pixel, so +0.5 gives pixel centers.
    """
    W, H = cam.size[0].unbind(-1) if cam.size.ndim > 1 else cam.size.unbind(-1)
    w, h = int(W.item()), int(H.item())
    x = torch.arange(w, device=cam.device, dtype=cam.dtype)
    y = torch.arange(h, device=cam.device, dtype=cam.dtype)
    grid = torch.stack(torch.meshgrid(x, y, indexing="xy"), dim=-1) + 0.5
    return grid.reshape(-1, 2)



def agnostic_reproj_error(pred_cam: BaseCamera, target_cam: BaseCamera) -> torch.Tensor:
    """AnyCalib reprojection error (pixels), round-trip form.

    grid(pixel centers) -> GT full-model unproject -> pred full-model project
    -> distance to original grid. Distortion-aware on both sides; reduces to
    the pinhole case when neither camera has distortion. Mirrors AnyCalib
    simple_pipeline_rays 'mean reprojection error'.
    """
    g = target_cam if target_cam.shape == () else target_cam[0]
    p = pred_cam if pred_cam.shape == () else pred_cam[0]
    grid = _full_pixel_grid(g)
    bearings, valid_u = g.image2world(grid)
    bearings = bearings.reshape(-1, 3)
    xy_pred, valid_p = p.world2image(bearings)
    xy_pred = xy_pred.reshape(-1, 2)
    err = torch.linalg.norm(grid - xy_pred, dim=-1)
    mask = _combine_valid(valid_u, valid_p, err)
    return err[mask]



def agnostic_angular_error(pred_cam: BaseCamera, target_cam: BaseCamera) -> torch.Tensor:
    """AnyCalib angular unprojection error (degrees), full-grid form.

    Full H*W grid of pixel centers, GT and pred each unproject to unit rays,
    geodesic distance 2*asin(0.5*||x-y||). Mirrors AnyCalib 'mean angular
    error'. Differs from angular_error() above, which subsamples 40x40 at
    pixel corners (offset 0).
    """
    g = target_cam if target_cam.shape == () else target_cam[0]
    p = pred_cam if pred_cam.shape == () else pred_cam[0]
    grid = _full_pixel_grid(g)
    rg, valid_g = g.image2world(grid)
    rp, valid_p = p.image2world(grid)
    rg = F.normalize(rg.reshape(-1, 3), dim=-1)
    rp = F.normalize(rp.reshape(-1, 3), dim=-1)
    chordal = torch.linalg.norm(rg - rp, dim=-1)
    eps = torch.finfo(chordal.dtype).eps
    geo = 2 * torch.asin((0.5 * chordal).clamp(0, 1 - eps))
    ang = rad2deg(geo)
    mask = _combine_valid(valid_g, valid_p, ang)
    return ang[mask]



def _combine_valid(v1, v2, ref: torch.Tensor) -> torch.Tensor:
    """Combine two optional validity masks into one, flattened to ref's length."""
    def flat(v):
        return None if v is None else v.reshape(-1)
    v1, v2 = flat(v1), flat(v2)
    if v1 is None and v2 is None:
        return torch.ones_like(ref, dtype=torch.bool)
    if v1 is None:
        return v2
    if v2 is None:
        return v1
    return v1 & v2



def _mask_or_true(m, n, device):
    """Return a flat validity mask, or an all-true mask if sizes differ."""
    if m is None:
        return torch.ones(n, dtype=torch.bool, device=device)
    m = m.reshape(-1)
    if m.numel() != n:
        return torch.ones(n, dtype=torch.bool, device=device)
    return m


def ac_reproj_dual(pred_cam, gt_cam):
    """Return gated mean, ungated mean and valid fraction from a shared pixel grid."""
    g = gt_cam if gt_cam.shape == () else gt_cam[0]
    p = pred_cam if pred_cam.shape == () else pred_cam[0]
    grid = _full_pixel_grid(g)                       # (M,2)
    n = grid.shape[0]
    dev = grid.device

    bearings, v_un = g.image2world(grid)
    bearings = bearings.reshape(-1, 3)
    p2d, visible = p.project(bearings)
    p2d, m_dist = p.distort(p2d)
    p2d = p.denormalize(p2d).reshape(-1, 2)

    err = torch.linalg.norm(grid - p2d, dim=-1)
    m_ng = (_mask_or_true(v_un, n, dev) & _mask_or_true(visible, n, dev)
            & _mask_or_true(m_dist, n, dev))
    if not bool(m_ng.any()):
        return float("nan"), float("nan"), float("nan")
    m_gated = m_ng & _mask_or_true(p.in_image(p2d.unsqueeze(0)), n, dev)

    ng = float(err[m_ng].mean())
    gated = float(err[m_gated].mean()) if bool(m_gated.any()) else float("nan")
    vf = 100.0 * float(m_gated.sum()) / float(m_ng.sum())
    return gated, ng, vf


def _append_ac_metrics(seq_metrics, cams):
    """Append each metric independently so a failure in one does not suppress the others."""
    if cams is None:
        for k in _AC_KEYS:
            seq_metrics[k].append(float("nan"))
        return
    pred_cam, gt_cam = cams
    for k, fn in (("ac_vfov", agnostic_vfov_error),
                  ("ac_ang", agnostic_angular_error),
                  ("ae_old", angular_error)):
        try:
            v = fn(pred_cam, gt_cam)
            seq_metrics[k].append(float(v if v.ndim == 0 else v.mean()))
        except Exception:
            seq_metrics[k].append(float("nan"))
    try:
        _g, _ng, _vf = ac_reproj_dual(pred_cam, gt_cam)
    except Exception:
        _g = _ng = _vf = float("nan")
    seq_metrics["ac_reproj"].append(_g)
    seq_metrics["ac_reproj_ng"].append(_ng)
    seq_metrics["ac_reproj_vf"].append(_vf)


def _annulus_init(lat_field, valid, cx, cy):
    """Closed-form EUCM init (fx, fy, alpha, beta, roll, pitch) from the lat
    field via annulus sinusoid demodulation. Returns an init dict for
    solve_eucm_lm{,_shared}, or None on failure (solver falls back to default
    alpha=0.5/beta=1). Two-stage discipline: this seeds the LM refine and is
    what prevents the wide-FoV (>120 deg) local-min trap.

    lat_field: (1, H, W) latitude; valid: (H, W) bool mask; cx, cy: floats.
    """
    try:
        ann = annulus_init_from_lat(lat_field[0].double(), valid, cx, cy)
    except Exception:
        return None
    if ann is None:
        return None
    a = min(max(float(ann["alpha"]), 1e-3), 1.0 - 1e-3)
    b = min(max(float(ann["beta"]), 1e-3), 99.0)
    return {"fx": float(ann["fx"]), "fy": float(ann["fx"]),
            "alpha": a, "beta": b,
            "roll": float(ann["roll"]), "pitch": float(ann["pitch"])}


def eucm_vfov_from_params(params, H, W):
    """Return vertical FoV in radians from the angle between rays through the image's top and bottom edges."""
    cx = float(params[2])
    pts = torch.tensor([[cx, 0.0], [cx, float(H)]],
                       device=params.device, dtype=params.dtype)
    b, _ = EUCM.unproject(params, pts)
    cosang = (b[0] * b[1]).sum().clamp(-1 + 1e-8, 1 - 1e-8)
    return float(torch.acos(cosang))


def compute_recall(errors):
    n = len(errors)
    sort_idx = np.argsort(errors)
    errors_sorted = np.array(errors).copy()[sort_idx]
    recall = (np.arange(n) + 1) / n
    return errors_sorted, recall


def auc_metric(errors, thresholds, min_error=1.0):
    """AUC under CDF curve, GeoCalib-style (min_error=1°)."""
    errors = np.asarray(errors, dtype=float)
    errors = errors[~np.isnan(errors)]
    if len(errors) == 0:
        return [0.0 for _ in thresholds]
    errors, recall = compute_recall(errors)
    if min_error is not None:
        min_index = np.searchsorted(errors, min_error, side="right")
        min_score = min_index / len(errors)
        recall = np.r_[min_score, min_score, recall[min_index:]]
        errors = np.r_[0, min_error, errors[min_index:]]
    else:
        recall = np.r_[0, recall]
        errors = np.r_[0, errors]
    aucs = []
    for t in thresholds:
        last = np.searchsorted(errors, t, side="right")
        r = np.r_[recall[:last], recall[last - 1]]
        e = np.r_[errors[:last], t]
        aucs.append(round(float(np.trapz(r, x=e) / t) * 100, 2))
    return aucs


def angle_diff(p, g):
    e = abs(p - g)
    if e > math.pi:
        e = 2 * math.pi - e
    return e


def _px_grid(H, W, n, device, dtype):
    ys = torch.linspace(0.05 * H, 0.95 * H, n, device=device, dtype=dtype)
    xs = torch.linspace(0.05 * W, 0.95 * W, n, device=device, dtype=dtype)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)


def reproj_px_err_eucm(gt_params, est_params, H, W, orig_h, n=24):
    """Reproject between six-parameter EUCM cameras and report mean error in original-image pixels."""
    dev = est_params.device
    pts = _px_grid(H, W, n, dev, torch.float32)
    b, v1 = EUCM.unproject(gt_params.to(dev).float(), pts)     # (M,3),(M,)
    p_hat, v2 = EUCM.project(est_params.float(), b)             # (M,2),(M,)
    valid = v1 & v2
    if not bool(valid.any()):
        return float("nan")
    d = (p_hat - pts).norm(dim=-1)[valid].mean()
    return float(d) * (orig_h / H)


def reproj_px_err_gc(gt_cam, est_cam, H, W, orig_h, n=24):
    """Reproject between GeoCalib cameras in original-image pixels without image-bound gating."""
    est_cam = est_cam.float()
    gt_cam = gt_cam.float()
    dev = est_cam.f.device
    pts = _px_grid(H, W, n, dev, torch.float32).unsqueeze(0)    # (1,M,2)
    b, v1 = gt_cam.image2world(pts)                            # (1,M,3),(1,M)
    p2d, visible = est_cam.project(b)
    p2d, _ = est_cam.distort(p2d)
    p2d = est_cam.denormalize(p2d)
    valid = (v1 & visible).squeeze(0)
    if not bool(valid.any()):
        return float("nan")
    d = (p2d.squeeze(0) - pts.squeeze(0)).norm(dim=-1)[valid].mean()
    return float(d) * (orig_h / H)


def aggregate_entries(entries, metric_keys, auc_keys, auc_thresholds):
    """Aggregate per-sequence errors and per-frame AUC for a group."""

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
    for _okf, _stf in (("colmap_ok", "colmap_status"), ("dc_ok", "dc_status")):
        if not any(_okf in e for e in entries):
            continue
        _st = Counter(str(e.get(_stf, "?")).split(":")[0] for e in entries)
        _nok = sum(1 for e in entries if e.get(_okf))
        out["succ"] = {
            "n_seq": len(entries),
            "n_ok": _nok,
            "rate": (_nok / len(entries)) if entries else float("nan"),
            "n_na": int(_st.get("skip_lt_warmup", 0)) + int(_st.get("skip", 0)),
            "by_status": dict(_st),
        }
        if any("dc_initialized" in e for e in entries):
            _kf = [e["dc_n_keyframes"] for e in entries
                   if e.get("dc_n_keyframes") is not None]
            out["succ"]["n_initialized"] = sum(1 for e in entries
                                               if e.get("dc_initialized"))
            out["succ"]["keyframes_median"] = (float(np.median(_kf)) if _kf
                                               else float("nan"))
    return out
