"""Initialize EUCM intrinsics and gravity from latitude fields over annular regions."""
from __future__ import annotations

import math
import os

import torch

BETA_MIN, BETA_MAX = 1e-4, 100.0
GAMMA_MAX = 100.0
DT = torch.float64


# ---------------------------------------------------------------- S1
def _annulus_fit(lat, valid, cx, cy, K=96, r_min=6.0, min_count=64):
    H, W = lat.shape
    lat = lat.to(DT)
    vv, uu = torch.meshgrid(
        torch.arange(H, dtype=DT) + 0.5, torch.arange(W, dtype=DT) + 0.5, indexing="ij"
    )
    dx = (uu - cx).reshape(-1)
    dy = (vv - cy).reshape(-1)
    r = torch.hypot(dx, dy)
    phi = torch.atan2(dy, dx)
    sl = torch.sin(lat).reshape(-1)
    ok = valid.reshape(-1).cpu() & (r >= r_min)
    r, phi, sl = r[ok], phi[ok], sl[ok]
    edges = torch.linspace(float(r.min()), float(r.max()) + 1e-9, K + 1, dtype=DT)
    idx = (torch.bucketize(r, edges) - 1).clamp_(0, K - 1)
    bins = []
    for i in range(K):
        sel = idx == i
        n = int(sel.sum())
        if n < min_count:
            continue
        c_, s_ = torch.cos(phi[sel]), torch.sin(phi[sel])
        X = torch.stack([c_, s_, torch.ones_like(c_)], dim=-1)
        y = sl[sel]
        sol = torch.linalg.lstsq(X, y.unsqueeze(-1)).solution.squeeze(-1)
        bins.append(dict(
            r=float(r[sel].mean()), n=n,
            A=float(torch.hypot(sol[0], sol[1])), B=float(sol[2]),
            phig=float(torch.atan2(sol[1], sol[0])),
        ))
    return bins


def _annulus_fit_fast(lat, valid, cx, cy, K=96, r_min=6.0, min_count=64):
    """Fit annulus coefficients with batched least squares."""
    H, W = lat.shape
    lat = lat.detach().to("cpu", DT)
    vv, uu = torch.meshgrid(
        torch.arange(H, dtype=DT) + 0.5, torch.arange(W, dtype=DT) + 0.5, indexing="ij"
    )
    dx = (uu - cx).reshape(-1)
    dy = (vv - cy).reshape(-1)
    r = torch.hypot(dx, dy)
    phi = torch.atan2(dy, dx)
    sl = torch.sin(lat).reshape(-1)
    ok = valid.reshape(-1).cpu() & (r >= r_min)
    r, phi, sl = r[ok], phi[ok], sl[ok]
    edges = torch.linspace(float(r.min()), float(r.max()) + 1e-9, K + 1, dtype=DT)
    idx = (torch.bucketize(r, edges) - 1).clamp_(0, K - 1)
    c_, s_ = torch.cos(phi), torch.sin(phi)
    X = torch.stack([c_, s_, torch.ones_like(c_)], dim=-1)                 # (P,3)
    XtX = torch.zeros((K, 3, 3), dtype=DT).index_add_(0, idx, X[:, :, None] * X[:, None, :])
    Xty = torch.zeros((K, 3), dtype=DT).index_add_(0, idx, X * sl[:, None])
    cnt = torch.bincount(idx, minlength=K)
    rsum = torch.zeros(K, dtype=DT).index_add_(0, idx, r)
    keep = cnt >= min_count
    sol = torch.zeros((K, 3), dtype=DT)
    sol[keep] = torch.linalg.solve(XtX[keep], Xty[keep])
    bins = []
    for i in torch.nonzero(keep).flatten().tolist():
        bins.append(dict(
            r=float(rsum[i] / cnt[i]), n=int(cnt[i]),
            A=float(torch.hypot(sol[i, 0], sol[i, 1])), B=float(sol[i, 2]),
            phig=float(torch.atan2(sol[i, 1], sol[i, 0])),
        ))
    return bins


# ---------------------------------------------------------------- S2
def _solve_gravity(bins):
    A = torch.tensor([b["A"] for b in bins], dtype=DT)
    B = torch.tensor([b["B"] for b in bins], dtype=DT)
    w = torch.tensor([b["n"] for b in bins], dtype=DT)
    w = w / w.sum()
    t = torch.linspace(0.0, 1.0 - 1e-9, 20001, dtype=DT)
    G = t[None, :] ** 2 + t[None, :] * (A[:, None] ** 2 - B[:, None] ** 2 - 1.0) + B[:, None] ** 2
    cost = (w[:, None] * G * G).sum(0)
    j = int(cost.argmin())
    tj = float(t[j])
    if 0 < j < len(t) - 1:
        y0, y1, y2 = float(cost[j - 1]), float(cost[j]), float(cost[j + 1])
        den = y0 - 2.0 * y1 + y2
        if den > 0:
            tj += float(t[1] - t[0]) * 0.5 * (y0 - y2) / den
    tj = min(max(tj, 0.0), 1.0 - 1e-12)
    uz = math.sqrt(tj)
    if float((w * B).sum()) < 0:
        uz = -uz
    rho = math.sqrt(max(1.0 - tj, 0.0))
    pg = torch.tensor([b["phig"] for b in bins], dtype=DT)
    ww = w * A
    phig = math.atan2(float((ww * torch.sin(pg)).sum()), float((ww * torch.cos(pg)).sum()))
    roll = math.atan2(-math.cos(phig), -math.sin(phig))
    pitch = math.asin(max(-1.0, min(1.0, uz)))
    return dict(rho=rho, uz=uz, roll=roll, pitch=pitch)


# ---------------------------------------------------------------- S3
def _radial_profile(bins, rho, uz):
    r = torch.tensor([b["r"] for b in bins], dtype=DT)
    A = torch.tensor([b["A"] for b in bins], dtype=DT)
    Bv = torch.tensor([b["B"] for b in bins], dtype=DT)
    w = torch.tensor([b["n"] for b in bins], dtype=DT)
    w = w / w.sum()
    s = (A / max(rho, 1e-9)).clamp(0.0, 1.0)
    if abs(uz) > 0.05:
        c = (Bv / uz).clamp(-1.0, 1.0)
    else:
        c = torch.sqrt((1.0 - s * s).clamp(0.0))
    n = torch.sqrt(s * s + c * c).clamp_min(1e-12)
    return r, s / n, c / n, w


# ---------------------------------------------------------------- S4
def _fit_f_kb(r, R, Z, w):
    theta = torch.atan2(R, Z)
    X = torch.stack([theta, theta**3, theta**5, theta**7], dim=-1)
    sw = w.sqrt().unsqueeze(-1)
    sol = torch.linalg.lstsq(X * sw, (r * w.sqrt()).unsqueeze(-1)).solution.squeeze(-1)
    return float(sol[0])


# ---------------------------------------------------------------- S5
def _fit_dist_from_radii(rs, R, Z, w, gamma_max=GAMMA_MAX):
    Aa = (R * rs) ** 2
    Ab = 2.0 * Z * rs * (Z * rs - R)
    bb = (Z * rs - R) ** 2

    def err(g, a):
        return float((w * (Aa * g + Ab * a - bb) ** 2).sum())

    M11 = float((w * Aa * Aa).sum())
    M12 = float((w * Aa * Ab).sum())
    M22 = float((w * Ab * Ab).sum())
    v1 = float((w * Aa * bb).sum())
    v2 = float((w * Ab * bb).sum())
    det = M11 * M22 - M12 * M12
    if abs(det) > 1e-300:
        gamma = (v1 * M22 - v2 * M12) / det
        alpha = (M11 * v2 - M12 * v1) / det
    else:
        gamma, alpha = 0.25, 0.5

    if not (0.0 <= alpha <= 1.0 and 0.0 <= gamma <= gamma_max):
        cands = []
        g1 = min(max(float((w * Aa * (bb - Ab)).sum()) / max(M11, 1e-300), 0.0), gamma_max)
        cands.append((err(g1, 1.0), g1, 1.0))
        a2 = min(max(float((w * Ab * (bb - Aa * gamma_max)).sum()) / max(M22, 1e-300), 0.0), 1.0)
        cands.append((err(gamma_max, a2), gamma_max, a2))
        cands.append((err(gamma_max, 1.0), gamma_max, 1.0))
        cands.append((err(0.0, 0.0), 0.0, 0.0))
        _, gamma, alpha = min(cands, key=lambda x: x[0])

    beta = 1.0 if alpha < 0.025 else gamma / max(alpha * alpha, 1e-12)
    return alpha, min(max(beta, BETA_MIN), BETA_MAX)


# ---------------------------------------------------------------- S5b
def _alternate_f_ab(r, R, Z, w, f0, rounds=4):
    f = max(f0, 1e-3)
    alpha, beta = 0.5, 1.0
    for _ in range(rounds):
        alpha, beta = _fit_dist_from_radii(r / f, R, Z, w)
        den = (alpha * torch.sqrt(beta * R * R + Z * Z) + (1.0 - alpha) * Z).clamp_min(1e-9)
        q = R / den
        f = float((w * q * r).sum() / (w * q * q).sum().clamp_min(1e-300))
    alpha, beta = _fit_dist_from_radii(r / f, R, Z, w)
    return f, alpha, beta


# ---------------------------------------------------------------- public API
def annulus_init_from_lat(lat_2d, valid, cx, cy, K=96, fast=None):
    """Initialize focal length, alpha, beta and gravity from an (H, W) latitude field in radians."""
    try:
        lat_2d = lat_2d.detach().cpu()
        valid = valid.detach().cpu()
        if fast is None:
            fast = os.environ.get("EUCM_ANNULUS_FAST", "1") == "1"
        bins = (_annulus_fit_fast if fast else _annulus_fit)(lat_2d, valid, cx, cy, K=K)
    except Exception:
        return None
    return _init_from_bins(bins, lat_2d.shape)


def _init_from_bins(bins, hw):
    """Assemble an initialization from fitted annulus statistics for one frame."""
    try:
        if len(bins) < 8:
            return None
        grav = _solve_gravity(bins)
        r, R, Z, w = _radial_profile(bins, grav["rho"], grav["uz"])
        f_kb = _fit_f_kb(r, R, Z, w)
        f, alpha, beta = _alternate_f_ab(r, R, Z, w, f_kb)
        if not (math.isfinite(f) and f > 1.0):
            return None
    except Exception:
        return None

    H, W = hw
    r_im = 0.5 * math.hypot(H, W)
    validity_ok = (alpha <= 0.5) or (f >= r_im * math.sqrt(max(beta, 0.0) * (2 * alpha - 1)) * 0.98)

    cr, sr = math.cos(grav["roll"]), math.sin(grav["roll"])
    cp, sp = math.cos(grav["pitch"]), math.sin(grav["pitch"])
    up_c = torch.tensor([-cp * sr, -cp * cr, sp], dtype=DT)
    return dict(
        fx=f, fy=f, alpha=alpha, beta=beta,
        roll=grav["roll"], pitch=grav["pitch"],
        up_c=up_c, validity_ok=validity_ok,
    )


def annulus_init_batch(lat, valid, cx, cy, K=96, r_min=6.0, min_count=64):
    """Vectorize annulus initialization over frames and report per-frame validity."""
    try:
        lat = lat.detach().to("cpu", DT)
        valid = valid.detach().cpu()
        N, H, W = lat.shape
        vv, uu = torch.meshgrid(torch.arange(H, dtype=DT) + 0.5, torch.arange(W, dtype=DT) + 0.5,
                                indexing="ij")
        r_all = torch.hypot((uu - cx).reshape(-1), (vv - cy).reshape(-1))
        phi_all = torch.atan2((vv - cy).reshape(-1), (uu - cx).reshape(-1))
        sl_all = torch.sin(lat).reshape(N, -1)
        ok = valid.reshape(N, -1) & (r_all >= r_min)[None]
    except Exception:
        return [None] * lat.shape[0]
    rows, ks, xs_, ys_, rs_, frames = [], [], [], [], [], []
    edges_ok = []
    for i in range(N):
        sel = ok[i]
        if not bool(sel.any()):
            edges_ok.append(False); continue
        r, phi, sl = r_all[sel], phi_all[sel], sl_all[i][sel]
        edges = torch.linspace(float(r.min()), float(r.max()) + 1e-9, K + 1, dtype=DT)
        idx = (torch.bucketize(r, edges) - 1).clamp_(0, K - 1)
        rows.append(idx + i * K); rs_.append(r)
        xs_.append(torch.stack([torch.cos(phi), torch.sin(phi), torch.ones_like(phi)], dim=-1))
        ys_.append(sl); edges_ok.append(True)
    out = [None] * N
    if not rows:
        return out
    idx = torch.cat(rows); X = torch.cat(xs_); y = torch.cat(ys_); r = torch.cat(rs_)
    XtX = torch.zeros((N * K, 3, 3), dtype=DT).index_add_(0, idx, X[:, :, None] * X[:, None, :])
    Xty = torch.zeros((N * K, 3), dtype=DT).index_add_(0, idx, X * y[:, None])
    cnt = torch.bincount(idx, minlength=N * K)
    rsum = torch.zeros(N * K, dtype=DT).index_add_(0, idx, r)
    keep = cnt >= min_count
    sol = torch.zeros((N * K, 3), dtype=DT)
    if bool(keep.any()):
        sol[keep] = torch.linalg.solve(XtX[keep], Xty[keep])
    kl = keep.tolist(); cl = cnt.tolist(); rl = rsum.tolist()
    A = torch.hypot(sol[:, 0], sol[:, 1]).tolist(); Bv = sol[:, 2].tolist()
    PG = torch.atan2(sol[:, 1], sol[:, 0]).tolist()
    for i in range(N):
        if not edges_ok[i]:
            continue
        bins = [dict(r=rl[j] / cl[j], n=cl[j], A=A[j], B=Bv[j], phig=PG[j])
                for j in range(i * K, (i + 1) * K) if kl[j]]
        out[i] = _init_from_bins(bins, (H, W))
    return out
