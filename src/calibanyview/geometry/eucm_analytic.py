"""Analytic derivatives for EUCM perspective-field residuals."""
from __future__ import annotations

import torch
import torch.nn.functional as F

EPS = 1e-8


def _unproject_with_jac(fx, fy, cx, cy, alpha, beta, u, v):
    """Return EUCM pixel bearings and their derivatives with respect to fx, fy, alpha and beta."""
    mx = (u - cx) / fx
    my = (v - cy) / fy
    r2 = mx * mx + my * my
    delta = 1 - (2 * alpha - 1) * beta * r2
    s = torch.sqrt(delta.clamp(0))
    num = 1 - beta * alpha * alpha * r2
    den = alpha * s + (1 - alpha) + EPS
    mz = num / den
    m = torch.stack([mx, my, mz], dim=-1)
    b = F.normalize(m, dim=-1, eps=EPS)

    z = torch.zeros_like(mx)
    dmx = torch.stack([-mx / fx, z, z, z], dim=-1)
    dmy = torch.stack([z, -my / fy, z, z], dim=-1)
    dr2 = 2 * mx[:, None] * dmx + 2 * my[:, None] * dmy
    ddelta = (-(2 * alpha - 1) * beta)[..., None] * dr2 + torch.stack(
        [z, z, -2 * beta * r2, -(2 * alpha - 1) * r2], dim=-1)
    pos = (delta > 0)[:, None]
    ds = torch.where(pos, ddelta / (2 * s.clamp(min=EPS))[:, None], torch.zeros_like(ddelta))
    dnum = (-beta * alpha * alpha)[..., None] * dr2 + torch.stack(
        [z, z, -2 * beta * alpha * r2, -alpha * alpha * r2], dim=-1)
    dden = alpha[..., None] * ds + torch.stack([z, z, s - 1, z], dim=-1)
    dmz = (dnum * den[:, None] - num[:, None] * dden) / (den * den)[:, None]
    dm = torch.stack([dmx, dmy, dmz], dim=-2)                       # (M,3,4)
    n = m.norm(dim=-1).clamp(min=EPS)
    db = (dm - b[:, :, None] * (b[:, :, None] * dm).sum(-2, keepdim=True)) / n[:, None, None]
    return b, db, delta


def _up_from_rp(roll, pitch):
    """Return camera up and its Jacobian with respect to roll and pitch."""
    cr, sr = torch.cos(roll), torch.sin(roll)
    cp, sp = torch.cos(pitch), torch.sin(pitch)
    raw = torch.stack([-cp * sr, -cp * cr, sp])
    g = F.normalize(F.normalize(raw, dim=-1, eps=EPS), dim=-1, eps=EPS)
    zero = torch.zeros_like(cr)
    draw = torch.stack([torch.stack([-cp * cr, sp * sr]),
                        torch.stack([cp * sr, sp * cr]),
                        torch.stack([zero, cp])])                   # (3,2)
    dg = draw - g[:, None] * (g[:, None] * draw).sum(0, keepdim=True)
    return g, dg


def _pf_core(theta4, g, dg_rp, pix, gt_up_s, sin_lat_s, cx, cy, beta_min, beta_max,
             lam_lat, sqrt_w, eps_px, need_jac, nan_compat):
    """Compute perspective fields and derivatives with shared (4,) or per-pixel (M, 4) intrinsics."""
    dt_ = theta4.dtype
    dev = theta4.device
    fx, fy = torch.exp(theta4[..., 0]), torch.exp(theta4[..., 1])
    alpha = torch.sigmoid(theta4[..., 2])
    sb = torch.sigmoid(theta4[..., 3])
    beta = sb * (beta_max - beta_min) + beta_min
    cx = torch.as_tensor(cx, dtype=dt_, device=dev)
    cy = torch.as_tensor(cy, dtype=dt_, device=dev)
    D = 4 if dg_rp is None else 6

    u, v = pix[:, 0], pix[:, 1]
    b, db, d0 = _unproject_with_jac(fx, fy, cx, cy, alpha, beta, u, v)
    bu, dbu, d1 = _unproject_with_jac(fx, fy, cx, cy, alpha, beta, u + eps_px, v)
    bv, dbv, d2 = _unproject_with_jac(fx, fy, cx, cy, alpha, beta, u, v + eps_px)

    c_raw = (b * g).sum(-1)
    c = c_raw.clamp(-1 + EPS, 1 - EPS)
    lat = torch.asin(c)
    t = g - c_raw[:, None] * b
    tn = F.normalize(t, dim=-1, eps=EPS)
    Jb = torch.stack([(bu - b) / eps_px, (bv - b) / eps_px], dim=-1)          # (M,3,2)
    Jt = Jb.transpose(-1, -2)
    A = Jt @ Jb + 1e-6 * torch.eye(2, device=dev, dtype=dt_)
    y = (Jt @ tn.unsqueeze(-1)).squeeze(-1)
    x = torch.linalg.solve(A, y.unsqueeze(-1)).squeeze(-1)                     # (M,2)
    up = F.normalize(x, dim=-1, eps=EPS)

    r_up = (up.T - gt_up_s)                                                    # (2,M)
    r_lat = torch.sin(lat) - sin_lat_s
    if sqrt_w is not None:
        r_up = r_up * sqrt_w[None]
        r_lat = r_lat * sqrt_w
    sl = lam_lat ** 0.5
    if not need_jac:
        return r_up, sl * r_lat, None, None

    dp = torch.stack([fx, fy, alpha * (1 - alpha), sb * (1 - sb) * (beta_max - beta_min)], dim=-1)
    dp = dp[..., None, :]
    M = b.shape[0]
    pad = torch.zeros((M, 3, D - 4), dtype=dt_, device=dev)
    db6 = torch.cat([db * dp, pad], dim=-1)
    dbu6 = torch.cat([dbu * dp, pad], dim=-1)
    dbv6 = torch.cat([dbv * dp, pad], dim=-1)
    if dg_rp is None:
        dg6 = torch.zeros((M, 3, D), dtype=dt_, device=dev)
    else:
        dg6 = torch.cat([torch.zeros((M, 3, 4), dtype=dt_, device=dev), dg_rp], dim=-1)

    dc_raw = (db6 * g[:, :, None]).sum(1) + (b[:, :, None] * dg6).sum(1)     # (M,D)
    inside = ((c_raw > -1 + EPS) & (c_raw < 1 - EPS)).to(dt_)
    dlat_s = dc_raw * inside[:, None]

    dt = dg6 - dc_raw[:, None, :] * b[:, :, None] - c_raw[:, None, None] * db6        # (M,3,D)
    tnorm = t.norm(dim=-1).clamp(min=EPS)
    dtn = (dt - tn[:, :, None] * (tn[:, :, None] * dt).sum(1, keepdim=True)) / tnorm[:, None, None]
    dJ = torch.stack([(dbu6 - db6) / eps_px, (dbv6 - db6) / eps_px], dim=2)            # (M,3,2,D)
    dA = torch.einsum("mkid,mkj->mijd", dJ, Jb) + torch.einsum("mki,mkjd->mijd", Jb, dJ)
    dy = torch.einsum("mkid,mk->mid", dJ, tn) + torch.einsum("mki,mkd->mid", Jb, dtn)
    rhs = dy - torch.einsum("mijd,mj->mid", dA, x)
    dx = torch.linalg.solve(A, rhs)                                                     # (M,2,D)
    xnorm = x.norm(dim=-1).clamp(min=EPS)
    dup = (dx - up[:, :, None] * (up[:, :, None] * dx).sum(1, keepdim=True)) / xnorm[:, None, None]

    if sqrt_w is not None:
        dup = dup * sqrt_w[:, None, None]
        dlat_s = dlat_s * sqrt_w[:, None]
    if nan_compat:
        nan = torch.tensor(float("nan"), dtype=dt_, device=dev)
        bad_b = (d0 <= 0)[:, None]
        bad_up = bad_b | (d1 <= 0)[:, None] | (d2 <= 0)[:, None]
        dup = torch.where(bad_up[:, :, None], nan, dup)
        dlat_s = torch.where(bad_b, nan, dlat_s)
    return r_up, sl * r_lat, dup, sl * dlat_s


def pf_residual(theta, pix, gt_up_s, sin_lat_s, cx, cy, beta_min, beta_max,
                lam_lat=1.0, sqrt_w=None, up_fixed=None, eps_px=0.5, need_jac=True,
                nan_compat=True):
    """Compute sampled single-view field residuals and their analytic Jacobian."""
    M = pix.shape[0]
    if up_fixed is None:
        g, dg2 = _up_from_rp(theta[4], theta[5])
        g, dg2 = g.expand(M, 3), dg2.expand(M, 3, 2)
    else:
        g = F.normalize(up_fixed.to(theta.dtype).view(3), dim=-1, eps=EPS).expand(M, 3)
        dg2 = None
    r_up, r_lat, dup, dlat = _pf_core(theta[:4], g, dg2, pix, gt_up_s, sin_lat_s, cx, cy,
                                      beta_min, beta_max, lam_lat, sqrt_w, eps_px, need_jac, nan_compat)
    r = torch.cat([r_up.reshape(-1), r_lat])
    if not need_jac:
        return r, None
    return r, torch.cat([dup[:, 0], dup[:, 1], dlat], dim=0)                            # (3M,D)


def pf_residual_batched(theta4, rp, pix, gt_up_s, sin_lat_s, cx, cy, beta_min, beta_max,
                        lam_lat=1.0, sqrt_w=None, eps_px=0.5, need_jac=True, nan_compat=True):
    """Compute field residuals for views that share intrinsics and have separate gravity."""
    N, M = pix.shape[:2]
    gs, dgs = zip(*[_up_from_rp(rp[i, 0], rp[i, 1]) for i in range(N)])
    g = torch.stack(gs)[:, None].expand(N, M, 3).reshape(N * M, 3)
    dg2 = torch.stack(dgs)[:, None].expand(N, M, 3, 2).reshape(N * M, 3, 2)
    r_up, r_lat, dup, dlat = _pf_core(
        theta4, g, dg2, pix.reshape(N * M, 2), gt_up_s.permute(1, 0, 2).reshape(2, N * M),
        sin_lat_s.reshape(N * M), cx, cy, beta_min, beta_max, lam_lat,
        None if sqrt_w is None else sqrt_w.reshape(N * M), eps_px, need_jac, nan_compat)
    r_up = r_up.reshape(2, N, M)
    r = torch.cat([r_up[0], r_up[1], r_lat.reshape(N, M)], dim=1)
    if not need_jac:
        return r, None
    dup = dup.reshape(N, M, 2, 6)
    return r, torch.cat([dup[:, :, 0], dup[:, :, 1], dlat.reshape(N, M, 6)], dim=1)


def _up_from_rp_batch(roll, pitch):
    """Map roll and pitch (N,) to camera up (N, 3) and derivatives (N, 3, 2)."""
    cr, sr = torch.cos(roll), torch.sin(roll)
    cp, sp = torch.cos(pitch), torch.sin(pitch)
    raw = torch.stack([-cp * sr, -cp * cr, sp], dim=-1)
    g = F.normalize(F.normalize(raw, dim=-1, eps=EPS), dim=-1, eps=EPS)
    zero = torch.zeros_like(cr)
    draw = torch.stack([torch.stack([-cp * cr, sp * sr], dim=-1),
                        torch.stack([cp * sr, sp * cr], dim=-1),
                        torch.stack([zero, cp], dim=-1)], dim=-2)          # (N,3,2)
    dg = draw - g[:, :, None] * (g[:, :, None] * draw).sum(-2, keepdim=True)
    return g, dg


def pf_residual_perframe(theta, pix, gt_up_s, sin_lat_s, cx, cy, beta_min, beta_max,
                         lam_lat=1.0, sqrt_w=None, eps_px=0.5, need_jac=True, nan_compat=True):
    """Compute batched field residuals and Jacobians for independent six-parameter views."""
    N, M = pix.shape[:2]
    g, dg2 = _up_from_rp_batch(theta[:, 4], theta[:, 5])
    th4 = theta[:, None, :4].expand(N, M, 4).reshape(N * M, 4)
    g = g[:, None].expand(N, M, 3).reshape(N * M, 3)
    dg2 = dg2[:, None].expand(N, M, 3, 2).reshape(N * M, 3, 2)
    r_up, r_lat, dup, dlat = _pf_core(
        th4, g, dg2, pix.reshape(N * M, 2), gt_up_s.permute(1, 0, 2).reshape(2, N * M),
        sin_lat_s.reshape(N * M), cx, cy, beta_min, beta_max, lam_lat,
        None if sqrt_w is None else sqrt_w.reshape(N * M), eps_px, need_jac, nan_compat)
    r_up = r_up.reshape(2, N, M)
    r = torch.cat([r_up[0], r_up[1], r_lat.reshape(N, M)], dim=1)
    if not need_jac:
        return r, None
    dup = dup.reshape(N, M, 2, 6)
    return r, torch.cat([dup[:, :, 0], dup[:, :, 1], dlat.reshape(N, M, 6)], dim=1)


def pixel_coords(flat_idx, W, dtype):
    """Map flat indices to (u, v) pixel centers with a half-pixel offset."""
    u = (flat_idx % W).to(dtype) + 0.5
    v = torch.div(flat_idx, W, rounding_mode="floor").to(dtype) + 0.5
    return torch.stack([u, v], dim=-1)
