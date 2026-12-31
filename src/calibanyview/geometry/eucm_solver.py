"""Fit EUCM intrinsics and camera gravity to perspective fields."""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F

EPS = 1e-8


class EUCM:
    """Enhanced Unified Camera Model (Khomutenko et al., RA-L 2015).

    """

    # ---------- forward geometry (unchanged from original) ----------
    @staticmethod
    def project(params, pts3d):
        """(..., 6), (..., N, 3) -> (..., N, 2), (..., N) bool."""
        # NB: use unbind(-1) rather than params[..., None, k]. The latter (a
        # None-insert + scalar-index) trips a torch.func.jacfwd bug that
        # silently promotes the forward-mode tangent to float64, which then
        # collides with the float32 primal in downstream matmuls
        # (solve_eucm_lm). unbind keeps the dtype and is numerically identical
        # (verified diff=0 for scalar and batched params). See _debug_lm_dtype.
        fx, fy, cx, cy, alpha, beta = torch.unbind(params, dim=-1)
        x, y, z = pts3d[..., 0], pts3d[..., 1], pts3d[..., 2]
        if fx.ndim >= 1 and x.ndim > fx.ndim:  # broadcast params over the N axis
            fx, fy = fx[..., None], fy[..., None]
            cx, cy = cx[..., None], cy[..., None]
            alpha, beta = alpha[..., None], beta[..., None]
        d = torch.sqrt((beta * (x*x + y*y) + z*z).clamp(EPS))
        den = alpha * d + (1 - alpha) * z
        u = fx * x / den + cx
        v = fy * y / den + cy
        alpha_c = alpha.clamp(EPS, 1 - EPS)
        xi = alpha_c / (1 - alpha_c)
        valid = z > -torch.minimum(xi, 1.0 / xi) * d
        return torch.stack([u, v], dim=-1), valid

    @staticmethod
    def unproject(params, pts2d):
        """(6,) or (..., 6), (..., N, 2) -> (..., N, 3) unit bearing, (..., N) valid."""
        # See project() for why unbind(-1) instead of params[..., None, k]:
        # avoids a jacfwd float64-tangent promotion bug; numerically identical.
        fx, fy, cx, cy, alpha, beta = torch.unbind(params, dim=-1)
        if fx.ndim >= 1 and pts2d.ndim - 1 > fx.ndim:  # broadcast over the N axis
            fx, fy = fx[..., None], fy[..., None]
            cx, cy = cx[..., None], cy[..., None]
            alpha, beta = alpha[..., None], beta[..., None]
        mx = (pts2d[..., 0] - cx) / fx
        my = (pts2d[..., 1] - cy) / fy
        r2 = mx * mx + my * my
        delta = 1 - (2 * alpha - 1) * beta * r2
        valid = delta >= 0
        sqrt_delta = torch.sqrt(delta.clamp(0))
        mz = (1 - beta * alpha * alpha * r2) / (alpha * sqrt_delta + (1 - alpha) + EPS)
        m = torch.stack([mx, my, mz], dim=-1)
        b = F.normalize(m, dim=-1, eps=EPS)
        return b, valid

    # ---------- perspective fields ----------
    @staticmethod
    def compute_up_lat_field(params, H, W, up_c, device=None, eps_px=0.5):
        """Compute Perspective Fields at (H, W) using EUCM.

        Args:
            params: (6,) tensor [fx, fy, cx, cy, α, β] (in pixel plane HxW)
            H, W:   int
            up_c:   (3,) tensor — world 'up' expressed in camera frame (need not be unit)
            eps_px: finite-difference step for ∂b/∂(u,v) (pixels)
        Returns:
            up_field:  (2, H, W)   image-plane unit direction (du, dv)
            lat_field: (1, H, W)   latitude (rad)
            valid:     (H, W)      bool  (unproject Δ ≥ 0)
        """
        if device is None:
            device = params.device
        dtype = params.dtype

        vv, uu = torch.meshgrid(
            torch.arange(H, device=device, dtype=dtype) + 0.5,
            torch.arange(W, device=device, dtype=dtype) + 0.5,
            indexing='ij',
        )
        pts2d = torch.stack([uu, vv], dim=-1).reshape(-1, 2)  # (N, 2)

        b, valid = EUCM.unproject(params, pts2d)  # (N, 3), (N,)

        up_c_n = F.normalize(up_c.to(device).to(dtype).view(3), dim=-1)

        cos_ang = (b * up_c_n).sum(-1).clamp(-1 + EPS, 1 - EPS)
        lat = torch.asin(cos_ang)  # (N,)

        # Up direction in image via least-squares mapping of tangential 'up' to (du, dv)
        # 1) project up into the tangent plane of b
        dot = (b * up_c_n).sum(-1, keepdim=True)  # (N, 1)
        up_tan = up_c_n[None] - dot * b            # (N, 3)
        up_tan_n = F.normalize(up_tan, dim=-1, eps=EPS)

        # 2) finite-diff Jacobian ∂b/∂(u, v)
        dx = torch.tensor([eps_px, 0.0], device=device, dtype=dtype)
        dy = torch.tensor([0.0, eps_px], device=device, dtype=dtype)
        b_up, _ = EUCM.unproject(params, pts2d + dx)
        b_vp, _ = EUCM.unproject(params, pts2d + dy)
        db_du = (b_up - b) / eps_px  # (N, 3)
        db_dv = (b_vp - b) / eps_px  # (N, 3)
        J = torch.stack([db_du, db_dv], dim=-1)  # (N, 3, 2)

        # 3) least-squares solve (JᵀJ) x = Jᵀ up_tan
        Jt = J.transpose(-1, -2)                                  # (N, 2, 3)
        JtJ = Jt @ J                                              # (N, 2, 2)
        reg = 1e-6 * torch.eye(2, device=device, dtype=dtype)
        Jt_ut = (Jt @ up_tan_n.unsqueeze(-1)).squeeze(-1)         # (N, 2)
        du_dv = torch.linalg.solve(JtJ + reg, Jt_ut.unsqueeze(-1)).squeeze(-1)  # (N, 2)
        up_uv = F.normalize(du_dv, dim=-1, eps=EPS)               # (N, 2)

        up_field = up_uv.reshape(H, W, 2).permute(2, 0, 1)  # (2, H, W)
        lat_field = lat.reshape(H, W).unsqueeze(0)          # (1, H, W)
        valid = valid.reshape(H, W)
        return up_field, lat_field, valid


# ==========================================================================
#          Reparameterization utilities (unchanged from original)
# ==========================================================================

def _pack_params(log_fx, log_fy, alpha_hat, beta_hat, cx_t, cy_t,
                 beta_min=1e-4, beta_max=100.0):
    fx = torch.exp(log_fx)
    fy = torch.exp(log_fy)
    alpha = torch.sigmoid(alpha_hat)
    beta = torch.sigmoid(beta_hat) * (beta_max - beta_min) + beta_min
    return torch.stack([fx, fy, cx_t, cy_t, alpha, beta])


def _rp_to_up(roll, pitch):
    """(roll, pitch) -> world-up in cam frame. Matches panshot_v2 convention."""
    cr, sr = torch.cos(roll), torch.sin(roll)
    cp, sp = torch.cos(pitch), torch.sin(pitch)
    up_c = torch.stack([-cp * sr, -cp * cr, sp])
    return F.normalize(up_c, dim=-1, eps=EPS)


# ==========================================================================
#           Solver (unchanged from original — inherits precision fix)
# ==========================================================================

def solve_eucm(gt_up, gt_lat, valid_gt, up_c, H, W, cx, cy,
               init=None,
               estimate_gravity=False,
               max_iter=100,
               lr=0.3,
               lam_lat=1.0,
               beta_min=1e-4, beta_max=100.0,
               verbose=False):
    """LBFGS solver for EUCM intrinsics (and optionally gravity roll/pitch).

    cx/cy fixed (not optimized). Forward compute_up_lat_field uses FD Jacobian.

    """
    device = gt_up.device
    dtype = gt_up.dtype

    init = init or {}
    fx0 = float(init.get('fx', H))
    fy0 = float(init.get('fy', H))
    a0 = float(init.get('alpha', 0.5))
    b0 = float(init.get('beta', 1.0))

    log_fx = torch.tensor(math.log(fx0), device=device, dtype=dtype, requires_grad=True)
    log_fy = torch.tensor(math.log(fy0), device=device, dtype=dtype, requires_grad=True)
    alpha_hat = torch.tensor(math.log(a0 / (1 - a0)), device=device, dtype=dtype, requires_grad=True)
    b_norm = (b0 - beta_min) / (beta_max - beta_min)
    b_norm = min(max(b_norm, 1e-6), 1 - 1e-6)
    beta_hat = torch.tensor(math.log(b_norm / (1 - b_norm)), device=device, dtype=dtype, requires_grad=True)

    cx_t = torch.tensor(float(cx), device=device, dtype=dtype)
    cy_t = torch.tensor(float(cy), device=device, dtype=dtype)

    params_list = [log_fx, log_fy, alpha_hat, beta_hat]

    if estimate_gravity:
        roll = torch.tensor(float(init.get('roll', 0.0)), device=device, dtype=dtype, requires_grad=True)
        pitch = torch.tensor(float(init.get('pitch', 0.0)), device=device, dtype=dtype, requires_grad=True)
        params_list += [roll, pitch]
    else:
        up_c_fix = F.normalize(up_c.to(device).to(dtype).view(3), dim=-1)

    sin_lat_gt = torch.sin(gt_lat.squeeze(0))
    history = {'cost': [], 'iters': 0}

    optimizer = torch.optim.LBFGS(
        params_list, lr=lr, max_iter=max_iter,
        tolerance_grad=1e-8, tolerance_change=1e-12,
        line_search_fn='strong_wolfe',
    )

    def closure():
        optimizer.zero_grad()
        params = _pack_params(log_fx, log_fy, alpha_hat, beta_hat, cx_t, cy_t,
                              beta_min, beta_max)
        if estimate_gravity:
            up_c_now = _rp_to_up(roll, pitch)
        else:
            up_c_now = up_c_fix

        up_est, lat_est, valid_est = EUCM.compute_up_lat_field(
            params, H, W, up_c_now, device=device)
        valid = valid_gt & valid_est
        n = valid.float().sum().clamp(1)
        m = valid.float()

        r_up = (up_est - gt_up) * m[None]
        r_lat = (torch.sin(lat_est.squeeze(0)) - sin_lat_gt) * m
        cost_up = (r_up ** 2).sum() / (2 * n)
        cost_lat = (r_lat ** 2).sum() / n
        cost = cost_up + lam_lat * cost_lat
        cost.backward()
        history['cost'].append(float(cost.detach()))
        if verbose:
            print(f"  step iter {len(history['cost']):3d}  cost={cost.item():.6e}  "
                  f"fx={math.exp(float(log_fx)):.2f}  α={torch.sigmoid(alpha_hat).item():.3f}  "
                  f"β={(torch.sigmoid(beta_hat)*(beta_max-beta_min)+beta_min).item():.3f}")
        return cost

    optimizer.step(closure)
    history['iters'] = len(history['cost'])

    with torch.no_grad():
        params_est = _pack_params(log_fx, log_fy, alpha_hat, beta_hat, cx_t, cy_t,
                                  beta_min, beta_max)
        if estimate_gravity:
            up_c_est = _rp_to_up(roll, pitch)
        else:
            up_c_est = up_c_fix.clone()

    return params_est.detach(), up_c_est.detach(), history


# ==========================================================================
#     Pixel-level evaluation (unchanged from original)
# ==========================================================================

# ==========================================================================
# ==========================================================================
#
#   LBFGS is a first-order method that struggles with the ill-conditioned
#   (fx, β) subspace in wide EUCM (α > 0.6). Levenberg-Marquardt has adaptive
#   damping that adjusts step size based on cost improvement — much more
#   robust for ill-conditioned residual surfaces.
#
# This LM variant:
#   * Same signature as solve_eucm (drop-in replacement)
#   * Same residual: (up_est - up_gt) + λ·(sin(lat_est) - sin(lat_gt))
#   * Uses `torch.func` autograd Jacobian over compute_up_lat_field (FD forward)
#   * Optional pixel subsampling for speed (default 4096 random pixels)
#   * Same reparameterization (log_fx, log_fy, alpha_hat, beta_hat, roll, pitch)
#
# Complexity per iter:
#   * jacrev on 6-dim input, ~M-dim output = M forward passes worth of work
#   * With sampling to M ~ 4k: ~ few 100 ms per iter on 518×518 EUCM
#   * LM update: 6×6 solve = negligible
#
def solve_eucm_lm(gt_up, gt_lat, valid_gt, up_c, H, W, cx, cy,
                  init=None,
                  estimate_gravity=False,
                  max_iter=100,
                  lam_lat=1.0,
                  beta_min=1e-4, beta_max=100.0,
                  damping_init=1e-3,
                  damping_shrink=0.5,
                  damping_grow=5.0,
                  sample_pixels=4096,
                  weights=None,
                  use_geom_valid=False,
                  damping_mode="identity",
                  jac_mode="analytic",
                  verbose=False):
    """Fit EUCM intrinsics and gravity to perspective fields with Levenberg–Marquardt."""
    # Forward-mode AD: params_free is small (4-6 dims), residual is huge (2*H*W).
    from torch.func import jacfwd

    device = gt_up.device
    dtype = gt_up.dtype

    init = init or {}
    fx0 = float(init.get('fx', H))
    fy0 = float(init.get('fy', H))
    a0 = float(init.get('alpha', 0.5))
    b0 = float(init.get('beta', 1.0))
    r0 = float(init.get('roll', 0.0))
    p0 = float(init.get('pitch', 0.0))

    # Reparameterize into unconstrained free params
    b_norm0 = (b0 - beta_min) / (beta_max - beta_min)
    b_norm0 = min(max(b_norm0, 1e-6), 1 - 1e-6)
    a_hat0 = math.log(a0 / (1 - a0))
    b_hat0 = math.log(b_norm0 / (1 - b_norm0))

    if estimate_gravity:
        params_free = torch.tensor([
            math.log(fx0), math.log(fy0), a_hat0, b_hat0, r0, p0,
        ], dtype=dtype, device=device)
    else:
        params_free = torch.tensor([
            math.log(fx0), math.log(fy0), a_hat0, b_hat0,
        ], dtype=dtype, device=device)

    cx_t = torch.tensor(float(cx), dtype=dtype, device=device)
    cy_t = torch.tensor(float(cy), dtype=dtype, device=device)
    sin_lat_gt = torch.sin(gt_lat.squeeze(0))                # (H, W)

    # Per-pixel soft weights → √w, flattened to (H*W,). None ⇒ all ones.
    sqrt_w_flat = None
    if weights is not None:
        w = weights.to(device=device, dtype=dtype).reshape(-1).clamp(min=0)  # (H*W,)
        sqrt_w_flat = torch.sqrt(w)

    # Optional pixel subsampling — same random subset used every iter
    if sample_pixels > 0 and sample_pixels < H * W:
        g = torch.Generator(device="cpu").manual_seed(42)
        flat_idx = torch.randperm(H * W, generator=g, device="cpu")[:sample_pixels].to(device)
        # Also require valid_gt at those positions
        valid_flat = valid_gt.flatten()
        flat_idx = flat_idx[valid_flat[flat_idx]]
    else:
        flat_idx = None

    up_c_fix = None
    if not estimate_gravity:
        up_c_fix = F.normalize(up_c.to(device).to(dtype).view(3), dim=-1)

    def _forward_pf(pf):
        """Given free params, compute (up_est, lat_est, up_c_now)."""
        log_fx = pf[0]; log_fy = pf[1]; a_hat = pf[2]; b_hat = pf[3]
        fx = torch.exp(log_fx); fy = torch.exp(log_fy)
        alpha = torch.sigmoid(a_hat)
        beta = torch.sigmoid(b_hat) * (beta_max - beta_min) + beta_min
        params = torch.stack([fx, fy, cx_t, cy_t, alpha, beta])
        if estimate_gravity:
            up_c_now = _rp_to_up(pf[4], pf[5])
        else:
            up_c_now = up_c_fix
        up_est, lat_est, valid_est = EUCM.compute_up_lat_field(params, H, W, up_c_now,
                                                        device=device)
        return up_est, lat_est, up_c_now, params, valid_est

    def residual_fn(pf):
        up_est, lat_est, _, _, valid_est = _forward_pf(pf)
        r_up = (up_est - gt_up).reshape(2, -1)                # (2, H*W)
        r_lat = (torch.sin(lat_est.squeeze(0)) - sin_lat_gt).flatten()  # (H*W,)

        # Per-pixel weight (√w) combining soft confidence and hard geom-valid.
        # Both up (2-dim) and lat (1-dim) residuals at a pixel share the weight.
        w_up = None   # (H*W,) or None
        if sqrt_w_flat is not None:
            w_up = sqrt_w_flat
        if use_geom_valid:
            gv = valid_est.reshape(-1).to(gt_up.dtype)        # (H*W,) 1.0/0.0
            w_up = gv if w_up is None else (w_up * gv)

        if w_up is not None:
            r_up = r_up * w_up[None, :]                       # broadcast over 2 dims
            r_lat = r_lat * w_up

        if flat_idx is not None:
            r_up = r_up[:, flat_idx]                          # (2, N_sub)
            r_lat = r_lat[flat_idx]                           # (N_sub,)
        r_up = r_up.reshape(-1)                               # (2*N,)
        r_lat_w = (lam_lat ** 0.5) * r_lat
        return torch.cat([r_up, r_lat_w])

    jac_fn = jacfwd(residual_fn)
    if jac_mode == "analytic" and use_geom_valid:
        jac_mode = "autograd"
    if jac_mode == "analytic":
        from .eucm_analytic import pf_residual, pixel_coords
        _fi = flat_idx if flat_idx is not None else torch.arange(H * W, device=device)
        _pix = pixel_coords(_fi, W, dtype)
        _gs = gt_up.reshape(2, -1)[:, _fi]
        _ls = sin_lat_gt.reshape(-1)[_fi]
        _sw = None if sqrt_w_flat is None else sqrt_w_flat[_fi]

        def residual_fn(pf):  # noqa: F811
            return pf_residual(pf, _pix, _gs, _ls, cx_t, cy_t, beta_min, beta_max, lam_lat=lam_lat,
                               sqrt_w=_sw, up_fixed=up_c_fix, need_jac=False)[0]

        def jac_fn(pf):  # noqa: F811
            return pf_residual(pf, _pix, _gs, _ls, cx_t, cy_t, beta_min, beta_max, lam_lat=lam_lat,
                               sqrt_w=_sw, up_fixed=up_c_fix, need_jac=True)[1]
    elif jac_mode != "autograd":
        raise ValueError(f"jac_mode must be 'autograd' or 'analytic', got {jac_mode!r}")

    # Initial evaluation
    r = residual_fn(params_free)
    cost = 0.5 * (r * r).sum().item()
    damping = damping_init
    history = {'cost': [cost], 'iters': 0}

    _ne_cache = None
    for step in range(max_iter):
        if _ne_cache is None:
            J = jac_fn(params_free)                           # (M, D)
            _ne_cache = (J.T @ J, J.T @ r)                    # (D, D), (D,)
        JtJ, Jtr = _ne_cache
        n_p = params_free.shape[0]
        eye_p = torch.eye(n_p, dtype=dtype, device=device)
        if damping_mode == "diag":
            lhs = JtJ + damping * JtJ.diagonal().clamp(min=1e-9).diag_embed()
        else:
            lhs = JtJ + damping * eye_p

        try:
            delta = torch.linalg.solve(lhs, -Jtr)
        except Exception:
            damping *= damping_grow
            if verbose:
                print(f"  LM step {step}: solve failed, damping→{damping:.2e}")
            if damping > 1e10:   # otherwise a persistently singular JᵀJ spins
                break            # here doing nothing until max_iter
            continue

        # Trial step. The forward can be *unevaluable* here (not merely bad):
        # as α→1 with Δ→0 the 2x2 solve inside compute_up_lat_field goes
        # singular and raises. Treat that like an infinitely bad step — reject,
        # damp harder — instead of letting it escape and void the whole solve.
        params_trial = params_free + delta
        try:
            r_trial = residual_fn(params_trial)
        except Exception:
            history['n_unevaluable'] = history.get('n_unevaluable', 0) + 1
            damping *= damping_grow
            if damping > 1e10:
                break
            continue
        cost_trial = 0.5 * (r_trial * r_trial).sum().item()

        # NaN in trial → abort iteration; last good params_free preserved.
        if not (cost_trial == cost_trial):   # NaN check
            if verbose:
                print(f"  LM {step:3d}: cost_trial NaN → break (keep last good "
                      f"params, cost={cost:.4e})")
            break

        if cost_trial < cost:
            params_free = params_trial
            _ne_cache = None
            damping = max(damping * damping_shrink, 1e-10)
            r = r_trial
            cost = cost_trial
            history['cost'].append(cost)
            if verbose:
                fx_v = math.exp(float(params_free[0]))
                a_v = float(torch.sigmoid(params_free[2]))
                b_v = float(torch.sigmoid(params_free[3])) * (beta_max - beta_min) + beta_min
                print(f"  LM {step:3d}: cost={cost:.4e} ↓ damp={damping:.2e} "
                      f"fx={fx_v:.2f} α={a_v:.3f} β={b_v:.3f} |δ|={delta.norm().item():.2e}")
            # Early stopping: converged
            if delta.norm().item() < 1e-8:
                break
            if cost < 1e-4:   # residual essentially zero
                break
        else:
            damping *= damping_grow
            if verbose:
                print(f"  LM {step:3d}: cost={cost_trial:.4e} ↑ reject damp→{damping:.2e}")
            if damping > 1e10:
                break

        history['iters'] = step + 1

    # Extract final params
    with torch.no_grad():
        _, _, up_c_est, params_est, _ = _forward_pf(params_free)

    return params_est.detach(), up_c_est.detach(), history


def _theta_from_init(init, H, beta_min, beta_max):
    """Encode (log fx, log fy, alpha_hat, beta_hat, roll, pitch) from an optional initialization."""
    init = init or {}
    fx0 = float(init.get('fx', H)); fy0 = float(init.get('fy', H))
    a0 = float(init.get('alpha', 0.5)); b0 = float(init.get('beta', 1.0))
    r0 = float(init.get('roll', 0.0)); p0 = float(init.get('pitch', 0.0))
    b_norm0 = (b0 - beta_min) / (beta_max - beta_min)
    b_norm0 = min(max(b_norm0, 1e-6), 1 - 1e-6)
    return [math.log(fx0), math.log(fy0), math.log(a0 / (1 - a0)),
            math.log(b_norm0 / (1 - b_norm0)), r0, p0]


def solve_eucm_lm_single_batch(gt_up, gt_lat, valid_gt, H, W, cx, cy,
                               init=None, max_iter=100, lam_lat=1.0,
                               beta_min=1e-4, beta_max=100.0,
                               damping_init=1e-3, damping_shrink=0.5, damping_grow=5.0,
                               sample_pixels=4096, weights=None, damping_mode="identity",
                               verbose=False):
    """Fit independent EUCM intrinsics for a batch of frames."""
    from .eucm_analytic import pf_residual_perframe, pixel_coords

    N = gt_up.shape[0]
    device, dtype = gt_up.device, gt_up.dtype
    init = list(init) if init is not None else [None] * N
    theta = torch.tensor([_theta_from_init(i0, H, beta_min, beta_max) for i0 in init],
                         dtype=dtype, device=device)                           # (N,6)
    cx_t = torch.tensor(float(cx), dtype=dtype, device=device)
    cy_t = torch.tensor(float(cy), dtype=dtype, device=device)

    if sample_pixels > 0 and sample_pixels < H * W:
        g = torch.Generator(device="cpu").manual_seed(42)
        base = torch.randperm(H * W, generator=g, device="cpu")[:sample_pixels].to(device)
        fis = [base[valid_gt[i].reshape(-1)[base]] for i in range(N)]
    else:
        fis = [torch.arange(H * W, device=device)] * N
    if len({int(f.numel()) for f in fis}) != 1:
        outs = [solve_eucm_lm(gt_up[i], gt_lat[i], valid_gt[i],
                              torch.tensor([0.0, -1.0, 0.0], device=device, dtype=dtype),
                              H, W, cx, cy, init=init[i], estimate_gravity=True, max_iter=max_iter,
                              lam_lat=lam_lat, beta_min=beta_min, beta_max=beta_max,
                              damping_init=damping_init, damping_shrink=damping_shrink,
                              damping_grow=damping_grow, sample_pixels=sample_pixels,
                              weights=None if weights is None else weights[i],
                              damping_mode=damping_mode, jac_mode="analytic", verbose=verbose)
                for i in range(N)]
        return (torch.stack([o[0] for o in outs]), torch.stack([o[1] for o in outs]),
                [o[2] for o in outs])
    fi = torch.stack(fis)                                                       # (N,M)
    pix = pixel_coords(fi, W, dtype)                                            # (N,M,2)
    gs = torch.gather(gt_up.reshape(N, 2, -1), 2, fi[:, None].expand(N, 2, fi.shape[1]))
    ls = torch.gather(torch.sin(gt_lat.reshape(N, -1)), 1, fi)
    sw = None
    if weights is not None:
        w = weights.to(device=device, dtype=dtype).reshape(N, -1).clamp(min=0)
        sw = torch.gather(torch.sqrt(w), 1, fi)

    def _rj(idx, th, need_jac):
        """Evaluate residuals and Jacobians for the selected rows of the (N, 6) parameter tensor."""
        return pf_residual_perframe(th, pix[idx], gs[idx], ls[idx], cx_t, cy_t, beta_min, beta_max,
                                    lam_lat=lam_lat, sqrt_w=None if sw is None else sw[idx],
                                    need_jac=need_jac)

    def _try_r(idx, th):
        """Evaluate trial residuals, retrying independently to isolate singular frames."""
        try:
            r, _ = _rj(idx, th, False)
            return list(r.unbind(0))
        except Exception:
            out = []
            for k in range(idx.numel()):
                try:
                    out.append(_rj(idx[k:k + 1], th[k:k + 1], False)[0][0])
                except Exception:
                    out.append(None)
            return out

    all_idx = torch.arange(N, device=device)
    r = _rj(all_idx, theta, False)[0]                                           # (N,3M)
    cost = [0.5 * float((r[i] * r[i]).sum()) for i in range(N)]
    damping = [damping_init] * N
    history = [{'cost': [cost[i]], 'iters': 0} for i in range(N)]
    alive = [True] * N
    JtJ = torch.zeros((N, 6, 6), dtype=dtype, device=device)
    Jtr = torch.zeros((N, 6), dtype=dtype, device=device)
    fresh = [False] * N
    eye = torch.eye(6, dtype=dtype, device=device)

    for step in range(max_iter):
        act = [i for i in range(N) if alive[i]]
        if not act:
            break
        need = [i for i in act if not fresh[i]]
        if need:
            ni = torch.tensor(need, device=device)
            _, J = _rj(ni, theta[ni], True)                                     # (n,3M,6)
            for k, i in enumerate(need):
                JtJ[i] = J[k].T @ J[k]
                Jtr[i] = J[k].T @ r[i]
                fresh[i] = True
        ai = torch.tensor(act, device=device)
        dmp = torch.tensor([damping[i] for i in act], dtype=dtype, device=device)
        if damping_mode == "diag":
            lhs = JtJ[ai] + dmp[:, None, None] * JtJ[ai].diagonal(dim1=-2, dim2=-1).clamp(min=1e-9).diag_embed()
        else:
            lhs = JtJ[ai] + dmp[:, None, None] * eye
        delta, info = torch.linalg.solve_ex(lhs, -Jtr[ai])
        info = info.tolist()

        trial_ids, trial_pos = [], []
        for k, i in enumerate(act):
            if info[k] != 0:
                damping[i] *= damping_grow
                if damping[i] > 1e10:
                    alive[i] = False
                continue
            trial_ids.append(i); trial_pos.append(k)
        if not trial_ids:
            continue
        ti = torch.tensor(trial_ids, device=device)
        th_trial = theta[ti] + delta[torch.tensor(trial_pos, device=device)]
        r_trials = _try_r(ti, th_trial)
        for k, i in enumerate(trial_ids):
            r_t = r_trials[k]
            if r_t is None:
                history[i]['n_unevaluable'] = history[i].get('n_unevaluable', 0) + 1
                damping[i] *= damping_grow
                if damping[i] > 1e10:
                    alive[i] = False
                continue
            cost_t = 0.5 * float((r_t * r_t).sum())
            if not (cost_t == cost_t):
                alive[i] = False
                continue
            d_i = delta[trial_pos[k]]
            if cost_t < cost[i]:
                theta[i] = th_trial[k]
                fresh[i] = False
                damping[i] = max(damping[i] * damping_shrink, 1e-10)
                r[i] = r_t
                cost[i] = cost_t
                history[i]['cost'].append(cost_t)
                if d_i.norm().item() < 1e-8 or cost_t < 1e-4:
                    alive[i] = False
                    continue
            else:
                damping[i] *= damping_grow
                if damping[i] > 1e10:
                    alive[i] = False
                    continue
            history[i]['iters'] = step + 1

    with torch.no_grad():
        fx = torch.exp(theta[:, 0]); fy = torch.exp(theta[:, 1])
        alpha = torch.sigmoid(theta[:, 2])
        beta = torch.sigmoid(theta[:, 3]) * (beta_max - beta_min) + beta_min
        params = torch.stack([fx, fy, cx_t.expand(N), cy_t.expand(N), alpha, beta], dim=-1)
        up_c = torch.stack([_rp_to_up(theta[i, 4], theta[i, 5]) for i in range(N)])
    return params.detach(), up_c.detach(), history


def solve_eucm_batch(gt_up, gt_lat, valid_gt, H, W, cx, cy, shared_intrinsics,
                     weights=None, max_iter=60, init="annulus", **lm_kwargs):
    """Initialize EUCM from annuli and refine with LM for shared or independent intrinsics."""
    from .pf2eucm_annulus import annulus_init_batch
    N = gt_up.shape[0]
    if isinstance(init, str):
        assert init == "annulus", init
        per = annulus_init_batch(gt_lat[:, 0], valid_gt, cx, cy)
        per = [None if p is None else
               {"fx": float(p["fx"]), "fy": float(p["fx"]),
                "alpha": min(max(float(p["alpha"]), 1e-3), 1.0 - 1e-3),
                "beta": min(max(float(p["beta"]), 1e-3), 99.0),
                "roll": float(p["roll"]), "pitch": float(p["pitch"])} for p in per]
    else:
        per = list(init)
    init_fail = [1.0 if p is None else 0.0 for p in per]

    if shared_intrinsics:
        ok = [p for p in per if p is not None]
        sh_init = None
        if ok:
            import statistics as _st
            sh_init = {k: _st.median([p[k] for p in ok]) for k in ("fx", "fy", "alpha", "beta")}
            sh_init["roll"] = [(per[j] or {}).get("roll", 0.0) for j in range(N)]
            sh_init["pitch"] = [(per[j] or {}).get("pitch", 0.0) for j in range(N)]
        upc0 = torch.tensor([0.0, -1.0, 0.0], device=gt_up.device, dtype=gt_up.dtype).expand(N, 3)
        p_sh, upc, hist = solve_eucm_lm_shared(gt_up, gt_lat, valid_gt, upc0, H, W, cx, cy,
                                               init=sh_init, estimate_gravity=True,
                                               max_iter=max_iter, weights=weights, **lm_kwargs)
        return p_sh[None].expand(N, 6).clone(), upc, {"init_fail": init_fail, "history": hist}

    lm_kwargs = {k: v for k, v in lm_kwargs.items() if k in (
        "lam_lat", "beta_min", "beta_max", "damping_init", "damping_shrink", "damping_grow",
        "sample_pixels", "damping_mode", "verbose")}
    params, upc, hist = solve_eucm_lm_single_batch(gt_up, gt_lat, valid_gt, H, W, cx, cy,
                                                   init=per, max_iter=max_iter, weights=weights,
                                                   **lm_kwargs)
    return params, upc, {"init_fail": init_fail, "history": hist}


def solve_eucm_lm_shared(gt_up, gt_lat, valid_gt, up_c_init, H, W, cx, cy,
                         init=None,
                         estimate_gravity=True,
                         max_iter=100,
                         lam_lat=1.0,
                         beta_min=1e-4, beta_max=100.0,
                         damping_init=1e-3,
                         damping_shrink=0.5,
                         damping_grow=5.0,
                         sample_pixels=4096,
                         weights=None,
                         use_geom_valid=False,
                         jac_mode="analytic_batch",
                         damping_mode="identity",
                         robust="none",
                         robust_scale_up=1e-2,
                         robust_scale_lat=1e-2,
                         verbose=False):
    """Shared-intrinsics EUCM LM solver over N views (joint optimization).

    All N views share intrinsics (fx, fy, α, β); each view keeps its own gravity
    (roll_i, pitch_i). cx/cy fixed at (cx, cy) for every view (not optimized).

    Parameter vector (dim = 4 + 2N):
        θ = [log_fx, log_fy, α̂, β̂,  roll_0, pitch_0, ..., roll_{N-1}, pitch_{N-1}]

    The normal equations have block-arrow structure: view i's residual depends on
    the 4 shared intrinsics and on (roll_i, pitch_i) only, so JᵀJ is

        [ H_ff       H_fg,0  H_fg,1  ...          ]     H_ff = Σ_i J_f,iᵀ J_f,i
        [ H_fg,0ᵀ    H_gg,0                       ]     H_gg,i / H_fg,i per view
        [ H_fg,1ᵀ            H_gg,1               ]     off-diagonal gravity
        [   ...                       ...         ]     blocks are exactly zero.

    Two ways to get there (`jac_mode`), mathematically identical:
      "dense"   — jacfwd over the whole concatenated residual: 4+2N tangent
                  passes, each running all N field renders ⇒ O(N·(4+2N)) work.
                  The zero blocks are computed and thrown away (75% waste at
                  N=10). Original behaviour; keep for A/B or to reproduce
                  historical output.
      "blocked" — jacfwd per view over 6 free params (4 shared + own roll/pitch)
                  ⇒ O(6N) work, then assemble JᵀJ / Jᵀr by hand. Same structure
                  GeoCalib builds explicitly in setup_system_shared_intrinsics
                  (lm_optimizer.py:172). ~(4+2N)/6 = 4x less Jacobian work at
                  N=10; results agree to float32 round-off (summation order
                  differs). Assembly cost is negligible — the (4+2N)² solve is
                  microseconds either way, the field renders are everything.

    Args:
        gt_up:    (N, 2, H, W) predicted up fields
        gt_lat:   (N, 1, H, W) predicted latitude fields
        valid_gt: (N, H, W) bool — external hard mask per view (all-True ⇒ none)
        up_c_init:(N, 3) per-view gravity init (unit vectors). Used to seed each
                  view's (roll_i, pitch_i) via Gravity decomposition if init omits.
        init: optional dict with shared 'fx','fy','alpha','beta' and per-view
              'roll' (N,), 'pitch' (N,) init. Missing keys fall back to defaults.
        weights:  (N, H, W) per-pixel soft weights (confidence) or None.
        use_geom_valid: recompute EUCM Δ≥0 geom-valid each iter (per view).
        jac_mode: "blocked" assembles per-view Jacobians; "dense" differentiates jointly.
            Verified equivalent on 12 real 2d3ds-mv eucm sequences: per-sample
            max |ΔvFoV_err| = 0.035°, while solve time drops 36.4s → 14.3s per
            sequence (2.54x) at N=10.
        damping_mode: how the LM damping enters the normal equations —
            "identity" (default, original): (JᵀJ + μI) δ = -Jᵀr. μ is absolute,
                so it penalises every direction equally even though our free
                params differ in scale by orders of magnitude (log_fx ~ 6,
                α̂/β̂ ~ 1, roll/pitch ~ 0.1) — the low-curvature directions get
                blocked first, which is exactly the ill-conditioned (fx, β)
                subspace.
            "diag" (Marquardt's original): (JᵀJ + μ·diag(JᵀJ)) δ = -Jᵀr. μ is
                dimensionless/relative, scale-invariant. **Both reference
                implementations use this** — GeoCalib optimizer_step
                (lm_optimizer.py:123) and AnyCalib solve_normal_eqs
                (optim/lev_mar.py:168).
        robust: "none" (default — plain L2, original behaviour) | "huber".
            Huber is IRLS, mirroring GeoCalib's calculate_costs
            (lm_optimizer.py:384): per pixel, x = ‖r‖²/a², weight = ρ'(x) =
            1 where x ≤ 1 and 1/√x beyond, so a badly-fitting pixel's pull
            decays as a/‖r‖ instead of growing linearly. The up residual's two
            components share one weight (x uses their squared sum), latitude
            gets its own — same split GeoCalib makes.
            Weights are computed from the *previous accepted* residual and held
            fixed within an iteration, so jacfwd never differentiates through
            them (that would no longer be a Gauss-Newton J) and accept/reject
            compares two costs under the same weighting.
            ⚠️ Unlike use_geom_valid this does not zero anything out — the floor
            is a/‖r‖ > 0, and it keys off residual size rather than off which
            pixels the current params can see. But it is still a "re-weight from
            the current state each step" mechanism, so for wide FoV
            it *could* down-weight exactly the high-residual boundary pixels
            that constrain fx. Off by default; verify per band before adopting.
        robust_scale_up / robust_scale_lat: the `a` above, per channel. Defaults
            match GeoCalib's up_loss_fn_scale / lat_loss_fn_scale (1e-2), which
            are aggressive — with residuals ≫ a virtually every pixel sits in
            the 1/√x arm, making this closer to L1 than to L2.

    Returns:
        params_shared: (6,) [fx, fy, cx, cy, α, β] (shared)
        up_c_est: (N, 3) per-view estimated gravity
        history: dict
    """
    from torch.func import jacfwd

    device = gt_up.device
    dtype = gt_up.dtype
    N = gt_up.shape[0]

    init = init or {}
    fx0 = float(init.get('fx', H))
    fy0 = float(init.get('fy', H))
    a0 = float(init.get('alpha', 0.5))
    b0 = float(init.get('beta', 1.0))

    # Reparameterize shared intrinsics
    b_norm0 = (b0 - beta_min) / (beta_max - beta_min)
    b_norm0 = min(max(b_norm0, 1e-6), 1 - 1e-6)
    a_hat0 = math.log(a0 / (1 - a0))
    b_hat0 = math.log(b_norm0 / (1 - b_norm0))

    # Per-view gravity init → (roll_i, pitch_i)
    if 'roll' in init and 'pitch' in init:
        roll0 = torch.as_tensor(init['roll'], dtype=dtype, device=device).reshape(N)
        pitch0 = torch.as_tensor(init['pitch'], dtype=dtype, device=device).reshape(N)
    else:
        # decompose up_c_init into roll/pitch via GeoCalib Gravity convention.
        # Imported lazily: only this branch needs siclib, and requiring it at
        # function entry made the solver unusable wherever GeoCalib is not on
        # sys.path (e.g. standalone benchmarks) even when init supplies rp.
        from siclib.geometry.gravity import Gravity
        g = Gravity(up_c_init.to(dtype).view(N, 3))
        roll0 = g.roll.reshape(N).to(dtype)
        pitch0 = g.pitch.reshape(N).to(dtype)

    params_free = torch.cat([
        torch.tensor([math.log(fx0), math.log(fy0), a_hat0, b_hat0],
                     dtype=dtype, device=device),
        torch.stack([roll0, pitch0], dim=-1).reshape(-1),   # [r0,p0,r1,p1,...]
    ])

    cx_t = torch.tensor(float(cx), dtype=dtype, device=device)
    cy_t = torch.tensor(float(cy), dtype=dtype, device=device)
    sin_lat_gt = torch.sin(gt_lat.squeeze(1))                # (N, H, W)

    # Per-view √w (soft weights), flattened per view
    sqrt_w = None
    if weights is not None:
        sqrt_w = torch.sqrt(weights.to(device=device, dtype=dtype).clamp(min=0))  # (N,H,W)

    # Per-view subsample indices (shared random subset, filtered by valid_gt[i])
    flat_idx_list = [None] * N
    if sample_pixels > 0 and sample_pixels < H * W:
        gen = torch.Generator(device="cpu").manual_seed(42)
        base = torch.randperm(H * W, generator=gen, device="cpu")[:sample_pixels].to(device)
        for i in range(N):
            vi = valid_gt[i].reshape(-1)
            flat_idx_list[i] = base[vi[base]]

    # Residual kernel, parameterized by view i's OWN 6 free params. Both
    # jac_mode paths call this same kernel — dense slices them out of the full
    # θ (so jacfwd still sees the whole 4+2N vector and produces the zero
    # blocks), blocked differentiates it directly. Sharing the kernel is what
    # guarantees the two modes cannot drift apart.
    def _view_residual6(pf6, i):
        """pf6 = [log_fx, log_fy, α̂, β̂, roll_i, pitch_i] → residual of view i."""
        fx = torch.exp(pf6[0]); fy = torch.exp(pf6[1])
        alpha = torch.sigmoid(pf6[2])
        beta = torch.sigmoid(pf6[3]) * (beta_max - beta_min) + beta_min
        params = torch.stack([fx, fy, cx_t, cy_t, alpha, beta])
        up_c_now = _rp_to_up(pf6[4], pf6[5])
        up_est, lat_est, valid_est = EUCM.compute_up_lat_field(
            params, H, W, up_c_now, device=device)
        r_up = (up_est - gt_up[i]).reshape(2, -1)            # (2, H*W)
        r_lat = (torch.sin(lat_est.squeeze(0)) - sin_lat_gt[i]).flatten()  # (H*W,)

        w = None
        if sqrt_w is not None:
            w = sqrt_w[i].reshape(-1)
        if use_geom_valid:
            gv = valid_est.reshape(-1).to(dtype)
            w = gv if w is None else (w * gv)
        if w is not None:
            r_up = r_up * w[None, :]
            r_lat = r_lat * w

        fidx = flat_idx_list[i]
        if fidx is not None:
            r_up = r_up[:, fidx]
            r_lat = r_lat[fidx]
        r_up = r_up.reshape(-1)
        r_lat_w = (lam_lat ** 0.5) * r_lat
        out = torch.cat([r_up, r_lat_w])
        # IRLS re-weighting. sqrt_hw[i] is a plain constant tensor captured from
        # the enclosing scope — NOT a function of pf — so jacfwd carries it into
        # J as a scale factor and JᵀJ becomes JᵀWJ, exactly as multiplying the
        # normal equations by W would (which is what GeoCalib does directly).
        if sqrt_hw[i] is not None:
            out = out * sqrt_hw[i]
        return out

    def _slice6(pf, i):
        """Full θ (4+2N,) → view i's own 6 free params. Differentiable."""
        return torch.cat([pf[:4], pf[4 + 2 * i: 6 + 2 * i]])

    def residual_fn(pf):
        return torch.cat([_view_residual6(_slice6(pf, i), i) for i in range(N)])

    def _view_residuals(pf):
        """Per-view residual vectors, uncatenated (list of (M_i,))."""
        return [_view_residual6(_slice6(pf, i), i) for i in range(N)]

    if use_geom_valid and jac_mode in ("analytic", "analytic_batch"):
        jac_mode = "blocked"
    is_batch = jac_mode == "analytic_batch"
    if is_batch:
        _lens = {int(fi.numel()) if fi is not None else H * W for fi in flat_idx_list}
        if len(_lens) != 1:
            is_batch = False
    is_analytic = jac_mode in ("analytic", "analytic_batch")
    is_blocked = jac_mode in ("blocked", "analytic", "analytic_batch")
    if jac_mode not in ("dense", "blocked", "analytic", "analytic_batch"):
        raise ValueError("jac_mode must be 'dense', 'blocked', 'analytic' or 'analytic_batch', "
                         f"got {jac_mode!r}")
    if is_analytic:
        from .eucm_analytic import pf_residual, pixel_coords
        _an = []
        for i in range(N):
            fi = flat_idx_list[i] if flat_idx_list[i] is not None else torch.arange(H * W, device=device)
            _an.append((pixel_coords(fi, W, dtype), gt_up[i].reshape(2, -1)[:, fi],
                        sin_lat_gt[i].reshape(-1)[fi],
                        None if sqrt_w is None else sqrt_w[i].reshape(-1)[fi]))

        def _view_rj(pf6, i, need_jac):
            pix, gs, ls, sw = _an[i]
            r_i, J_i = pf_residual(pf6, pix, gs, ls, cx_t, cy_t, beta_min, beta_max,
                                   lam_lat=lam_lat, sqrt_w=sw, need_jac=need_jac)
            if sqrt_hw[i] is not None:
                r_i = r_i * sqrt_hw[i]
                if J_i is not None:
                    J_i = J_i * sqrt_hw[i][:, None]
            return r_i, J_i

        _view_residual6 = lambda pf6, i: _view_rj(pf6, i, False)[0]  # noqa: E731

    if is_batch:
        from .eucm_analytic import pf_residual_batched
        _bpix = torch.stack([t[0] for t in _an])                     # (N, M, 2)
        _bgs = torch.stack([t[1] for t in _an])                      # (N, 2, M)
        _bls = torch.stack([t[2] for t in _an])                      # (N, M)
        _bsw = None if sqrt_w is None else torch.stack([t[3] for t in _an])

        def _batch_rj(pf, need_jac):
            r_b, J_b = pf_residual_batched(pf[:4], pf[4:].view(N, 2), _bpix, _bgs, _bls,
                                           cx_t, cy_t, beta_min, beta_max, lam_lat=lam_lat,
                                           sqrt_w=_bsw, need_jac=need_jac)
            if sqrt_hw[0] is not None:
                s_b = torch.stack(sqrt_hw)                           # (N, 3M)
                r_b = r_b * s_b
                if J_b is not None:
                    J_b = J_b * s_b[:, :, None]
            return r_b, J_b

        def _view_residuals(pf):  # noqa: F811
            return list(_batch_rj(pf, False)[0].unbind(0))

    if damping_mode not in ("identity", "diag"):
        raise ValueError(
            f"damping_mode must be 'identity' or 'diag', got {damping_mode!r}")
    if robust not in ("none", "huber"):
        raise ValueError(f"robust must be 'none' or 'huber', got {robust!r}")
    use_robust = robust != "none"

    def _huber_sqrt_w(r_raw):
        """√ρ'(‖r‖²/a²) for one view's *unweighted* residual [r_up(2M) ; r_lat(M)]."""
        m = r_raw.numel() // 3
        r_up = r_raw[:2 * m].reshape(2, m)
        r_lat = r_raw[2 * m:] / (lam_lat ** 0.5)   # undo λ so `a` means the same
        x_up = (r_up * r_up).sum(0) / (robust_scale_up ** 2)
        x_lat = (r_lat * r_lat) / (robust_scale_lat ** 2)
        # ρ'(x) = 1 if x ≤ 1 else x^{-1/2}  (Huber, GeoCalib huber_loss:85)
        w_up = torch.where(x_up <= 1, torch.ones_like(x_up),
                           x_up.clamp(min=1e-12).rsqrt())
        w_lat = torch.where(x_lat <= 1, torch.ones_like(x_lat),
                            x_lat.clamp(min=1e-12).rsqrt())
        s_up, s_lat = w_up.sqrt(), w_lat.sqrt()
        return torch.cat([s_up, s_up, s_lat])      # matches [u…, v…, lat…] layout

    def _reweight(rs_in):
        """Refresh sqrt_hw from the given residuals; return them re-weighted.

        rs_in carries the *old* weights, so divide them out first. Huber's
        weight has a positive floor (a/‖r‖), so the division is safe.
        """
        rs_raw = ([ri if sqrt_hw[i] is None else ri / sqrt_hw[i].clamp(min=1e-12)
                   for i, ri in enumerate(rs_in)])
        for i, ri in enumerate(rs_raw):
            sqrt_hw[i] = _huber_sqrt_w(ri)
        return [ri * sqrt_hw[i] for i, ri in enumerate(rs_raw)]

    sqrt_hw = [None] * N   # per-view √w, refreshed only on accepted steps

    jac_fn = None if is_blocked else jacfwd(residual_fn)
    if is_analytic:
        jac6_fn = lambda pf6, i: _view_rj(pf6, i, True)[1]  # noqa: E731
    else:
        jac6_fn = jacfwd(_view_residual6) if is_blocked else None

    n_p = params_free.shape[0]
    eye_p = torch.eye(n_p, dtype=dtype, device=device)

    def _cost_of(rs, r_cat):
        # dense keeps the original single-tensor reduction so its numbers stay
        # bit-identical to the pre-refactor solver; blocked sums per view.
        return (0.5 * sum(float((ri * ri).sum()) for ri in rs) if is_blocked
                else 0.5 * (r_cat * r_cat).sum().item())

    def _normal_eqs(pf, rs, r_cat):
        """(JᵀJ, Jᵀr) at pf, reusing the already-computed residuals."""
        if not is_blocked:
            J = jac_fn(pf)                                   # (M, 4+2N)
            return J.T @ J, J.T @ r_cat
        JtJ = torch.zeros((n_p, n_p), dtype=dtype, device=device)
        Jtr = torch.zeros(n_p, dtype=dtype, device=device)
        if is_batch:
            _, J_b = _batch_rj(pf, True)                     # (N, 3M, 6)
            r_b = torch.stack(rs)                            # (N, 3M)
            J_f, J_g = J_b[..., :4], J_b[..., 4:]
            JtJ[:4, :4] = torch.einsum("nmi,nmj->ij", J_f, J_f)
            H_fg = torch.einsum("nmi,nmj->nij", J_f, J_g)    # (N, 4, 2)
            H_gg = torch.einsum("nmi,nmj->nij", J_g, J_g)    # (N, 2, 2)
            JtJ[:4, 4:] = H_fg.permute(1, 0, 2).reshape(4, 2 * N)
            JtJ[4:, :4] = JtJ[:4, 4:].T
            gi = torch.arange(N, device=device)
            Gb = torch.zeros((N, 2, N, 2), dtype=dtype, device=device)
            Gb[gi, :, gi, :] = H_gg
            JtJ[4:, 4:] = Gb.reshape(2 * N, 2 * N)
            Jtr[:4] = torch.einsum("nmi,nm->i", J_f, r_b)
            Jtr[4:] = torch.einsum("nmi,nm->ni", J_g, r_b).reshape(-1)
            return JtJ, Jtr
        for i in range(N):
            J_i = jac6_fn(_slice6(pf, i), i)                 # (M_i, 6)
            J_f, J_g = J_i[:, :4], J_i[:, 4:]                # intrinsics | gravity
            g = slice(4 + 2 * i, 6 + 2 * i)
            JtJ[:4, :4] += J_f.T @ J_f                       # H_ff accumulates
            JtJ[:4, g] = J_f.T @ J_g                         # cross block
            JtJ[g, :4] = JtJ[:4, g].T
            JtJ[g, g] = J_g.T @ J_g                          # H_gg,i
            Jtr[:4] += J_f.T @ rs[i]
            Jtr[g] = J_g.T @ rs[i]
        # Off-diagonal gravity blocks (view i vs view j≠i) stay exactly zero —
        # that is the structure dense computes numerically and throws away.
        return JtJ, Jtr

    def _try_residuals(pf):
        """Residuals at pf, or None if the forward model cannot be evaluated.

        An LM trial step can push the params into a region where the EUCM
        forward itself blows up: as α→1 with Δ→0 the unprojection denominator
        (α√Δ + 1-α) collapses, ∂b/∂u and ∂b/∂v go parallel, and the 2x2 normal
        equations inside compute_up_lat_field are singular (raises _LinAlgError).
        The right LM response is to reject that step and increase damping — not
        to let the exception escape, which in eval kills the whole sequence into
        NaN via the EUCM branch's blanket try. Observed on real 2d3ds sequences
        whose α pins to the 0.999 bound; `diag` damping reaches it more often
        than `identity`, but the fragility is not specific to either.
        """
        try:
            return _view_residuals(pf)
        except Exception:
            return None

    rs = _view_residuals(params_free)
    if use_robust:
        rs = _reweight(rs)
    r = None if is_blocked else torch.cat(rs)
    cost = _cost_of(rs, r)
    damping = damping_init
    # 'cost' (cost<1e-4), 'damping' (damping>1e10, no descent direction left),
    # 'nan' (NaN trial cost), 'max_iter' (budget exhausted). Bookkeeping only.
    history = {'cost': [cost], 'iters': 0, 'n_reject': 0, 'n_unevaluable': 0,
               'stop': 'max_iter'}
    # 'cost_iter'[k] = cost after k iterations (k=0 is the init; rejected steps repeat
    history['cost_iter'] = [cost]

    _ne_cache = None
    for step in range(max_iter):
        if step > 0:
            history['cost_iter'].append(cost)
        history['iters'] = step + 1   # count it up-front: every `break`/`continue`
                                      # below used to skip the tail assignment, so
                                      # the reported iters was short (a solve-fail
                                      # spin could burn half the budget invisibly).
        if _ne_cache is None:
            _ne_cache = _normal_eqs(params_free, rs, r)
        JtJ, Jtr = _ne_cache
        if damping_mode == "diag":
            # Marquardt: scale-invariant, damping is relative to each param's
            # own curvature. clamp guards params with (near-)zero curvature.
            lhs = JtJ + damping * JtJ.diagonal().clamp(min=1e-9).diag_embed()
        else:
            lhs = JtJ + damping * eye_p
        try:
            delta = torch.linalg.solve(lhs, -Jtr)
        except Exception:
            damping *= damping_grow
            if damping > 1e10:   # was missing: a persistently singular JᵀJ used
                history['stop'] = 'damping'
                break            # to spin here until max_iter, doing nothing
            continue

        params_trial = params_free + delta
        rs_trial = _try_residuals(params_trial)
        if rs_trial is None:
            history['n_unevaluable'] += 1
            damping *= damping_grow
            if damping > 1e10:
                history['stop'] = 'damping'
                break
            continue
        r_trial = None if is_blocked else torch.cat(rs_trial)
        cost_trial = _cost_of(rs_trial, r_trial)

        if not (cost_trial == cost_trial):   # NaN
            if verbose:
                print(f"  LM-shared {step:3d}: cost NaN → break")
            history['stop'] = 'nan'
            break

        if cost_trial < cost:
            params_free = params_trial
            _ne_cache = None
            damping = max(damping * damping_shrink, 1e-10)
            rs = rs_trial
            r = r_trial
            cost = cost_trial
            if use_robust:
                # Accepted → refresh the IRLS weights and re-express the cost
                # under them, so the next iteration's accept test compares like
                # with like. history['cost'] is therefore not monotone under
                # `huber` (the weighting changes underneath it) — that is normal
                rs = _reweight(rs)
                r = None if is_blocked else torch.cat(rs)
                cost = _cost_of(rs, r)
            history['cost'].append(cost)
            if verbose:
                fx_v = math.exp(float(params_free[0]))
                a_v = float(torch.sigmoid(params_free[2]))
                b_v = float(torch.sigmoid(params_free[3])) * (beta_max - beta_min) + beta_min
                print(f"  LM-shared {step:3d}: cost={cost:.4e} ↓ damp={damping:.2e} "
                      f"fx={fx_v:.2f} α={a_v:.3f} β={b_v:.3f} |δ|={delta.norm().item():.2e}")
            if delta.norm().item() < 1e-8 or cost < 1e-4:
                history['stop'] = 'step' if delta.norm().item() < 1e-8 else 'cost'
                break
        else:
            history['n_reject'] += 1
            damping *= damping_grow
            if damping > 1e10:
                history['stop'] = 'damping'
                break
    if max_iter > 0:
        history['cost_iter'].append(cost)

    # Extract shared params + per-view gravity
    with torch.no_grad():
        fx = torch.exp(params_free[0]); fy = torch.exp(params_free[1])
        alpha = torch.sigmoid(params_free[2])
        beta = torch.sigmoid(params_free[3]) * (beta_max - beta_min) + beta_min
        params_shared = torch.stack([fx, fy, cx_t, cy_t, alpha, beta])
        up_c_est = torch.stack([
            _rp_to_up(params_free[4 + 2 * i], params_free[5 + 2 * i]) for i in range(N)
        ])

    return params_shared.detach(), up_c_est.detach(), history


def pixel_reproj_metrics(gt_params, est_params, H, W,
                         thresholds=(1.0, 3.0, 5.0, 10.0),
                         device=None):
    """Compute pixel reprojection error between two EUCM parameterizations."""
    if device is None:
        device = gt_params.device
    dtype = gt_params.dtype
    vv, uu = torch.meshgrid(
        torch.arange(H, device=device, dtype=dtype) + 0.5,
        torch.arange(W, device=device, dtype=dtype) + 0.5,
        indexing='ij',
    )
    grid = torch.stack([uu, vv], dim=-1).reshape(-1, 2)

    b_gt, valid_u = EUCM.unproject(gt_params, grid)
    im_pred, valid_p = EUCM.project(est_params, b_gt)
    valid = valid_u & valid_p

    err = torch.linalg.norm(grid - im_pred, dim=-1)
    err_v = err[valid]
    if err_v.numel() == 0:
        out = {'n_valid': 0,
               'reproj_mean': float('nan'), 'reproj_median': float('nan'),
               'reproj_max': float('nan'),
               'ang_mean_deg': float('nan'), 'ang_median_deg': float('nan')}
        for th in thresholds:
            out[f'reproj@{int(th)}'] = float('nan')
        return out

    b_est, valid_e = EUCM.unproject(est_params, grid)
    ok = valid_u & valid_e
    cos = (b_gt * b_est).sum(-1).clamp(-1 + 1e-8, 1 - 1e-8)
    ang = torch.acos(cos)
    ang_v = ang[ok]

    out = {
        'n_valid': int(valid.sum()),
        'reproj_mean':   float(err_v.mean()),
        'reproj_median': float(err_v.median()),
        'reproj_max':    float(err_v.max()),
        'ang_mean_deg':   float(ang_v.mean() * 180 / math.pi) if ang_v.numel() else float('nan'),
        'ang_median_deg': float(ang_v.median() * 180 / math.pi) if ang_v.numel() else float('nan'),
    }
    for th in thresholds:
        out[f'reproj@{int(th)}'] = float((err_v < th).float().mean())
    return out
