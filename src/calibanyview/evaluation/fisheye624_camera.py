"""Fisheye624Camera · GeoCalib BaseCamera adapter for Meta's FisheyeRadTanThinPrism.

MODEL DEFINITION (authoritative source)
---------------------------------------
`projectaria_tools/core/calibration/camera_projections/FisheyeRadTanThinPrism.h`,
template instance `<numK=6, useTangential=true, useThinPrism=true,
useSingleFocalLength=true>` ⇒ `kNumParams = 3 + 6 + 2 + 4 = 15`, laid out as
`[f, cx, cy, k1..k6, p1, p2, s1..s4]` (matches `meta["gt_params15"]`).

Forward projection:

    (a, b)     = (x/z, y/z)
    r          = hypot(a, b)
    theta      = atan(r)
    th_radial  = 1 + k1*th^2 + k2*th^4 + k3*th^6 + k4*th^8 + k5*th^10 + k6*th^12
    theta_d    = theta * th_radial
    (xr, yr)   = theta_d * (a, b) / r          # r -> 0 limit: (a, b) * th_radial
    rd2        = xr^2 + yr^2  ( == theta_d^2 )
    temp       = 2*(xr*p1 + yr*p2)
    u_dist     = xr + temp*xr + rd2*p1 + s1*rd2 + s2*rd2^2
    v_dist     = yr + temp*yr + rd2*p2 + s3*rd2 + s4*rd2^2
    (u, v)     = f * (u_dist, v_dist) + (cx, cy)

The tangential and thin-prism terms operate on angular-plane coordinates.
This camera supplies ground truth to the evaluation metrics and has no solver
Jacobian or radial-only scale. Fisheye624 fields are rendered by projection
and unprojection in `fisheye624_fields`.

"""
from __future__ import annotations

from typing import Optional, Tuple

import torch

from ..dependencies import geocalib_dependencies

geocalib_dependencies()

from siclib.geometry.base_camera import BaseCamera
from siclib.utils.tensor import autocast


class Fisheye624Camera(BaseCamera):
    """Meta Fisheye624 (FisheyeRadTanThinPrism, 6 radial / 2 tangential / 4 prism).

    Layout: `(..., {w, h, fx, fy, cx, cy, k1..k6, p1, p2, s1..s4})` = 18 values.

    Note the BaseCamera layout carries `fx, fy` separately while Fisheye624 is a
    single-focal model; callers should pass `fx == fy == f`. `from_params15`
    does this for you.
    """

    _eps = 1e-9
    # Newton budgets. The radial inversion is 1-D and monotonic over the valid
    # range so it converges in ~3 steps; the 2-D uv inversion needs a few more
    # near the corners of a 111-degree fisheye. Both are cheap relative to the
    # 1.9M-point grids these get called on, and both are checked by residual.
    _N_ITER_RADIAL = 12
    _N_ITER_UV = 12

    # ── Construction ────────────────────────────────────────────────────
    @autocast
    def __init__(self, data: torch.Tensor):
        """Bypass `BaseCamera.__init__`, which hard-asserts `shape[-1] in {6,7,8}`
        and zero-pads to 8 — sized for models with at most 2 distortion params.
        Fisheye624 carries 12, so we validate our own width and hand the tensor
        straight to `TensorWrapper`. All BaseCamera accessors (`size`/`f`/`c`)
        index the first 6 slots and are unaffected.
        """
        assert data.shape[-1] == 18, (
            f"expected (..., 18) = w,h,fx,fy,cx,cy + 12 dist; got {tuple(data.shape)}")
        super(BaseCamera, self).__init__(data)

    # ── Meta ────────────────────────────────────────────────────────────
    @classmethod
    def name(cls) -> str:
        return "fisheye624"

    @classmethod
    def num_dist_params(cls) -> int:
        return 12

    @classmethod
    def from_params15(cls, params15, width, height, device=None, dtype=torch.float64):
        """Build from Aria's `meta["gt_params15"]` = [f, cx, cy, k1..k6, p1, p2, s1..s4].

        `img_size` is `[side, side]`; the principal point in Aria-mv is exactly
        centered (cx == cy == side/2), but we pass through whatever is stored
        rather than assuming it.
        """
        p = torch.as_tensor(params15, dtype=dtype, device=device).reshape(-1)
        if p.numel() != 15:
            raise ValueError(f"gt_params15 must have 15 values, got {p.numel()}")
        f, cx, cy = p[0], p[1], p[2]
        data = torch.cat([
            torch.tensor([float(width), float(height)], dtype=dtype, device=p.device),
            torch.stack([f, f, cx, cy]),
            p[3:15],                       # k1..k6, p1, p2, s1..s4
        ])
        return cls(data)

    # ── Distortion param access ─────────────────────────────────────────
    @property
    def dist(self) -> torch.Tensor:
        """(..., 12) ↦ [k1..k6, p1, p2, s1..s4]."""
        return self._data[..., 6:18]

    @property
    def k(self) -> torch.Tensor:
        """(..., 6) radial coefficients."""
        return self._data[..., 6:12]

    @property
    def p(self) -> torch.Tensor:
        """(..., 2) tangential coefficients."""
        return self._data[..., 12:14]

    @property
    def s(self) -> torch.Tensor:
        """(..., 4) thin-prism coefficients."""
        return self._data[..., 14:18]

    def update_dist(self, delta: torch.Tensor,
                    dist_range: Optional[Tuple[float, float]] = None):
        raise NotImplementedError(
            "Fisheye624Camera is GT-only and never optimized; see module docstring."
        )

    # ── Validity ────────────────────────────────────────────────────────
    @autocast
    def check_valid(self, p2d: torch.Tensor) -> torch.Tensor:
        """Return one validity value per point; unprojection applies its own mask."""
        return p2d.new_ones(p2d.shape[:-1]).bool()

    # ── Shared helpers ──────────────────────────────────────────────────
    def _coeffs(self, p2d: torch.Tensor):
        """Broadcast (k, p, s) against a `(..., N, 2)` point tensor."""
        k = self.k[..., None, :]       # (..., 1, 6)
        p = self.p[..., None, :]       # (..., 1, 2)
        s = self.s[..., None, :]       # (..., 1, 4)
        return k, p, s

    @staticmethod
    def _th_radial(theta: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """1 + k1*th^2 + k2*th^4 + ... + k6*th^12, evaluated by Horner-ish loop.

        `theta` is `(..., N, 1)`, `k` is `(..., 1, 6)`.
        """
        th2 = theta * theta
        acc = torch.ones_like(theta)
        pw = th2
        for i in range(6):
            acc = acc + pw * k[..., i:i + 1]
            pw = pw * th2
        return acc

    def _apply_tangential_prism(self, xr, yr, p, s):
        """(xr, yr) -> uvDistorted, i.e. the tangential + thin-prism stage."""
        rd2 = xr * xr + yr * yr
        rd4 = rd2 * rd2
        p1, p2 = p[..., 0:1], p[..., 1:2]
        s1, s2, s3, s4 = s[..., 0:1], s[..., 1:2], s[..., 2:3], s[..., 3:4]
        temp = 2.0 * (xr * p1 + yr * p2)
        u = xr + temp * xr + rd2 * p1 + s1 * rd2 + s2 * rd4
        v = yr + temp * yr + rd2 * p2 + s3 * rd2 + s4 * rd4
        return u, v

    def _J_tangential_prism(self, xr, yr, p, s):
        """d(uvDistorted)/d(xr, yr) — the 2x2 Jacobian driving the uv Newton.

        Derived from `_apply_tangential_prism`; every entry is cross-checked
        against `torch.autograd` in `_verify_fisheye624.py`.
        """
        rd2 = xr * xr + yr * yr
        p1, p2 = p[..., 0:1], p[..., 1:2]
        s1, s2, s3, s4 = s[..., 0:1], s[..., 1:2], s[..., 2:3], s[..., 3:4]
        temp = 2.0 * (xr * p1 + yr * p2)

        duu = 1.0 + temp + 4.0 * p1 * xr + 2.0 * s1 * xr + 4.0 * s2 * rd2 * xr
        duv = 2.0 * p2 * xr + 2.0 * p1 * yr + 2.0 * s1 * yr + 4.0 * s2 * rd2 * yr
        dvu = 2.0 * p1 * yr + 2.0 * p2 * xr + 2.0 * s3 * xr + 4.0 * s4 * rd2 * xr
        dvv = 1.0 + temp + 4.0 * p2 * yr + 2.0 * s3 * yr + 4.0 * s4 * rd2 * yr
        return duu, duv, dvu, dvv

    # ── Forward: pinhole-normalized (a, b) -> fisheye-distorted ─────────
    def distort(self, p2d: torch.Tensor,
                return_scale: bool = False) -> Tuple[torch.Tensor, ...]:
        """Map pinhole-normalized `(a, b) = (x/z, y/z)` to Fisheye624 normalized coords.

        `return_scale=True` is unsupported — see module docstring.
        """
        if return_scale:
            raise NotImplementedError(
                "Fisheye624 is not a pure radial-scale model (tangential + thin "
                "prism); no scalar `scale` exists. PF-field paths (up/lat) are "
                "not supported for this camera."
            )
        k, p, s = self._coeffs(p2d)
        a = p2d[..., 0:1]
        b = p2d[..., 1:2]
        r = torch.sqrt((a * a + b * b).clamp(min=0.0))
        theta = torch.atan(r)
        th_rad = self._th_radial(theta, k)
        theta_d = theta * th_rad

        # (xr, yr) = theta_d * (a, b)/r. As r -> 0, theta/r -> 1, so the limit is
        # (a, b) * th_radial; `torch.where` on a safe denominator keeps the
        # gradient finite (the naive form yields 0/0 -> NaN at the optical axis).
        r_safe = r.clamp(min=self._eps)
        scale = torch.where(r > self._eps, theta_d / r_safe, th_rad)
        xr, yr = a * scale, b * scale

        u, v = self._apply_tangential_prism(xr, yr, p, s)
        return torch.cat([u, v], dim=-1), self.check_valid(p2d)

    # ── Backward: fisheye-distorted -> pinhole-normalized ───────────────
    @autocast
    def undistort(self, p2d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Invert `distort` with the official two-stage Newton scheme.

        Stage 1 (2-D): recover `(xr, yr)` from `uvDistorted` by Newton on the
                       tangential + thin-prism map, using the analytic 2x2
                       Jacobian and its closed-form inverse.
        Stage 2 (1-D): recover `theta` from `theta_d = |(xr, yr)|` by Newton on
                       the monotonic radial polynomial.
        Then `(a, b) = tan(theta) * (xr, yr)/theta_d`.

        Returns `(p2d_undistorted, valid)` with `valid` of shape `(..., N)`.
        """
        k, p, s = self._coeffs(p2d)
        u = p2d[..., 0:1]
        v = p2d[..., 1:2]

        # ── Stage 1: uvDistorted -> (xr, yr) ────────────────────────────
        xr, yr = u.clone(), v.clone()          # identity is a good seed
        for _ in range(self._N_ITER_UV):
            ue, ve = self._apply_tangential_prism(xr, yr, p, s)
            ru, rv = u - ue, v - ve
            duu, duv, dvu, dvv = self._J_tangential_prism(xr, yr, p, s)
            det = duu * dvv - duv * dvu
            det = torch.where(det.abs() < self._eps,
                              torch.full_like(det, self._eps), det)
            xr = xr + (dvv * ru - duv * rv) / det
            yr = yr + (-dvu * ru + duu * rv) / det
        # Residual of the 2-D solve, used for the validity mask.
        ue, ve = self._apply_tangential_prism(xr, yr, p, s)
        res_uv = torch.sqrt((u - ue) ** 2 + (v - ve) ** 2)

        # ── Stage 2: theta_d -> theta ───────────────────────────────────
        theta_d = torch.sqrt((xr * xr + yr * yr).clamp(min=0.0))
        theta = theta_d.clone()                # th_radial ~ 1 near the axis
        for _ in range(self._N_ITER_RADIAL):
            th_rad = self._th_radial(theta, k)
            fval = theta * th_rad - theta_d
            th2 = theta * theta
            dfval = torch.ones_like(theta)
            pw = th2
            for i in range(6):
                dfval = dfval + (2 * i + 3) * pw * k[..., i:i + 1]
                pw = pw * th2
            dfval = torch.where(dfval.abs() < self._eps,
                                torch.full_like(dfval, self._eps), dfval)
            theta = theta - fval / dfval
        # theta must stay in the branch where the radial map is monotonic and
        # in front of the camera; beyond pi/2 the bearing would flip sign.
        theta_ok = (theta >= 0) & (theta < (torch.pi / 2 - 1e-6))
        theta = theta.clamp(0.0, torch.pi / 2 - 1e-6)

        # ── Compose: (a, b) = tan(theta) * (xr, yr)/theta_d ─────────────
        r = torch.tan(theta)
        td_safe = theta_d.clamp(min=self._eps)
        scale = torch.where(theta_d > self._eps, r / td_safe,
                            torch.ones_like(theta_d))
        out = torch.cat([xr * scale, yr * scale], dim=-1)

        valid = (theta_ok & (res_uv < 1e-6) & torch.isfinite(out).all(-1, keepdim=True))
        return out, valid.squeeze(-1)
