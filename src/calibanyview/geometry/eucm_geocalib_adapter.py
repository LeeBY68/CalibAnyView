"""GeoCalib camera adapter for the Enhanced Unified Camera Model.

Projection operates in normalized coordinates with Z = 1. The distortion
Jacobian uses the BaseCamera autograd interface. Call install() to register
EUCM and enable distortion optimization in the GeoCalib solver.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch

from ..dependencies import geocalib_dependencies

geocalib_dependencies()

from siclib.geometry.base_camera import BaseCamera
from siclib.utils.tensor import autocast


class EUCMCamera(BaseCamera):
    """Enhanced Unified Camera Model (Khomutenko et al., RA-L 2015).

    Layout: `(..., {w, h, fx, fy, cx, cy, alpha, beta})` = 8 params.
    - alpha ∈ (0, 1) : shape parameter (0 ⇒ pinhole; 1 ⇒ degenerate)
    - beta  > 0      : elongation parameter (1 ⇒ equivalent to UCM)

    Forward projection (in normalized image coords with Z = 1):
        r² = X² + Y²
        d  = sqrt(β·r² + 1)
        den = α·d + (1 − α)
        distort(X, Y) = (X, Y) / den    ← scale = 1/den

    Backward (undistort):  given `(m, n) = (X, Y) / den`, solve for `den`.
    Substituting `X = m·den`, `Y = n·den` into `den = α·sqrt(β·(X² + Y²)+1) +
    (1-α)`, squaring, and re-arranging gives a quadratic in `den`:
        (1 − α²·β·R²)·den² − 2(1−α)·den + (1 − 2α) = 0     with R² = m² + n²
    The positive root `den = [(1-α) + √Δ] / (1 − α²·β·R²)` is the correct one
    (verified: at α = 0, discriminant Δ = 0, den = 1, so undistort is
    identity — pinhole recovery ✓).

    Invariants:
      * `distort(undistort(m, n)) = (m, n)` and `undistort(distort(X, Y)) = (X, Y)`
        — verified numerically for α∈[0.3, 0.65], β∈[0.6, 1.3], R < image edge.
      * At `α = 0`: reduces to `Pinhole` identity.
      * At `β = 1`: coincides with UCM ξ = α/(1−α).
    """

    _eps = 1e-8
    # Sensible defaults used when caller (e.g. get_trivial_estimation) does
    # not specify a (α, β). Kept away from the degenerate α = 0 corner where
    # distort is identity and the LM Hessian becomes singular.
    _DEFAULT_ALPHA = 0.5
    _DEFAULT_BETA = 1.0

    # ── Meta ────────────────────────────────────────────────────────────
    @classmethod
    def name(cls) -> str:
        return "eucm"

    # ── Init from dict (override BaseCamera to inject non-degenerate α, β) ─
    @classmethod
    def from_dict(cls, param_dict):
        """Add EUCM-friendly α, β defaults when the caller did not pass them.

        BaseCamera.from_dict falls back to k1 = k2 = 0 when no distortion
        info is supplied. For EUCM that's α = β = 0, a degenerate camera
        (α = 0 collapses distort to identity, making the LM Hessian
        singular). Substitute α = 0.5, β = 1.0 — the center of the
        parameter space and a standard UCM equivalence.
        """
        cam = super().from_dict(param_dict)
        has_dist = ("dist" in param_dict) or ("k1_hat" in param_dict) \
                    or ("k1" in param_dict) or ("k2" in param_dict)
        if not has_dist:
            cam._data[..., 6] = cls._DEFAULT_ALPHA
            cam._data[..., 7] = cls._DEFAULT_BETA
        return cam

    # ── Distortion param access ─────────────────────────────────────────
    @property
    def dist(self) -> torch.Tensor:
        """(..., 2)  ↦  [alpha, beta]."""
        return self._data[..., 6:8]

    @classmethod
    def num_dist_params(cls) -> int:
        return 2

    @property
    def alpha(self) -> torch.Tensor:
        return self._data[..., 6]

    @property
    def beta(self) -> torch.Tensor:
        return self._data[..., 7]

    def update_dist(self, delta: torch.Tensor,
                    dist_range: Optional[Tuple[float, float]] = None):
        """Apply LM delta to (α, β) with per-parameter clamping.

        The `dist_range` argument exists only for signature compatibility
        with SimpleRadial/Radial; α and β live on very different scales, so
        we clamp each per-parameter:
            α ∈ [ε, 1−ε]   (avoid the degenerate endpoints)
            β ∈ [ε, 100]   (avoid divergence; 100 is a generous upper cap)
        """
        # Broadcast delta to (..., 2)
        delta_dist = self.new_zeros(self.dist.shape) + delta
        new_dist = self.dist + delta_dist
        alpha_new = new_dist[..., 0].clamp(self._eps, 1.0 - self._eps)
        beta_new = new_dist[..., 1].clamp(self._eps, 100.0)
        new_dist = torch.stack([alpha_new, beta_new], dim=-1)
        data = torch.cat([self.size, self.f, self.c, new_dist], -1)
        return self.__class__(data)

    # ── Validity ────────────────────────────────────────────────────────
    @autocast
    def check_valid(self, p2d: torch.Tensor) -> torch.Tensor:
        """Loose validity: all `True`; callers propagate finer masks from
        `undistort`'s `valid` return when needed."""
        return p2d.new_ones(p2d.shape[:-1]).bool()

    # ── Forward: distort in normalized coords (X, Y at Z=1 → EUCM plane) ──
    def distort(self, p2d: torch.Tensor,
                return_scale: bool = False) -> Tuple[torch.Tensor, ...]:
        """Map pinhole-normalized `(X, Y)` to EUCM-normalized `(m, n)`.

            scale = 1 / (α·√(β·|(X,Y)|² + 1) + (1 − α))
            (m, n) = (X, Y) · scale

        When `return_scale=True`, return `(scale, None)` following the
        SimpleRadial/Radial signature (used by
        `siclib.geometry.perspective_fields.get_up_field`).
        """
        r2 = torch.sum(p2d ** 2, dim=-1, keepdim=True)          # (..., N, 1)
        alpha = self.alpha[..., None, None]                       # (..., 1, 1)
        beta = self.beta[..., None, None]
        d = torch.sqrt((beta * r2 + 1.0).clamp(min=self._eps))    # (..., N, 1)
        den = alpha * d + (1.0 - alpha)                           # (..., N, 1)
        scale = 1.0 / den.clamp(min=self._eps)

        if return_scale:
            return scale, None
        return p2d * scale, self.check_valid(p2d)

    # ── J_distort overrides (closed-form; BaseCamera's autograd fallback
    #    trips vmap on 0-dim tensors and would run slowly regardless).
    def J_distort(self, p2d: torch.Tensor, wrt: str = "pts"):
        """Jacobian of `distort` under various wrt options.

        Derivations follow chain rule on
            scale = 1 / (α·d + (1−α)),   d = sqrt(β·r² + 1),   r² = |p2d|²
        """
        r2 = torch.sum(p2d ** 2, dim=-1, keepdim=True)          # (..., N, 1)
        alpha = self.alpha[..., None, None]
        beta = self.beta[..., None, None]
        d = torch.sqrt((beta * r2 + 1.0).clamp(min=self._eps))    # (..., N, 1)
        den = alpha * d + (1.0 - alpha)                           # (..., N, 1)

        if wrt == "scale2pts":
            return -alpha * beta * p2d / (d * den ** 2 + self._eps)   # (..., N, 2)

        if wrt == "scale2dist":
            dscale_dalpha = (1.0 - d) / (den ** 2 + self._eps)
            dscale_dbeta = -alpha * r2 / (2.0 * d * den ** 2 + self._eps)
            return torch.cat([dscale_dalpha, dscale_dbeta], dim=-1)    # (..., N, 2)

        if wrt == "pts":
            # dscale/dr² = -α·β / (2·d·den²)
            eye2 = torch.eye(2, device=p2d.device, dtype=p2d.dtype)
            scale_diag = (1.0 / (den + self._eps)) * eye2.expand(
                p2d.shape[:-1] + (2, 2))                              # (..., N, 2, 2)
            dscale_dr2 = -alpha * beta / (2.0 * d * den ** 2 + self._eps)  # (..., N, 1)
            pp = torch.einsum("...i,...j->...ij", p2d, p2d)          # (..., N, 2, 2)
            return scale_diag + 2.0 * dscale_dr2[..., None] * pp

        return super().J_distort(p2d, wrt)

    # ── J_up_projection_offset overrides (closed-form) ──────────────────
    def J_up_projection_offset(self, p2d: torch.Tensor, wrt: str = "uv"):
        """Jacobian of the up-projection offset, i.e. d(coef·uv)/d{uv, dist}.

        offset(uv) = coef · uv,   coef = -α·β / (d · den²)
        """
        r2 = torch.sum(p2d ** 2, dim=-1, keepdim=True)
        alpha = self.alpha[..., None, None]
        beta = self.beta[..., None, None]
        d = torch.sqrt((beta * r2 + 1.0).clamp(min=self._eps))
        den = alpha * d + (1.0 - alpha)

        coef = -alpha * beta / (d * den ** 2 + self._eps)             # (..., N, 1)

        if wrt == "uv":
            # dcoef/dr² = α·β² · (2αd + den) / (2·d³·den³)
            dcoef_dr2 = (alpha * beta ** 2 * (2.0 * alpha * d + den)) / (
                2.0 * d ** 3 * den ** 3 + self._eps
            )                                                            # (..., N, 1)
            eye2 = torch.eye(2, device=p2d.device, dtype=p2d.dtype)
            J = coef[..., None] * eye2.expand(p2d.shape[:-1] + (2, 2))   # (..., N, 2, 2)
            pp = torch.einsum("...i,...j->...ij", p2d, p2d)             # (..., N, 2, 2)
            return J + 2.0 * dcoef_dr2[..., None] * pp                   # (..., N, 2, 2)

        if wrt == "dist":
            # dcoef/dα = β · (α·d − 1 − α) / (d · den³)
            # dcoef/dβ = -α / (d·den²) + α·β·r²·(den + 2·α·d) / (2·d³·den³)
            dcoef_dalpha = beta * (alpha * d - 1.0 - alpha) / (
                d * den ** 3 + self._eps
            )                                                            # (..., N, 1)
            dcoef_dbeta = -alpha / (d * den ** 2 + self._eps) + \
                alpha * beta * r2 * (den + 2.0 * alpha * d) / (
                    2.0 * d ** 3 * den ** 3 + self._eps
                )                                                        # (..., N, 1)
            # Stack columns → (..., N, 2, num_dist=2)
            col_alpha = dcoef_dalpha * p2d                              # (..., N, 2)
            col_beta = dcoef_dbeta * p2d                                # (..., N, 2)
            return torch.stack([col_alpha, col_beta], dim=-1)           # (..., N, 2, 2)

        return super().J_up_projection_offset(p2d, wrt)

    # ── J_undistort(wrt="dist") · closed-form override ──────────────────
    #
    # The BaseCamera autograd fallback here uses
    # where `self[i].dist` is a (K,)-shape tensor. For K=1 (SimpleRadial /
    # SimpleDivisional) this returns the expected (N, 2, K=1). For K=2 (our
    # EUCM), vmap dispatches over the 2 dist params and returns transposed
    # shape (K, N, 2), which breaks J_latitude_field's einsum downstream.
    # Overriding with closed-form keeps the shape (B, N, 2, K=2).
    #
    # `undistort` output is p2d · f, where f is a scalar function of (α, β, R²):
    # → chain-rule for df/dα, df/dβ then multiply by p2d.
    def J_undistort(self, p2d: torch.Tensor, wrt: str = "pts"):
        if wrt != "dist":
            # For "pts", BaseCamera's autograd fallback correctly returns
            # (B, N, 2, 2) — verified by inspection. Let it handle.
            return super().J_undistort(p2d, wrt)

        R2 = torch.sum(p2d ** 2, dim=-1, keepdim=True)          # (..., N, 1)
        alpha = self.alpha[..., None, None]                       # (..., 1, 1)
        beta = self.beta[..., None, None]
        one_minus_a = 1.0 - alpha

        A = 1.0 - alpha ** 2 * beta * R2                          # (..., N, 1)
        disc = 4.0 * (one_minus_a ** 2 - A * (1.0 - 2.0 * alpha)) # (..., N, 1)
        sqrt_disc = torch.sqrt(disc.clamp(min=0.0))
        A_safe = A + (A.abs() < self._eps).to(A.dtype) * self._eps

        g = 2.0 * one_minus_a + sqrt_disc                         # numerator of f
        two_A_sq = (2.0 * A_safe) ** 2

        # dA/dα = -2·α·β·R²;  dA/dβ = -α²·R²
        dA_da = -2.0 * alpha * beta * R2
        dA_db = -(alpha ** 2) * R2

        # dΔ/dα = 8α·[1 + β·R²·(1−3α)]  ;  dΔ/dβ = 4·α²·R²·(1−2α)
        d_disc_da = 8.0 * alpha * (1.0 + beta * R2 * (1.0 - 3.0 * alpha))
        d_disc_db = 4.0 * (alpha ** 2) * R2 * (1.0 - 2.0 * alpha)

        two_sqrt_disc = 2.0 * sqrt_disc + self._eps
        d_sqrt_disc_da = d_disc_da / two_sqrt_disc
        d_sqrt_disc_db = d_disc_db / two_sqrt_disc

        # dg/dα = -2 + d√Δ/dα ;  dg/dβ = d√Δ/dβ
        dg_da = -2.0 + d_sqrt_disc_da
        dg_db = d_sqrt_disc_db

        # df/d· = (dg/d· · 2A − g · 2·dA/d·) / (2A)²
        df_da = (dg_da * 2.0 * A - 2.0 * g * dA_da) / two_A_sq    # (..., N, 1)
        df_db = (dg_db * 2.0 * A - 2.0 * g * dA_db) / two_A_sq

        # d(p2d · f)/d· = p2d · df/d·   → (..., N, 2)  per param
        J_alpha = df_da * p2d
        J_beta = df_db * p2d
        # Stack columns → (..., N, 2, K=2). Match Radial's convention at
        # camera.py:277.
        return torch.stack([J_alpha, J_beta], dim=-1)

    # ── Backward: undistort EUCM-normalized (m, n) → pinhole-normalized ──
    @autocast
    def undistort(self, p2d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Solve `den` from the quadratic in `den`, then return `(m·den, n·den)`.

        Quadratic:  (1 − α²·β·R²)·f² − 2(1−α)·f + (1 − 2α) = 0
        We take the "+" root; at α=0 both roots coincide at 1.
        """
        R2 = torch.sum(p2d ** 2, dim=-1, keepdim=True)            # (..., N, 1)
        alpha = self.alpha[..., None, None]
        beta = self.beta[..., None, None]

        A = 1.0 - alpha ** 2 * beta * R2                          # (..., N, 1)
        one_minus_a = 1.0 - alpha
        disc = 4.0 * (one_minus_a ** 2 - A * (1.0 - 2.0 * alpha))
        sqrt_disc = torch.sqrt(disc.clamp(min=0.0))
        # Guard A ≈ 0 (only touches R² near 1/(α²β), i.e. very far from
        # center for typical α, β — invalidated pixels).
        A_safe = A.clone()
        A_safe = A_safe.masked_fill(A_safe.abs() < self._eps,
                                     self._eps if not torch.is_complex(A_safe)
                                     else self._eps + 0j)
        den = (2.0 * one_minus_a + sqrt_disc) / (2.0 * A_safe)
        den = den.clamp(min=self._eps)

        valid = (disc.squeeze(-1) >= 0) & (A.squeeze(-1) > 0)
        return p2d * den, valid


# ══════════════════════════════════════════════════════════════════════════
# Monkey-patch registration
# ══════════════════════════════════════════════════════════════════════════

_INSTALLED = False


def install() -> None:
    """Register EUCMCamera into GeoCalib's registry & LM whitelist.

    Idempotent: safe to call from multiple import sites (e.g. both from
    the single-view pipeline).
    """
    global _INSTALLED
    if _INSTALLED:
        return

    # 1) camera_models registry (used by the CalibAnyView single-view pipeline, and by LMOptimizer.set_camera_model at
    #    lm_optimizer.py:74).
    from siclib.geometry import camera as _gc_cam
    _gc_cam.camera_models["eucm"] = EUCMCamera

    # 2) LM whitelist for estimate_dist (lm_optimizer.py:114-117). EUCM needs
    #    to be added so LM optimizes (α, β) alongside gravity & focal.
    from siclib.models.optimization import lm_optimizer as _lm
    _orig_setup = _lm.LMOptimizer.setup_optimization_and_priors

    _EUCM_ALLOW = ("eucm",)

    def _patched_setup(self, data=None, shared_intrinsics: bool = False):
        _orig_setup(self, data=data, shared_intrinsics=shared_intrinsics)
        # After original setup, augment estimate_dist for eucm if applicable.
        if self.camera_model.name() in _EUCM_ALLOW:
            self.estimate_dist = True
            # Rebuild dist_delta_dims (mirrors original logic in
            # lm_optimizer.py:127-133).
            self.dist_delta_dims = tuple(
                range(
                    self.focal_delta_dims[-1] + 1,
                    self.focal_delta_dims[-1] + 1
                    + self.camera_model.num_dist_params(),
                )
            )
            # `n_intrinsic_params` also needs the update to include eucm dist:
            self.n_intrinsic_params = int(self.estimate_focal) + (
                self.camera_model.num_dist_params()
                if getattr(self, "camera_has_distortion", False)
                else 0
            )

    _lm.LMOptimizer.setup_optimization_and_priors = _patched_setup

    # 3) camera_has_distortion flag — set by set_camera_model via
    #    `hasattr(camera_model, "dist")`. EUCMCamera has `dist` property, so
    #    this is already True. No patch needed.

    _INSTALLED = True


# Auto-install on import — matches the pattern of AnyCalib's factory
# self-registration.
install()
