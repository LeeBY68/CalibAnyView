"""KannalaBrandtCamera · GeoCalib BaseCamera adapter for OPENCV_FISHEYE (KB4).

Why this exists
---------------
ScanNet++ ships ground-truth intrinsics in COLMAP's ``OPENCV_FISHEYE`` model
(= Kannala-Brandt, 4 radial coefficients). The model-agnostic metrics we report
(``agnostic_vfov_error`` / ``agnostic_angular_error`` / ``ac_reproj_dual``) all
consume ``BaseCamera`` subclasses, and GeoCalib's ``siclib.geometry.camera``
only ships pinhole / radial / simple_radial / simple_divisional. AnyCalib does
have a KB implementation (``anycalib/cameras/kannala_brandt.py``) but it lives
in AnyCalib's own *ray-based* camera system, not the ``BaseCamera`` hierarchy —
it cannot be handed to the metric functions.

Relation to ``siclib.geometry.thin_prism_fisheye.ThinPrismFisheye``
-------------------------------------------------------------------
KB is exactly TPF with the tangential (p1, p2) and thin-prism (sx1, sy1) terms
dropped, so ``distort`` is the same equidistant-fisheye warp + radial
polynomial. The important difference is the *inverse*: TPF leaves ``undistort``
unimplemented because its tangential terms make the inverse a 2-D Gauss-Newton
problem. KB is **purely radial**, so the inverse reduces to a 1-D monotonic
scalar equation solvable by Newton iteration — and we need it, because
``ac_reproj_dual`` / ``agnostic_angular_error`` both call ``gt.image2world``.

Model
-----
BaseCamera's pipeline is ``project → distort → denormalize`` where ``distort``
acts on pinhole-normalized coordinates ``(X/Z, Y/Z)``::

    r     = |(X/Z, Y/Z)|
    theta = atan(r)                                   # equidistant fisheye
    theta_d = theta * (1 + k1·theta^2 + k2·theta^4
                         + k3·theta^6 + k4·theta^8)   # KB radial polynomial
    distort:   (X, Y) * (theta_d / r)                 # pure radial rescale
    pixel:     u = fx * x_d + cx,  v = fy * y_d + cy  # BaseCamera.denormalize

so the pixel radius from the principal point is ``f * theta_d``.

``undistort`` inverts the polynomial for ``theta`` given ``theta_d``, then maps
back to the pinhole plane via ``tan(theta)``.

Validity
--------
Unprojection represents bearings as [X, Y, 1] and rejects rays outside the
forward domain. The adapter is used by the evaluation metrics, without
analytic optimization Jacobians.

Storage layout
--------------
``_data = (..., 10) = [w, h, fx, fy, cx, cy, k1, k2, k3, k4]`` — matching the
``gt_params`` order in ScanNet++ meta (``[fx, fy, cx, cy, k1, k2, k3, k4]``)
with the BaseCamera ``[w, h]`` prefix.
"""

from __future__ import annotations

from typing import Tuple

import torch

from ..dependencies import geocalib_dependencies

geocalib_dependencies()

from siclib.geometry.base_camera import BaseCamera
from siclib.geometry.camera import Pinhole
from siclib.utils.tensor import TensorWrapper, autocast


class KannalaBrandtCamera(BaseCamera):
    """Kannala-Brandt / OpenCV fisheye (KB4) camera.

    Layout: ``(..., {w, h, fx, fy, cx, cy, k1, k2, k3, k4})`` = 10 params.

    Invariants (asserted in ``_verify_kb_adapter.py``):
      * ``undistort(distort(p)) == p`` and ``distort(undistort(q)) == q`` to
        ~1e-10 for ``theta`` up to the cutoff.
      * With ``k1..k4 = 0`` this is the *equidistant* fisheye, **not** a
        pinhole (the ``atan`` step stays active) — same caveat as
        ``ThinPrismFisheye.pinhole()``.
      * ``vfov`` computed from these params matches ScanNet++ meta ``vfov``
        exactly (max |diff| = 0.0000° over 348 clips).
    """

    eps = 1e-9
    # Rays at/beyond this angle cannot be represented on the Z=1 plane that
    # `image2world` returns. 89° leaves tan() finite (~57) while still flagging
    # the genuinely unrepresentable region. ScanNet++ peaks at 69.66°.
    theta_cutoff = 1.5533430342749535  # 89 deg in radians
    # Newton iterations for the radial inverse. The polynomial is monotonic and
    # near-linear over our range; 8 is far past convergence (verified: residual
    # hits float64 epsilon by iteration 4 at theta = 70°).
    newton_iters = 8

    @autocast
    def __init__(self, data: torch.Tensor):
        """Camera tensor with shape ``(..., 10)``."""
        assert data.shape[-1] == 10, (
            f"KannalaBrandtCamera expects 10 params "
            f"[w,h,fx,fy,cx,cy,k1,k2,k3,k4], got {data.shape[-1]}"
        )
        # Skip BaseCamera.__init__: its assert caps at 8 params and it pads
        # missing distortion to 8. Go straight to the grandparent so `_data`
        # is stored verbatim. Same approach as ThinPrismFisheye.
        TensorWrapper.__init__(self, data)

    # ── Meta ────────────────────────────────────────────────────────────
    @classmethod
    def name(cls) -> str:
        return "kb"

    @classmethod
    def num_dist_params(cls) -> int:
        return 4

    # ── Distortion param access ─────────────────────────────────────────
    @property
    def dist(self) -> torch.Tensor:
        """(..., 4) ↦ [k1, k2, k3, k4]."""
        return self._data[..., 6:10]

    @property
    def k1(self) -> torch.Tensor:
        return self._data[..., 6]

    @property
    def k2(self) -> torch.Tensor:
        return self._data[..., 7]

    @property
    def k3(self) -> torch.Tensor:
        return self._data[..., 8]

    @property
    def k4(self) -> torch.Tensor:
        return self._data[..., 9]

    def pinhole(self) -> Pinhole:
        """Matching pinhole (drops fisheye warp *and* distortion).

        Returns a ``Pinhole``, not ``KannalaBrandtCamera(k=0)`` — zeroing
        k1..k4 leaves the equidistant ``atan`` step active, which is an
        equidistant fisheye rather than a pinhole.
        """
        return Pinhole(self._data[..., :6])

    # ── Helpers ─────────────────────────────────────────────────────────
    def _k_bcast(self, ndim_target: int):
        """Broadcast k1..k4 from (...,) to align with (..., N) radius tensors."""
        ks = []
        for k in (self.k1, self.k2, self.k3, self.k4):
            ks.append(k.unsqueeze(-1) if k.ndim > 0 else k)
        return ks

    def _theta_d(self, theta: torch.Tensor) -> torch.Tensor:
        """KB radial polynomial: theta * (1 + k1 t^2 + k2 t^4 + k3 t^6 + k4 t^8)."""
        k1, k2, k3, k4 = self._k_bcast(theta.ndim)
        t2 = theta * theta
        t4 = t2 * t2
        t6 = t4 * t2
        t8 = t4 * t4
        return theta * (1.0 + k1 * t2 + k2 * t4 + k3 * t6 + k4 * t8)

    def _d_theta_d(self, theta: torch.Tensor) -> torch.Tensor:
        """d(theta_d)/d(theta) = 1 + 3 k1 t^2 + 5 k2 t^4 + 7 k3 t^6 + 9 k4 t^8."""
        k1, k2, k3, k4 = self._k_bcast(theta.ndim)
        t2 = theta * theta
        t4 = t2 * t2
        t6 = t4 * t2
        t8 = t4 * t4
        return 1.0 + 3.0 * k1 * t2 + 5.0 * k2 * t4 + 7.0 * k3 * t6 + 9.0 * k4 * t8

    # ── Validity ────────────────────────────────────────────────────────
    @autocast
    def check_valid(self, p2d: torch.Tensor) -> torch.Tensor:
        """Pinhole-normalized points whose ray angle is within the cutoff."""
        r = torch.linalg.norm(p2d, dim=-1)
        return torch.atan(r) < self.theta_cutoff

    # ── Forward: pinhole-normalized (X, Y) → KB-normalized (x_d, y_d) ────
    #
    # ⚠️ Deliberately NOT decorated with `@autocast`: its wrapper is declared
    # `def wrap(self, *args)` (siclib/utils/tensor.py:33) with **no `**kwargs`**,
    # so any decorated method blows up on a keyword call. `get_perspective_field`
    # calls `camera.distort(p2d, return_scale=True)` by keyword, which would raise
    # `TypeError: distort() got an unexpected keyword argument 'return_scale'` and
    # silently cost us up_mae/lat_mae. `EUCMCamera.distort` omits the decorator for
    # the same reason; `ThinPrismFisheye.distort` keeps it but never hit this
    # because its `return_scale=True` path just raises.
    def distort(
        self, p2d: torch.Tensor, return_scale: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Equidistant fisheye warp + KB radial polynomial.

            r = |p2d|;  theta = atan(r);  scale = theta_d(theta) / r

        The ``r -> 0`` limit of ``scale`` is 1 (``theta ~ r`` and the polynomial
        tends to 1), handled with a ``where`` rather than a clamp so the
        gradient stays finite at the principal point.

        With ``return_scale=True`` returns ``(scale, None)`` following the
        SimpleRadial/Radial signature — meaningful here because KB *is* a pure
        radial rescale model (unlike ThinPrismFisheye, which raises).
        """
        r = torch.linalg.norm(p2d, dim=-1)                     # (..., N)
        small = r < self.eps
        r_safe = torch.where(small, torch.ones_like(r), r)

        theta = torch.atan(r)
        theta_d = self._theta_d(theta)
        scale = torch.where(small, torch.ones_like(r), theta_d / r_safe)

        valid = theta < self.theta_cutoff
        if return_scale:
            return scale.unsqueeze(-1), None
        return p2d * scale.unsqueeze(-1), valid

    # ── d(scale)/d(p2d) — closed form, needed by get_perspective_field ───
    def J_distort(self, p2d: torch.Tensor, wrt: str = "pts") -> torch.Tensor:
        """Closed-form ``scale2pts`` Jacobian; everything else defers to the base.

        The analytic derivative preserves the input dtype in dense field rendering.

        Derivation
        ----------
        ``scale(r) = theta_d(theta) / r`` with ``theta = atan(r)``, ``r = |p2d|``::

            d(scale)/d(p2d) = scale'(r) · p2d / r
            scale'(r)       = [theta_d'(theta)·r/(1+r^2) - theta_d(theta)] / r^2

        so the offset is ``[theta_d'·r/(1+r^2) - theta_d] · p2d / r^3``.

        The ``r -> 0`` limit is finite. With ``theta = r - r^3/3 + O(r^5)`` and
        ``theta_d = r + (k1 - 1/3)r^3 + O(r^5)`` the bracket is
        ``(2·k1 - 2/3)·r^3``, i.e. the coefficient tends to ``2·k1 - 2/3``
        (and to ``-2/3`` for the plain equidistant fisheye ``k=0``, matching
        ``scale ≈ 1 - r^2/3``). Handled with ``where`` rather than a clamp so the
        principal point stays well defined.

        Verified against the autograd fallback in ``_verify_geocalib_metrics_kb.py``.
        """
        if wrt != "scale2pts":
            return super().J_distort(p2d, wrt)

        r = torch.linalg.norm(p2d, dim=-1)                     # (..., N)
        r2 = r * r
        theta = torch.atan(r)
        td = self._theta_d(theta)
        dtd = self._d_theta_d(theta)

        small = r < self.eps
        r3 = torch.where(small, torch.ones_like(r), r2 * r)
        coef = (dtd * r / (1.0 + r2) - td) / r3

        k1 = self.k1.unsqueeze(-1) if self.k1.ndim > 0 else self.k1
        coef = torch.where(small, (2.0 * k1 - 2.0 / 3.0) + torch.zeros_like(r), coef)
        return coef.unsqueeze(-1) * p2d                        # (..., N, 2)

    # ── Backward: KB-normalized (x_d, y_d) → pinhole-normalized (X, Y) ───
    @autocast
    def undistort(self, p2d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Invert the radial polynomial by Newton, then map back via ``tan``.

        Given ``theta_d = |p2d|`` solve ``poly(theta) = theta_d`` for theta.
        The polynomial is monotonic over the valid range (``d_theta_d > 0``),
        so Newton from ``theta_0 = theta_d`` converges in a handful of steps.
        Then ``scale = tan(theta) / theta_d`` maps back onto the Z=1 plane.

        Points are invalid when the recovered ray reaches ``theta_cutoff`` —
        those rays have no finite representation on Z=1.
        """
        theta_d = torch.linalg.norm(p2d, dim=-1)               # (..., N)
        small = theta_d < self.eps
        theta_d_safe = torch.where(small, torch.ones_like(theta_d), theta_d)

        # Newton on f(theta) = poly(theta) - theta_d.
        theta = theta_d.clone()
        for _ in range(self.newton_iters):
            f = self._theta_d(theta) - theta_d
            df = self._d_theta_d(theta)
            # Guard a vanishing derivative (only reachable with pathological
            # k's outside any real calibration); a zero step is safer than a
            # divide-by-zero blowing up the whole grid.
            df = torch.where(df.abs() < self.eps, torch.ones_like(df), df)
            theta = theta - f / df

        valid = (theta < self.theta_cutoff) & (theta >= 0)
        # Clamp only for the *value* so tan() stays finite; `valid` already
        # marks these points, and callers mask on it.
        theta_c = theta.clamp(min=0.0, max=self.theta_cutoff)
        scale = torch.where(small, torch.ones_like(theta_d),
                            torch.tan(theta_c) / theta_d_safe)
        return p2d * scale.unsqueeze(-1), valid
