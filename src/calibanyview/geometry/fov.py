"""Field of view from camera boundary rays."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from siclib.geometry.base_camera import BaseCamera


def agnostic_vfov(cam: BaseCamera) -> torch.Tensor:
    """Model-agnostic vertical FoV (radians) via boundary-ray unprojection.

    Unprojects the top/bottom border pixels at the principal-point column
    (cx, 0) and (cx, H), then sums the angles between each ray and the optical
    axis [0,0,1]. Distortion-aware: changes with k1 / alpha,beta, unlike the
    focal2fov-based BaseCamera.vfov. Mirrors AnyCalib get_vfov.
    """
    cx = cam.c[..., 0]
    h = cam.size[..., 1]
    pts = cam._data.new_zeros((*cam._data.shape[:-1], 2, 2))
    pts[..., 0] = cx.unsqueeze(-1)
    pts[..., 1, 1] = h
    rays, _ = cam.image2world(pts)  # (..., 2, 3) on z=1 plane
    rays = F.normalize(rays, dim=-1)
    ang = torch.acos(rays[..., 2].clamp(-1, 1))  # (..., 2)
    return ang.sum(dim=-1)
