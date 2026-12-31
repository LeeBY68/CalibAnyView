"""Convert baseline intrinsics to the camera types used by the shared metrics."""

import os
import sys

import torch

from ..dependencies import geocalib_dependencies

geocalib_dependencies()

from geocalib.camera import SimpleRadial            # noqa: E402
from ..geometry.eucm_geocalib_adapter import EUCMCamera   # noqa: E402
from ..geometry.kb_geocalib_adapter import KannalaBrandtCamera  # noqa: E402


def build_droidcalib_pred_cam(intr_orig, dc_camera_model, orig_w, orig_h, device):
    """Convert original-image DroidCalib intrinsics to a camera. Mei is converted to EUCM with beta equal to one."""
    v = [float(x) for x in intr_orig]
    fx, fy, cx, cy = v[0], v[1], v[2], v[3]
    if dc_camera_model == "mei":
        xi = v[4]
        if abs(1.0 + xi) < 1e-6:
            return None, xi, float("nan")
        alpha = xi / (1.0 + xi)
        cam = EUCMCamera(torch.tensor(
            [float(orig_w), float(orig_h), fx / (1.0 + xi), fy / (1.0 + xi),
             cx, cy, alpha, 1.0],
            dtype=torch.float64, device=device))
        return cam, xi, alpha
    cam = SimpleRadial(torch.tensor(
        [[float(orig_w), float(orig_h), fx, fy, cx, cy, 0.0]],
        dtype=torch.float32, device=device))
    return cam, float("nan"), float("nan")


# ─────────────────────────────────────────────────────────────────────────────
# AnyCalib
# ─────────────────────────────────────────────────────────────────────────────

def build_anycalib_pred_cam(intrinsics, cam_id, orig_w, orig_h, device):
    """Convert AnyCalib intrinsics to a camera without rescaling its original-image coordinates."""
    v = [float(x) for x in torch.as_tensor(intrinsics).reshape(-1).tolist()]
    name, _, spec = cam_id.partition(":")
    simple = name.startswith("simple_")
    base = name[len("simple_"):] if simple else name

    if simple:
        if len(v) < 3:
            return None
        fx = fy = v[0]
        cx, cy = v[1], v[2]
        dist = v[3:]
    else:
        if len(v) < 4:
            return None
        fx, fy, cx, cy = v[0], v[1], v[2], v[3]
        dist = v[4:]

    W, H = float(orig_w), float(orig_h)

    if base == "pinhole":
        return SimpleRadial(torch.tensor(
            [[W, H, fx, fy, cx, cy, 0.0]], dtype=torch.float64, device=device))

    if base == "radial":
        if len(dist) != 1:
            return None
        return SimpleRadial(torch.tensor(
            [[W, H, fx, fy, cx, cy, dist[0]]], dtype=torch.float64, device=device))

    if base == "eucm":
        if len(dist) != 2:
            return None
        alpha, beta = dist[0], dist[1]
        return EUCMCamera(torch.tensor(
            [W, H, fx, fy, cx, cy, alpha, beta],
            dtype=torch.float64, device=device))

    if base == "ucm":
        if len(dist) != 1:
            return None
        xi = dist[0]
        if abs(1.0 + xi) < 1e-6:
            return None
        return EUCMCamera(torch.tensor(
            [W, H, fx / (1.0 + xi), fy / (1.0 + xi), cx, cy, xi / (1.0 + xi), 1.0],
            dtype=torch.float64, device=device))

    if base == "kb":
        if not (1 <= len(dist) <= 4):
            return None
        k = list(dist) + [0.0] * (4 - len(dist))
        return KannalaBrandtCamera(torch.tensor(
            [W, H, fx, fy, cx, cy, k[0], k[1], k[2], k[3]],
            dtype=torch.float64, device=device))

    return None


AC_SUPPORTED_CAM_BASES = ("pinhole", "radial", "eucm", "ucm", "kb")
