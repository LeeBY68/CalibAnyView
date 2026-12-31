"""Various metrics for evaluating predictions."""

import logging

import torch
from torch.nn import functional as F

from siclib.geometry.base_camera import BaseCamera
from siclib.geometry.gravity import Gravity
from siclib.utils.conversions import rad2deg

logger = logging.getLogger(__name__)


def pitch_error(pred_gravity: Gravity, target_gravity: Gravity) -> torch.Tensor:
    """Computes the pitch error between two gravities.

    Args:
        pred_gravity (Gravity): Predicted camera.
        target_gravity (Gravity): Ground truth camera.

    Returns:
        torch.Tensor: Pitch error in degrees.
    """
    return rad2deg(torch.abs(pred_gravity.pitch - target_gravity.pitch))


def roll_error(pred_gravity: Gravity, target_gravity: Gravity) -> torch.Tensor:
    """Computes the roll error between two gravities.

    Args:
        pred_gravity (Gravity): Predicted Gravity.
        target_gravity (Gravity): Ground truth Gravity.

    Returns:
        torch.Tensor: Roll error in degrees.
    """
    return rad2deg(torch.abs(pred_gravity.roll - target_gravity.roll))


def gravity_error(pred_gravity: Gravity, target_gravity: Gravity) -> torch.Tensor:
    """Computes the gravity error between two gravities.

    Args:
        pred_gravity (Gravity): Predicted Gravity.
        target_gravity (Gravity): Ground truth Gravity.

    Returns:
        torch.Tensor: Gravity error in degrees.
    """
    assert (
        pred_gravity.vec3d.shape == target_gravity.vec3d.shape
    ), f"{pred_gravity.vec3d.shape} != {target_gravity.vec3d.shape}"
    assert pred_gravity.vec3d.ndim == 2, f"{pred_gravity.vec3d.ndim} != 2"
    assert pred_gravity.vec3d.shape[1] == 3, f"{pred_gravity.vec3d.shape[1]} != 3"

    cossim = F.cosine_similarity(pred_gravity.vec3d, target_gravity.vec3d, dim=-1).clamp(-1, 1)
    return rad2deg(torch.acos(cossim))


def vfov_error(pred_cam: BaseCamera, target_cam: BaseCamera) -> torch.Tensor:
    """Computes the vertical field of view error between two cameras.

    Args:
        pred_cam (Camera): Predicted camera.
        target_cam (Camera): Ground truth camera.

    Returns:
        torch.Tensor: Vertical field of view error in degrees.
    """
    return rad2deg(torch.abs(pred_cam.vfov - target_cam.vfov))


def hfov_error(pred_cam: BaseCamera, target_cam: BaseCamera) -> torch.Tensor:
    """Computes the horizontal field of view error between two cameras.

    Args:
        pred_cam (Camera): Predicted camera.
        target_cam (Camera): Ground truth camera.

    Returns:
        torch.Tensor: Horizontal field of view error in degrees.
    """
    return rad2deg(torch.abs(pred_cam.hfov - target_cam.hfov))


def angular_error(pred_cam: BaseCamera, target_cam: BaseCamera, N: int = 40) -> torch.Tensor:
    """Computes the angular error between two cameras following AnyCalib's logic.
    Calculates the angle between rays unprojected from a grid of pixels.

    Args:
        pred_cam (Camera): Predicted camera.
        target_cam (Camera): Ground truth camera.
        N (int, optional): Number of points in the grid (N x N). Defaults to 40.

    Returns:
        torch.Tensor: Angular error in degrees (mean over the grid).
    """
    H, W = target_cam.size.unbind(-1)
    h, w = H.max().item(), W.max().item()

    # Create a grid of points
    x = torch.linspace(0, w - 1, N, device=target_cam.device)
    y = torch.linspace(0, h - 1, N, device=target_cam.device)
    x, y = torch.meshgrid(x, y, indexing="xy")
    xy = torch.stack((x, y), dim=-1).reshape(-1, 2)

    # Unproject to unit sphere
    # xy is (N*N, 2)
    rays_gt, valid_gt = target_cam.image2world(xy)
    rays_pred, valid_pred = pred_cam.image2world(xy)
    
    # Aggressively squeeze and reshape to ensure 1D/2D
    rays_gt = rays_gt.squeeze().reshape(-1, 3)
    rays_pred = rays_pred.squeeze().reshape(-1, 3)
    valid_gt = valid_gt.squeeze().reshape(-1) if valid_gt is not None else None
    valid_pred = valid_pred.squeeze().reshape(-1) if valid_pred is not None else None

    # Normalize to unit vectors
    rays_gt = F.normalize(rays_gt, dim=-1)
    rays_pred = F.normalize(rays_pred, dim=-1)

    # Geodesic distance (angle)
    chordal_dist = torch.linalg.norm(rays_gt - rays_pred, dim=-1)
    eps = torch.finfo(chordal_dist.dtype).eps
    geodesic_dist = 2 * torch.asin((0.5 * chordal_dist).clamp(0, 1 - eps))
    
    ang_err = rad2deg(geodesic_dist) # (N*N,)
    
    # Handle validity
    if valid_gt is None:
        valid_gt = torch.ones_like(ang_err, dtype=torch.bool)
    if valid_pred is None:
        valid_pred = torch.ones_like(ang_err, dtype=torch.bool)
    
    valid = valid_gt & valid_pred
    return ang_err[valid]


def dist_error(pred_cam: BaseCamera, target_cam: BaseCamera) -> torch.Tensor:
    """Computes the distortion parameter error between two cameras.

    Returns zero if the cameras do not have distortion parameters.

    Args:
        pred_cam (Camera): Predicted camera.
        target_cam (Camera): Ground truth camera.

    Returns:
        torch.Tensor: distortion error.
    """
    if hasattr(pred_cam, "dist") and hasattr(target_cam, "dist"):
        return torch.abs(pred_cam.dist[..., 0] - target_cam.dist[..., 0])

    logger.debug(
        f"Predicted / target camera doesn't have distortion parameters: {pred_cam}/{target_cam}"
    )
    return pred_cam.new_zeros(pred_cam.f.shape[0])


def latitude_error(predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Computes the latitude error between two tensors.

    Args:
        predictions (torch.Tensor): Predicted latitude field of shape (B, 1, H, W).
        targets (torch.Tensor): Ground truth latitude field of shape (B, 1, H, W).

    Returns:
        torch.Tensor: Latitude error in degrees of shape (B, H, W).
    """
    return rad2deg(torch.abs(predictions - targets)).squeeze(1)


def up_error(predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Computes the up error between two tensors.

    Args:
        predictions (torch.Tensor): Predicted up field of shape (B, 2, H, W).
        targets (torch.Tensor): Ground truth up field of shape (B, 2, H, W).

    Returns:
        torch.Tensor: Up error in degrees of shape (B, H, W).
    """
    assert predictions.shape == targets.shape, f"{predictions.shape} != {targets.shape}"
    assert predictions.ndim == 4, f"{predictions.ndim} != 4"
    assert predictions.shape[1] == 2, f"{predictions.shape[1]} != 2"

    angle = F.cosine_similarity(predictions, targets, dim=1).clamp(-1, 1)
    return rad2deg(torch.acos(angle))


def __getattr__(name):
    if name in {"agnostic_vfov", "agnostic_vfov_error", "_full_pixel_grid",
                "agnostic_reproj_error", "agnostic_angular_error", "_combine_valid"}:
        try:
            from calibanyview.evaluation import metrics
        except ModuleNotFoundError as exc:
            if exc.name != "calibanyview":
                raise
            from src.calibanyview.evaluation import metrics
        return getattr(metrics, name)
    raise AttributeError(name)
