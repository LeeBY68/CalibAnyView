"""Transform images and their calibration targets together."""
from typing import Optional, Tuple
import random
import numpy as np
import torch


@torch.no_grad()
def apply_hflip(
    images: torch.Tensor,
    intrinsics: Optional[torch.Tensor] = None,
    up_fields: Optional[torch.Tensor] = None,
    latitude_fields: Optional[torch.Tensor] = None,
    p: float = 0.5,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Flip the image and align intrinsics, perspective fields and gravity with the reflected coordinates."""
    if p <= 0.0 or random.random() >= p:
        return images, intrinsics, up_fields, latitude_fields

    W = images.shape[-1]

    images = torch.flip(images, dims=[-1])

    if intrinsics is not None:
        intrinsics = intrinsics.clone()
        intrinsics[..., 0, 2] = (W - 1) - intrinsics[..., 0, 2]

    if up_fields is not None:
        up_fields = torch.flip(up_fields, dims=[-1]).clone()
        up_fields[:, 0] = -up_fields[:, 0]

    if latitude_fields is not None:
        latitude_fields = torch.flip(latitude_fields, dims=[-1])

    return images, intrinsics, up_fields, latitude_fields


# ============================================================================
#
#
#   H_new, W_new
# ============================================================================
def _shift_from_crop(image_np: np.ndarray, cropy_px: int, cropx_px: int):
    """Positive crop amounts trim the end; negative amounts trim the start and shift the principal point."""
    shift_x = 0
    shift_y = 0
    if cropx_px < 0:
        image_np = image_np[..., -cropx_px:, :] if image_np.ndim == 3 else image_np[..., -cropx_px:]
        shift_x = cropx_px
    elif cropx_px > 0:
        image_np = image_np[..., :-cropx_px, :] if image_np.ndim == 3 else image_np[..., :-cropx_px]
    if cropy_px < 0:
        image_np = image_np[-cropy_px:, ...] if image_np.ndim == 3 else image_np[-cropy_px:]
        shift_y = cropy_px
    elif cropy_px > 0:
        image_np = image_np[:-cropy_px, ...] if image_np.ndim == 3 else image_np[:-cropy_px]
    return image_np, shift_x, shift_y


def apply_im_geom_transform(
    image: np.ndarray,
    K: np.ndarray,
    H: int,
    W: int,
    cfg: Optional[dict] = None,
    rng: Optional[np.random.Generator] = None,
    output_size: Optional[Tuple[int, int]] = None,
) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """Crop around the principal point and optionally resize, transforming the associated fields and intrinsics."""
    if cfg is None or cfg.get("edit_prob", 1.0) <= 0.0:
        return image, K, H, W
    if rng is None:
        rng = np.random.default_rng()

    if rng.random() >= cfg.get("edit_prob", 1.0):
        return image, K, H, W

    crop_max = float(cfg.get("crop", 0.0))
    change_pixel_ar = bool(cfg.get("change_pixel_ar", False))

    K_new = K.copy()
    img_new = image
    H_new, W_new = H, W

    if crop_max > 0.0:
        cf_x = rng.uniform(-crop_max, crop_max)
        cf_y = rng.uniform(-crop_max, crop_max)
        cropx_px = int(cf_x * W_new)
        cropy_px = int(cf_y * H_new)
        img_new, shift_x, shift_y = _shift_from_crop(img_new, cropy_px, cropx_px)
        K_new[0, 2] += shift_x
        K_new[1, 2] += shift_y
        H_new, W_new = img_new.shape[:2]

    # ---- 2) Resize back to output_size ----
    if output_size is not None:
        H_target, W_target = int(output_size[0]), int(output_size[1])
        if (H_target, W_target) != (H_new, W_new) and H_target > 0 and W_target > 0:
            try:
                import cv2
                interp = cv2.INTER_LINEAR
                img_resized = cv2.resize(img_new, (W_target, H_target), interpolation=interp)
            except ImportError:
                return img_new, K_new, H_new, W_new
            sx = W_target / W_new
            sy = H_target / H_new
            if change_pixel_ar:
                K_new[0, 0] *= sx
                K_new[1, 1] *= sy
            else:
                K_new[0, 0] *= sx
                K_new[1, 1] *= sy
            K_new[0, 2] *= sx
            K_new[1, 2] *= sy
            img_new = img_resized
            H_new, W_new = H_target, W_target

    return img_new, K_new, H_new, W_new
