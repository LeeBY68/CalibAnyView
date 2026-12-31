import inspect
import numpy as np
import torch
import random
from math import sqrt
from typing import Optional, Dict
from torchvision import transforms


# ============================================================================
# ============================================================================
#
# ============================================================================
#
# ============================================================================


# ============================================================================
#
#   A.ImageCompression(quality_lower, quality_upper, ...)
#   A.GaussNoise(var_limit, mean, ...)
#   A.AdvancedBlur(..., sigmaX_limit, sigmaY_limit, ...)
#   A.Downscale(scale_min, scale_max, interpolation=dict(...), ...)
#
#   A.ImageCompression(quality_range=(l, u), ...)
#   A.Downscale(scale_range=(min, max), interpolation_pair=dict(...), ...)
#
# ============================================================================
def _make_image_compression(quality_lower, quality_upper, p, A):
    params = inspect.signature(A.ImageCompression.__init__).parameters
    if "quality_range" in params:
        return A.ImageCompression(quality_range=(quality_lower, quality_upper), p=p)
    return A.ImageCompression(quality_lower=quality_lower, quality_upper=quality_upper, p=p)


def _make_gauss_noise(var_lower, var_upper, mean, per_channel, p, A):
    params = inspect.signature(A.GaussNoise.__init__).parameters
    if "std_range" in params:
        return A.GaussNoise(
            std_range=(sqrt(var_lower) / 255.0, sqrt(var_upper) / 255.0),
            mean_range=(mean / 255.0, mean / 255.0),
            per_channel=per_channel, p=p,
        )
    return A.GaussNoise(var_limit=(var_lower, var_upper), mean=mean,
                        per_channel=per_channel, p=p)


def _make_advanced_blur(blur_limit, sigma_x, sigma_y, rotate_limit,
                        beta_limit, noise_limit, p, A):
    params = inspect.signature(A.AdvancedBlur.__init__).parameters
    if "sigma_x_limit" in params:
        return A.AdvancedBlur(
            blur_limit=blur_limit, sigma_x_limit=sigma_x, sigma_y_limit=sigma_y,
            rotate_limit=rotate_limit, beta_limit=beta_limit,
            noise_limit=noise_limit, p=p,
        )
    return A.AdvancedBlur(
        blur_limit=blur_limit, sigmaX_limit=sigma_x, sigmaY_limit=sigma_y,
        rotate_limit=rotate_limit, beta_limit=beta_limit,
        noise_limit=noise_limit, p=p,
    )


def _make_downscale(scale_min, scale_max, downscale_interp, upscale_interp, p, A):
    params = inspect.signature(A.Downscale.__init__).parameters
    if "scale_range" in params:
        return A.Downscale(
            scale_range=(scale_min, scale_max),
            interpolation_pair=dict(downscale=downscale_interp, upscale=upscale_interp),
            p=p,
        )
    return A.Downscale(
        scale_min=scale_min, scale_max=scale_max,
        interpolation=dict(downscale=downscale_interp, upscale=upscale_interp),
        p=p,
    )


# ============================================================================
#
#      OneOrOther / OneOf(4 Downscale) / ImageCompression / per-op p gate
# ============================================================================
def _apply_shared_aug_to_batch(replay_aug, img_4d):
    """
    Apply the SAME sampled aug params to all S frames of a batched input.

    Args:
        replay_aug: an A.ReplayCompose instance
        img_4d: (S, C, H, W) float tensor in [0, 1]

    Returns:
        (S, C, H, W) tensor with all frames augmented by identical params
        (params sampled once on frame 0, replayed to the rest).
    """
    import albumentations as A
    device = img_4d.device
    first_np = (img_4d[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    replay_data = replay_aug(image=first_np)
    replay_dict = replay_data["replay"]
    outs = [replay_data["image"]]
    for i in range(1, img_4d.shape[0]):
        other_np = (img_4d[i].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        other_out = A.ReplayCompose.replay(replay_dict, image=other_np)["image"]
        outs.append(other_out)
    return torch.stack([
        torch.from_numpy(o).to(device).permute(2, 0, 1).float() / 255.0
        for o in outs
    ])


class GeocalibBlur(torch.nn.Module):
    """Apply GeoCalib-style blur and sharpening with Albumentations."""
    def __init__(self, p=0.5, version="v2", batch_consistent=True):
        super().__init__()
        self.p = p
        self.version = version
        self.batch_consistent = batch_consistent
        try:
            import albumentations as A
            _Compose = A.ReplayCompose if batch_consistent else A.Compose
            _make_blur = lambda: _make_advanced_blur(
                blur_limit=(3, 7),
                sigma_x=(0.2, 1.0),
                sigma_y=(0.2, 1.0),
                rotate_limit=(-90, 90),
                beta_limit=(0.5, 8.0),
                noise_limit=(0.9, 1.1),
                p=1.0, A=A,
            )
            _sharpen_kw = dict(p=0.5, alpha=(0.2, 0.5), lightness=(0.5, 1.0))
            _make_sharpen = lambda: A.Sharpen(**_sharpen_kw)
            if version == "v1":
                self.aug = _Compose([
                    _make_blur(),
                    _make_sharpen(),
                ])
            else:  # v2, v3
                self.aug = _Compose([
                    A.OneOrOther(
                        first=A.Compose([_make_blur(), _make_sharpen()]),
                        second=A.Compose([_make_sharpen(), _make_blur()]),
                    ),
                ])
        except ImportError:
            self.aug = None

    def forward(self, img):
        if random.random() > self.p:
            return img

        is_batch = img.ndim == 4
        if is_batch:
            if self.batch_consistent and self.aug is not None:
                return _apply_shared_aug_to_batch(self.aug, img)
            return torch.stack([self.forward(i) for i in img])

        if self.aug is not None:
            device = img.device
            img_np = (img.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            img_aug = self.aug(image=img_np)["image"]
            return torch.from_numpy(img_aug).to(device).permute(2, 0, 1).float() / 255.0
        else:
            return transforms.GaussianBlur(5, sigma=(0.1, 1.0))(img)


class GeocalibColor(torch.nn.Module):
    """
    Wraps GeoCalib-style Color augmentations using Albumentations.
    v1: Gamma + ToneCurve
    v2/v3: + RandomBrightnessContrast + ToSepia (align GeoCalib color_transforms)
    """
    def __init__(self, p=1.0, version="v2", batch_consistent=True):
        super().__init__()
        self.p = p
        self.version = version
        self.batch_consistent = batch_consistent
        try:
            import albumentations as A
            _Compose = A.ReplayCompose if batch_consistent else A.Compose
            ops = [
                A.RandomGamma(gamma_limit=(80, 180), p=0.8),
                A.RandomToneCurve(scale=0.1, p=0.5),
            ]
            if version != "v1":
                ops += [
                    A.RandomBrightnessContrast(p=0.5),
                    A.ToSepia(p=0.1),
                ]
            self.aug = _Compose(ops)
        except ImportError:
            self.aug = None

    def forward(self, img):
        if random.random() > self.p:
            return img

        is_batch = img.ndim == 4
        if is_batch:
            if self.batch_consistent and self.aug is not None:
                return _apply_shared_aug_to_batch(self.aug, img)
            return torch.stack([self.forward(i) for i in img])

        if self.aug is not None:
            device = img.device
            img_np = (img.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            img_aug = self.aug(image=img_np)["image"]
            return torch.from_numpy(img_aug).to(device).permute(2, 0, 1).float() / 255.0
        else:
            return img


class GeocalibNoise(torch.nn.Module):
    """Apply GeoCalib-style noise with the selected augmentation recipe."""
    def __init__(self, p=1.0, version="v2", batch_consistent=True):
        super().__init__()
        self.p = p
        self.version = version
        self.batch_consistent = batch_consistent
        try:
            import albumentations as A
            _Compose = A.ReplayCompose if batch_consistent else A.Compose
            if version == "v1":
                comp = _make_image_compression(30, 100, p=0.5, A=A)
            elif version == "v2":
                comp = _make_image_compression(30, 100, p=0.75, A=A)
            else:  # v3
                comp = _make_image_compression(20, 100, p=1.0, A=A)
            self.aug = _Compose([
                _make_gauss_noise(5.0, 112.0, mean=0, per_channel=True, p=0.75, A=A),
                A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5), p=0.5),
                comp,
            ])
        except ImportError:
            self.aug = None

    def forward(self, img):
        if random.random() > self.p:
            return img

        is_batch = img.ndim == 4
        if is_batch:
            if self.batch_consistent and self.aug is not None:
                return _apply_shared_aug_to_batch(self.aug, img)
            return torch.stack([self.forward(i) for i in img])

        if self.aug is not None:
            device = img.device
            img_np = (img.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            img_aug = self.aug(image=img_np)["image"]
            return torch.from_numpy(img_aug).to(device).permute(2, 0, 1).float() / 255.0
        else:
            return img


class GeocalibDownscale(torch.nn.Module):
    """Apply GeoCalib-style downscaling with Albumentations."""
    def __init__(self, p=1.0, batch_consistent=True):
        super().__init__()
        self.p = p
        self.batch_consistent = batch_consistent
        try:
            import albumentations as A
            import cv2
            _oneof = A.OneOf([
                _make_downscale(
                    scale_min=0.5, scale_max=0.99,
                    downscale_interp=down, upscale_interp=up, p=1.0, A=A,
                )
                for down, up in [
                    (cv2.INTER_AREA, cv2.INTER_LINEAR),
                    (cv2.INTER_LINEAR, cv2.INTER_CUBIC),
                    (cv2.INTER_CUBIC, cv2.INTER_LINEAR),
                    (cv2.INTER_LINEAR, cv2.INTER_AREA),
                ]
            ], p=1.0)
            if batch_consistent:
                self.aug = A.ReplayCompose([_oneof])
            else:
                self.aug = _oneof
        except ImportError:
            self.aug = None

    def forward(self, img):
        if random.random() > self.p:
            return img

        is_batch = img.ndim == 4
        if is_batch:
            if self.batch_consistent and self.aug is not None:
                return _apply_shared_aug_to_batch(self.aug, img)
            return torch.stack([self.forward(i) for i in img])

        if self.aug is not None:
            device = img.device
            img_np = (img.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            img_aug = self.aug(image=img_np)["image"]
            return torch.from_numpy(img_aug).to(device).permute(2, 0, 1).float() / 255.0
        else:
            return img


_VERSION_PROBS = {
    "v1": dict(blur_ext_p=0.1, downscale_ext_p=0.5, gray_p=0.05),
    "v2": dict(blur_ext_p=0.3, downscale_ext_p=0.75, gray_p=0.10),
    "v3": dict(blur_ext_p=1.0, downscale_ext_p=1.0, gray_p=0.10),
}


def get_image_augmentation(
    color_jitter: Optional[Dict[str, float]] = None,
    gray_scale: bool = True,
    gau_blur: bool = False,
    geocalib_blur: bool = False,
    geocalib_color: bool = False,
    geocalib_noise: bool = False,
    geocalib_downscale: bool = False,
    aug_version: str = "v2",
    batch_consistent: bool = True,
) -> Optional[transforms.Compose]:
    """Compose photometric augmentations from the configured recipe."""
    if aug_version not in _VERSION_PROBS:
        raise ValueError(f"aug_version must be one of {list(_VERSION_PROBS)}, got {aug_version!r}")
    probs = _VERSION_PROBS[aug_version]

    transform_list = []

    # 1. Geocalib Color (Advanced Gamma/Tone [+ BC/Sepia if v2/v3])
    if geocalib_color:
        transform_list.append(GeocalibColor(p=1.0, version=aug_version,
                                            batch_consistent=batch_consistent))

    # 2. Geocalib Noise (Advanced sensor noise + JPEG)
    if geocalib_noise:
        transform_list.append(GeocalibNoise(p=1.0, version=aug_version,
                                            batch_consistent=batch_consistent))

    # 3. Geocalib Downscale (Resizing artifacts)
    if geocalib_downscale:
        transform_list.append(GeocalibDownscale(p=probs["downscale_ext_p"],
                                                batch_consistent=batch_consistent))

    default_jitter = {
        "brightness": 0.5,
        "contrast": 0.5,
        "saturation": 0.5,
        "hue": 0.1,
        "p": 0.9
    }
    if color_jitter is not None:
        effective_jitter = {**default_jitter, **color_jitter}
    else:
        effective_jitter = default_jitter
    transform_list.append(
        transforms.RandomApply(
            [
                transforms.ColorJitter(
                    brightness=effective_jitter["brightness"],
                    contrast=effective_jitter["contrast"],
                    saturation=effective_jitter["saturation"],
                    hue=effective_jitter["hue"],
                )
            ],
            p=effective_jitter["p"],
        )
    )

    if gray_scale:
        transform_list.append(transforms.RandomGrayscale(p=probs["gray_p"]))

    if geocalib_blur:
        transform_list.append(GeocalibBlur(p=probs["blur_ext_p"], version=aug_version,
                                           batch_consistent=batch_consistent))

    if gau_blur and not geocalib_blur:
        transform_list.append(
            transforms.RandomApply(
                [transforms.GaussianBlur(5, sigma=(0.1, 1.0))], p=0.05
            )
        )

    return transforms.Compose(transform_list) if transform_list else None
