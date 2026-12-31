"""Image preprocessing utilities."""

import collections.abc as collections
from pathlib import Path
from typing import Optional, Tuple

import cv2
import kornia
import numpy as np
import torch
import torchvision
from omegaconf import OmegaConf
from PIL import Image

from siclib.utils.tensor import fit_features_to_multiple

# mypy: ignore-errors


class ImagePreprocessor:
    """Preprocess images for calibration."""

    default_conf = {
        "resize": 320,  # target edge length, None for no resizing
        "edge_divisible_by": None,
        "side": "short",
        "interpolation": "bilinear",
        "align_corners": None,
        "antialias": True,
        "square_crop": False,
        "add_padding_mask": False,
        "resize_backend": "kornia",  # torchvision, kornia
        "mode": "geocalib", # mode: 'geocalib' | 'crop_and_resize' | 'crop_square'
    }

    def __init__(self, conf) -> None:
        """Initialize the image preprocessor."""
        super().__init__()
        default_conf = OmegaConf.create(self.default_conf)
        OmegaConf.set_struct(default_conf, True)
        self.conf = OmegaConf.merge(default_conf, conf)

    def __call__(self, img: torch.Tensor, interpolation: Optional[str] = None) -> dict:
        """Resize and preprocess an image, return image and resize scale."""
        if self.conf.get("mode") == "crop_and_resize":
            return self.crop_and_resize_process(img, interpolation)
        if self.conf.get("mode") == "crop_square":
            return self.crop_square_process(img, interpolation)
        if self.conf.get("mode") == "pad_square":
            return self.pad_square_process(img, interpolation)


        h, w = img.shape[-2:]
        size = h, w

        if self.conf.square_crop:
            min_size = min(h, w)
            offset = (h - min_size) // 2, (w - min_size) // 2
            img = img[:, offset[0] : offset[0] + min_size, offset[1] : offset[1] + min_size]
            size = img.shape[-2:]

        if self.conf.resize is not None:
            if interpolation is None:
                interpolation = self.conf.interpolation
            size = self.get_new_image_size(h, w)
            img = self.resize(img, size, interpolation)

        scale = torch.Tensor([img.shape[-1] / w, img.shape[-2] / h]).to(img)
        T = np.diag([scale[0].cpu(), scale[1].cpu(), 1])

        data = {
            "scales": scale,
            "image_size": np.array(size[::-1]),
            "transform": T,
            "original_image_size": np.array([w, h]),
            "mode": "geocalib",
        }

        if self.conf.edge_divisible_by is not None:
            # crop to make the edge divisible by a number
            w_, h_ = img.shape[-1], img.shape[-2]
            img, _ = fit_features_to_multiple(img, self.conf.edge_divisible_by, crop=True)
            crop_pad = torch.Tensor([img.shape[-1] - w_, img.shape[-2] - h_]).to(img)
            data["crop_pad"] = crop_pad
            data["image_size"] = np.array([img.shape[-1], img.shape[-2]])

        data["image"] = img
        return data

    def crop_square_process(self, img: torch.Tensor, interpolation: Optional[str] = None) -> dict:
        """
        VGGT native crop preprocessing (mirrors load_and_preprocess_images(paths, mode="crop")):
          1. Resize so width=518, height proportional and divisible by 14.
          2. If new height > 518, center-crop height to 518.

        We use F.interpolate(bilinear) here for the tensor pipeline; the actual model forward
        will re-read images via VGGT's official PIL BICUBIC loader. The pixel values may differ
        slightly, but the geometric metadata (scales, crop_pad) we write to `data` exactly
        match the conceptual transformation so `undo_crop_and_resize` recovers original-image
        intrinsics correctly.
        """
        ho, wo = img.shape[-2:]
        div = self.conf.edge_divisible_by or 14
        target_width = 518

        new_height = max(int(round((ho / wo * target_width) / div) * div), div)

        img = torch.nn.functional.interpolate(
            img.unsqueeze(0), size=(new_height, target_width),
            mode="bilinear", align_corners=False,
        ).squeeze(0)

        scale_x = target_width / wo
        scale_y = new_height / ho

        # GeoCalib crop convention: crop(pad) sets H_new = H + pad, cy_new = cy + pad/2.
        # To later expand H back from 518 to new_height and shift cy back by start_y,
        # we store crop_pad_y = -2 * start_y (negative -> remove pixels here, +2*start_y
        # added back when undo_crop_and_resize calls crop(-crop_pad)).
        crop_pad_y = 0.0
        if new_height > target_width:
            start_y = (new_height - target_width) // 2
            img = img[..., start_y : start_y + target_width, :]
            new_height = target_width
            crop_pad_y = -2.0 * start_y

        H_net, W_net = img.shape[-2], img.shape[-1]

        scales = torch.tensor([scale_x, scale_y], device=img.device)
        crop_pad = torch.tensor([0.0, crop_pad_y], device=img.device)

        data = {
            "image": img,
            "scales": scales,
            "crop_pad": crop_pad,
            "image_size": np.array([W_net, H_net]),
            "original_image_size": np.array([wo, ho]),
            "transform": np.diag([scale_x, scale_y, 1]),
            "mode": "crop_square",
        }
        return data

    def pad_square_process(self, img: torch.Tensor, interpolation: Optional[str] = None) -> dict:
        """
        G3T native pad-to-square preprocessing (mirrors
        load_and_preprocess_images_square from g3t/vggt/utils/load_fn.py):
          1. Pad shorter dimension symmetrically with black (value=0) so image
             becomes (max_dim, max_dim) where max_dim = max(H_orig, W_orig).
          2. Isotropic resize (max_dim, max_dim) -> (518, 518).

        Geometry captured in metadata for GT camera transform + undo_scale_crop:
          - scales    = (518/max_dim, 518/max_dim) isotropic
          - crop_pad  = (+2 * pad_left_after_scale, +2 * pad_top_after_scale)

        Sign convention: crop_pad is POSITIVE here (mirror of crop_square_process
        which uses negative). GeoCalib's base_camera.crop(pad) treats:
            crop(+pad) = expand H,W by pad (make more room)
            crop(-pad) = shrink H,W by pad (remove pixels)
        undo_scale_crop calls self.crop(-crop_pad) + self.scale(1/scales).
        With positive crop_pad here, undo = crop(-2*pad_after_scale) = shrink
        (remove the padded black regions) + scale(max_dim/518) = recover original
        intrinsics. Mathematically pad == negative crop, so the same
        base_camera.crop(...) primitive handles both without any switching logic.
        """
        ho, wo = img.shape[-2:]
        target = 518

        max_dim = max(ho, wo)
        pad_top    = (max_dim - ho) // 2
        pad_bottom = max_dim - ho - pad_top
        pad_left   = (max_dim - wo) // 2
        pad_right  = max_dim - wo - pad_left

        # step 1: symmetric black-pad to (max_dim, max_dim)
        img = torch.nn.functional.pad(
            img.unsqueeze(0),
            (pad_left, pad_right, pad_top, pad_bottom),
            mode="constant", value=0.0,
        ).squeeze(0)

        # step 2: isotropic resize (max_dim, max_dim) -> (target, target)
        img = torch.nn.functional.interpolate(
            img.unsqueeze(0), size=(target, target),
            mode="bilinear", align_corners=False,
        ).squeeze(0)

        scale = target / max_dim   # isotropic
        scales = torch.tensor([scale, scale], device=img.device)

        # positive crop_pad = pixels ADDED via padding (mirror of crop_square's negative)
        crop_pad_x = 2.0 * pad_left * scale
        crop_pad_y = 2.0 * pad_top  * scale
        crop_pad = torch.tensor([crop_pad_x, crop_pad_y], device=img.device)

        data = {
            "image": img,
            "scales": scales,
            "crop_pad": crop_pad,
            "image_size": np.array([target, target]),
            "original_image_size": np.array([wo, ho]),
            "transform": np.diag([scale, scale, 1]),
            "mode": "pad_square",
        }
        return data

    def crop_and_resize_process(self, img: torch.Tensor, interpolation: Optional[str] = None) -> dict:
        """
        Crop-and-Resize logic (AnyCalib-style): Center crop to target aspect ratio then resize.
        This provides perfect alignment for dense geometric fields.
        """
        if interpolation is None:
            interpolation = self.conf.interpolation
            
        ho, wo = img.shape[-2:]
        div = self.conf.edge_divisible_by or 14
        target_max_side = self.conf.resize or 518
        
        # 1. Compute target size (multiples of div, e.g., 14)
        if wo > ho:
            tw = target_max_side
            th = int(round((ho / wo * tw) / div) * div)
        else:
            th = target_max_side
            tw = int(round((wo / ho * th) / div) * div)
        
        tw = max(tw, div)
        th = max(th, div)
        target_size = (th, tw)
        
        # 2. crop and resize process
        img_temp = img
        scale_1_xy = torch.ones(2, device=img.device)
        h, w = ho, wo
        
        # Step A: (Optional) Upsample if smaller than target (follow AnyCalib logic)
        if h < th or w < tw:
            scale_1 = max(th / h, tw / w)
            # [Original] 
            img_temp = torch.nn.functional.interpolate(
                img_temp.unsqueeze(0), scale_factor=float(scale_1), mode="bicubic", 
                align_corners=False, antialias=True
            ).squeeze(0).clamp(0, 1)
            
            # mode = "bicubic" if scale_1 >= 1 else "area"
            # img_temp = torch.nn.functional.interpolate(
            #     img_temp.unsqueeze(0), scale_factor=float(scale_1), mode=mode, 
            #     align_corners=False if mode == "bicubic" else None,
            #     antialias=True if mode == "bicubic" else None
            # ).squeeze(0).clamp(0, 1)
            h, w = img_temp.shape[-2:]
            scale_1_xy = torch.tensor([w / wo, h / ho], device=img.device)
            
        # Step B: Center crop to achieve EXACT target aspect ratio
        shift_xy = torch.zeros(2, device=img.device)
        ar_t = tw / th
        if w / h > ar_t:
            # crop width
            crop_w = int(round(w - h * ar_t))
            start_x = crop_w // 2
            img_temp = img_temp[..., start_x : start_x + int(round(h * ar_t))]
            shift_xy[0] = -float(start_x)
        else:
            # crop height
            crop_h = int(round(h - w / ar_t))
            start_y = crop_h // 2
            img_temp = img_temp[..., start_y : start_y + int(round(w / ar_t)), :]
            shift_xy[1] = -float(start_y)
            
        h_cropped, w_cropped = img_temp.shape[-2:]
        
        # Step C: Resize to target resolution
        # [Original]
        img_final = torch.nn.functional.interpolate(
            img_temp.unsqueeze(0), size=target_size, mode="bicubic", 
            align_corners=False, antialias=True
        ).squeeze(0).clamp(0, 1)
        
        # scale_avg = (tw / w_cropped + th / h_cropped) / 2
        # mode = "bicubic" if scale_avg >= 1 else "area"
        # img_final = torch.nn.functional.interpolate(
        #     img_temp.unsqueeze(0), size=target_size, mode=mode, 
        #     align_corners=False if mode == "bicubic" else None,
        #     antialias=True if mode == "bicubic" else None
        # ).squeeze(0).clamp(0, 1)
        scale_2_xy = torch.tensor([tw / w_cropped, th / h_cropped], device=img.device)
        
        # Combined parameters for GeoCalib camera objects
        # c_new = (c_old * scales) + crop_pad / 2
        # AnyCalib logic: new_p = (old_p * scale1 + shift) * scale2
        scales = scale_1_xy * scale_2_xy
        crop_pad = (shift_xy * scale_2_xy) * 2.0
        
        data = {
            "image": img_final,
            "scales": scales,
            "crop_pad": crop_pad,
            "image_size": np.array([tw, th]),
            "original_image_size": np.array([wo, ho]),
            "transform": np.diag([scales[0].cpu(), scales[1].cpu(), 1]),
            "mode": "crop_and_resize",
        }
        return data

    def resize(self, img: torch.Tensor, size: Tuple[int, int], interpolation: str) -> torch.Tensor:
        """Resize an image using the specified backend."""
        if self.conf.resize_backend == "kornia":
            return kornia.geometry.transform.resize(
                img,
                size,
                side=self.conf.side,
                antialias=self.conf.antialias,
                align_corners=self.conf.align_corners,
                interpolation=interpolation,
            )
        elif self.conf.resize_backend == "PIL":
            device = img.device
            imgs = []
            has_batch_dim = img.ndim == 4
            img = img if has_batch_dim else img[None]
            for im in img:
                im = (im.permute(1, 2, 0) * 255).cpu().numpy().astype(np.uint8)
                im = Image.fromarray(im).resize(size[::-1], Image.BILINEAR)
                im = torch.tensor(np.array(im)).permute(2, 0, 1) / 255.0
                imgs.append(im.to(device))
            imgs = torch.stack(imgs)
            return imgs if has_batch_dim else imgs[0]

        elif self.conf.resize_backend == "torchvision":
            return torchvision.transforms.Resize(size, antialias=self.conf.antialias)(img)
        else:
            raise ValueError(f"{self.conf.resize_backend} not implemented.")

    def load_image(self, image_path: Path) -> dict:
        """Load an image from a path and preprocess it."""
        return self(load_image(image_path))

    def get_new_image_size(self, h: int, w: int) -> Tuple[int, int]:
        """Get the new image size after resizing."""
        side = self.conf.side
        if isinstance(self.conf.resize, collections.Iterable):
            assert len(self.conf.resize) == 2
            return tuple(self.conf.resize)
        side_size = self.conf.resize
        aspect_ratio = w / h
        if side not in ("short", "long", "vert", "horz"):
            raise ValueError(
                f"side can be one of 'short', 'long', 'vert', and 'horz'. Got '{side}'"
            )
        return (
            (side_size, int(side_size * aspect_ratio))
            if side == "vert" or (side != "horz" and (side == "short") ^ (aspect_ratio < 1.0))
            else (int(side_size / aspect_ratio), side_size)
        )


def numpy_image_to_torch(image: np.ndarray) -> torch.Tensor:
    """Normalize the image tensor and reorder the dimensions."""
    if image.ndim == 3:
        image = image.transpose((2, 0, 1))  # HxWxC to CxHxW
    elif image.ndim == 2:
        image = image[None]  # add channel axis
    else:
        raise ValueError(f"Not an image: {image.shape}")
    return torch.tensor(image / 255.0, dtype=torch.float)


def torch_image_to_numpy(image: torch.Tensor) -> np.ndarray:
    """Normalize and reorder the dimensions of an image tensor."""
    if image.ndim == 3:
        image = image.permute((1, 2, 0))  # CxHxW to HxWxC
    elif image.ndim == 2:
        image = image[None]  # add channel axis
    else:
        raise ValueError(f"Not an image: {image.shape}")
    return (image.cpu().detach().numpy() * 255).astype(np.uint8)


def read_image(path: Path, grayscale: bool = False) -> np.ndarray:
    """Read an image from path as RGB or grayscale."""
    if not Path(path).exists():
        raise FileNotFoundError(f"No image at path {path}.")
    mode = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    image = cv2.imread(str(path), mode)
    if image is None:
        raise IOError(f"Could not read image at {path}.")
    if not grayscale:
        image = image[..., ::-1]
    return image


def write_image(img: torch.Tensor, path: Path):
    """Write an image tensor to a file."""
    img = torch_image_to_numpy(img) if isinstance(img, torch.Tensor) else img
    cv2.imwrite(str(path), img[..., ::-1])


def load_image(path: Path, grayscale: bool = False, return_tensor: bool = True) -> torch.Tensor:
    """Load an image from a path and return as a tensor."""
    image = read_image(path, grayscale=grayscale)
    if return_tensor:
        return numpy_image_to_torch(image)

    assert image.ndim in [2, 3], f"Not an image: {image.shape}"
    image = image[None] if image.ndim == 2 else image
    return torch.tensor(image.copy(), dtype=torch.uint8)
