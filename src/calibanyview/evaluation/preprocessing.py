"""Convert sequence frames to the input geometry of each model."""

import os

import torch.nn.functional as F
from PIL import Image

from ..models.image_preprocessing import load_and_preprocess_images
from .g3t import upstream_g3t


def preprocess_frames_backbone_crop(frames_np, target_size=518):
    """Apply VGGT crop preprocessing to uint8 RGB frames. Return the (N, 3, H, W) float tensor, sizes and scale."""
    if len(frames_np) == 0:
        raise ValueError("frames_np is empty")
    H_orig, W_orig = frames_np[0].shape[:2]

    import tempfile
    with tempfile.TemporaryDirectory() as td:
        paths = []
        for i, fr in enumerate(frames_np):
            p = os.path.join(td, f"f{i:04d}.png")
            Image.fromarray(fr).save(p)
            paths.append(p)
        batch = load_and_preprocess_images(paths, mode="crop", target_size=target_size)

    H_net, W_net = batch.shape[-2:]
    scale_x = target_size / W_orig
    scale_y = target_size / W_orig
    return batch, H_net, W_net, scale_x, scale_y, H_orig, W_orig


def preprocess_frames_g3t_pad(frames_np, target_size=518, load_res=1024, source=None):
    """Apply native G3T square loading and then resize to network resolution."""
    if len(frames_np) == 0:
        raise ValueError("frames_np is empty")
    H_orig, W_orig = frames_np[0].shape[:2]
    if H_orig != W_orig:
        raise ValueError(
            f"G3T preprocessing requires square frames; got {H_orig} × {W_orig}.")

    load_images = upstream_g3t(source).load_images

    import tempfile
    with tempfile.TemporaryDirectory() as td:
        paths = []
        for i, fr in enumerate(frames_np):
            p = os.path.join(td, f"f{i:04d}.png")
            Image.fromarray(fr).save(p)
            paths.append(p)
        batch, _coords = load_images(paths, load_res)

    if batch.shape[-2:] != (target_size, target_size):
        batch = F.interpolate(batch, size=(target_size, target_size),
                              mode="bilinear", align_corners=False)

    H_net, W_net = batch.shape[-2:]
    scale = target_size / max(H_orig, W_orig)
    return batch, H_net, W_net, scale, scale, H_orig, W_orig
