"""Estimate intrinsics and gravity from ordered images of one camera."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from .checkpoints import load_calibration_model
from .dependencies import geocalib_dependencies


def resize_flexible(image, img_size, patch_size=14):
    """Resize the short edge and round the long edge to a patch multiple."""
    h, w = image.shape[:2]
    if h <= w:
        new_h = img_size
        new_w = int(round(w * (img_size / h) / patch_size) * patch_size)
    else:
        new_w = img_size
        new_h = int(round(h * (img_size / w) / patch_size) * patch_size)
    scale = ((new_h / h) + (new_w / w)) / 2
    resample = Image.Resampling.LANCZOS if scale < 1 else Image.Resampling.BICUBIC
    return np.array(Image.fromarray(image).resize((new_w, new_h), resample=resample))


def extract_fields(prediction, height, width, field_interp="bilinear"):
    """Return N×3×H×W fields and N×1×H×W confidence weights."""
    fields = prediction["uni_camera_fields"].squeeze(0)
    if fields.ndim == 4 and fields.shape[-1] == 3:
        fields = fields.permute(0, 3, 1, 2)
    fields = F.interpolate(fields, size=(height, width), mode=field_interp, align_corners=False)
    conf = prediction["uni_camera_conf"].squeeze(0)
    if conf.ndim == 4:
        conf = conf.permute(0, 3, 1, 2) if conf.shape[-1] == 1 else conf.squeeze(1).unsqueeze(1)
    elif conf.ndim == 3:
        conf = conf.unsqueeze(1)
    conf = F.interpolate(conf, size=(height, width), mode="bilinear", align_corners=False)
    return fields, (conf - 1.0) / conf.clamp(min=1e-6)


@torch.no_grad()
def solve_fields(fields, confidence, camera_model, *, shared_intrinsics=True,
                 num_steps=30, early_stop=True, eucm_steps=60, eucm_confidence=False):
    """Solve in network pixel coordinates using float32 perspective fields."""
    geocalib_dependencies()
    from geocalib.gravity import Gravity

    fields, confidence = fields.float(), confidence.float()
    n, _, h, w = fields.shape
    if camera_model == "eucm":
        from .geometry.eucm_solver import solve_eucm_batch

        valid = torch.ones((n, h, w), dtype=torch.bool, device=fields.device)
        params, up, info = solve_eucm_batch(
            fields[:, :2], fields[:, 2:3], valid, h, w, w / 2.0, h / 2.0,
            shared_intrinsics=shared_intrinsics, max_iter=eucm_steps,
            weights=confidence[:, 0] if eucm_confidence else None,
        )
        return params, Gravity(up), info

    from geocalib.lm_optimizer import LMOptimizer

    optimizer = LMOptimizer({"camera_model": camera_model, "num_steps": num_steps,
                             "shared_intrinsics": shared_intrinsics, "early_stop": early_stop})
    result = optimizer.to(fields.device)({
        "up_field": fields[:, :2], "latitude_field": fields[:, 2:3],
        "up_confidence": confidence, "latitude_confidence": confidence,
        "scales": fields.new_ones((n, 2)),
    })
    camera = result["camera"]
    params = torch.cat((camera.f, camera.c), dim=-1)
    if hasattr(camera, "dist"):
        params = torch.cat((params, camera.dist[..., :camera.num_dist_params()]), dim=-1)
    return params, result["gravity"], result


@torch.no_grad()
def estimate_images(model, images, camera_model, *, device="cpu", img_size=518,
                    patch_size=14, prediction="joint", shared_intrinsics=True, **solver_options):
    """Return original-image intrinsics and optical-coordinate gravity per frame."""
    if not images or any(image.shape != images[0].shape for image in images):
        raise ValueError("Supply one or more RGB images with the same dimensions")
    if prediction not in {"independent", "joint"}:
        raise ValueError(f"Unknown prediction mode: {prediction}")
    if img_size < patch_size or img_size % patch_size:
        raise ValueError("Image size must be a positive multiple of the model's patch size")
    orig_h, orig_w = images[0].shape[:2]
    first = resize_flexible(images[0], img_size, patch_size)
    h, w = first.shape[:2]
    resized = [first, *(np.array(Image.fromarray(img).resize((w, h), Image.Resampling.LANCZOS))
                        for img in images[1:])]
    batch = torch.from_numpy(np.stack(resized)).permute(0, 3, 1, 2).to(device).float() / 255.0
    inputs = (batch,) if prediction == "joint" else batch.split(1)
    outputs = [extract_fields(model(frames.unsqueeze(0)), h, w, field_interp="bicubic") for frames in inputs]
    fields, confidence = (torch.cat(parts) for parts in zip(*outputs))
    params, gravity, info = solve_fields(fields, confidence, camera_model,
                                         shared_intrinsics=shared_intrinsics, **solver_options)
    if camera_model == "eucm":
        from .geometry.fov import agnostic_vfov
        from .geometry.eucm_geocalib_adapter import EUCMCamera

        size = params.new_tensor([w, h]).expand(len(params), 2)
        vfov = agnostic_vfov(EUCMCamera(torch.cat((size, params), dim=-1))).rad2deg()
    else:
        vfov = info["camera"].vfov.rad2deg()
    params = params.clone()
    params[..., :4] *= params.new_tensor([orig_w / w, orig_h / h, orig_w / w, orig_h / h])
    names = ["fx", "fy", "cx", "cy"]
    if camera_model == "eucm":
        names += ["alpha", "beta"]
    elif camera_model in {"radial", "simple_radial"}:
        names += ["k1", "k2"] if camera_model == "radial" else ["k1"]
    roll, pitch = gravity.roll.rad2deg(), gravity.pitch.rad2deg()
    frames = [{"intrinsics": dict(zip(names, row.tolist())), "gravity": up.tolist(),
               "roll_deg": float(r), "pitch_deg": float(p), "vfov_deg": float(fov),
               "success": bool(torch.isfinite(row).all() and torch.isfinite(up).all())}
              for row, up, r, p, fov in zip(params, gravity.vec3d, roll, pitch, vfov)]
    for frame, failed in zip(frames, info.get("init_fail", [])):
        frame["annulus_init_failed"] = bool(failed)
    if "stop_at" in info:
        for frame, steps in zip(frames, info["stop_at"]):
            frame["solver_steps"] = int(steps)
    return {"camera_model": camera_model, "image_size": [orig_w, orig_h],
            "network_size": [w, h], "prediction": prediction,
            "shared_intrinsics": shared_intrinsics, "frames": frames}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Calibrate one camera using ordered RGB images")
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--camera-model", required=True, choices=("pinhole", "radial", "simple_radial", "eucm"))
    parser.add_argument("--prediction", choices=("independent", "joint"), default="joint")
    parser.add_argument("--non-shared", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--img-size", type=int, default=518)
    parser.add_argument("--num-steps", type=int, default=30)
    parser.add_argument("--eucm-steps", type=int, default=60)
    parser.add_argument("--no-early-stop", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    images = []
    for path in args.images:
        with Image.open(path) as image:
            images.append(np.array(image.convert("RGB")))
    model = load_calibration_model(args.checkpoint, args.config, args.device)
    patch_size = model.aggregator.patch_size
    result = estimate_images(model, images, args.camera_model, device=args.device,
                             img_size=args.img_size, patch_size=patch_size,
                             prediction=args.prediction, shared_intrinsics=not args.non_shared,
                             num_steps=args.num_steps, eucm_steps=args.eucm_steps,
                             early_stop=not args.no_early_stop)
    for frame, path in zip(result["frames"], args.images):
        frame["frame"] = path.name
    text = json.dumps(result, indent=2) + "\n"
    if args.output is None:
        print(text, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
