"""Local CalibAnyView model configuration and weight loading."""

from pathlib import Path

from omegaconf import OmegaConf
import torch


def checkpoint_state(path, *, map_location="cpu", mmap=False):
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint is not a local file: {path}")
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(path), device=str(map_location))
    return torch.load(path, map_location=map_location, weights_only=True, mmap=mmap)


def model_state(checkpoint):
    for key in ("model", "state_dict", "model_state_dict"):
        if key in checkpoint and isinstance(checkpoint[key], dict):
            checkpoint = checkpoint[key]
            break
    if checkpoint and all(key.startswith("module.") for key in checkpoint):
        return {key.removeprefix("module."): value for key, value in checkpoint.items()}
    return checkpoint


def model_config(checkpoint, config=None):
    parent = Path(checkpoint).expanduser().parent
    if config is None:
        config = next((p for p in (parent / "config.yaml", parent.parent / "config.yaml")
                       if p.is_file()), None)
    if config is None:
        raise ValueError("Supply --config or place the training config.yaml beside the checkpoint")
    config = Path(config).expanduser()
    conf = OmegaConf.load(config)
    model = OmegaConf.to_container(conf.get("model", conf), resolve=True)
    model.pop("_target_", None)
    return model


def load_calibration_model(checkpoint, config=None, device="cpu"):
    from .models import CalibAnyView

    kwargs = model_config(checkpoint, config)
    kwargs.update(enable_camera=False, enable_uni_camera=True, enable_depth=False,
                  enable_point=False, enable_track=False, flag_ba=False)
    model = CalibAnyView(**kwargs)
    missing, _ = model.load_state_dict(model_state(checkpoint_state(checkpoint)), strict=False)
    if missing:
        raise ValueError(f"Checkpoint omits {len(missing)} required model tensors: {missing[:5]}")
    return model.to(device).eval()
