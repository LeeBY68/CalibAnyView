"""Local model adapters for the multi-view benchmarks."""

from pathlib import Path

import torch

from ..checkpoints import checkpoint_state, model_config
from ..dependencies import anycalib_dependency


ANYCALIB_FAMILIES = {"anycalib_pinhole": "pinhole", "anycalib_edit": "pinhole",
                     "anycalib_gen": "pinhole", "anycalib_dist": "simple_radial"}


def load_vggt_baseline(checkpoint, model_options, device):
    """Load the original VGGT weights for the shared backbone and camera head."""
    from ..models import CalibAnyView

    options = dict(model_options, enable_camera=True, enable_uni_camera=False,
                   enable_depth=False, enable_point=False, enable_track=False)
    return CalibAnyView.from_pretrained_with_args(checkpoint, options).to(device).eval()


def load_main_model(args, device):
    method = args.model_type
    if method == "droidcalib":
        return None, "pinhole"
    path = Path(args.checkpoint).expanduser().resolve()
    if method == "g3t":
        from .g3t import load_g3t

        return load_g3t(args.g3t_source, path, device), "pinhole"
    elif method == "anycalib":
        if not path.is_file() and args.checkpoint in ANYCALIB_FAMILIES:
            path = Path(torch.hub.get_dir()) / "anycalib" / f"{args.checkpoint}.pt"
        if not path.is_file():
            raise FileNotFoundError(f"AnyCalib requires local weights: {path}")
        AnyCalib = anycalib_dependency()
        model = AnyCalib()
        if path.suffix == ".tar":
            model.load_weights_from_ckpt(str(path))
        else:
            model.load_state_dict(checkpoint_state(path))
        return model.to(device).eval(), args.cam_id or ANYCALIB_FAMILIES.get(path.stem, "pinhole")
    elif method == "geocalib":
        if not path.is_file():
            raise FileNotFoundError(f"GeoCalib requires local weights: {path}")
        from geocalib import GeoCalib

        model = GeoCalib(weights=str(path))
    else:
        from ..models import CalibAnyView

        config = getattr(args, "config", None)
        if config is not None or any((d / "config.yaml").is_file() for d in (path.parent, path.parent.parent)):
            kwargs = model_config(path, config)
        else:
            kwargs = {}
        if method == "vggt":
            return load_vggt_baseline(path, kwargs, device), "pinhole"
        kwargs.update(enable_uni_camera=True, enable_camera=False)
        model = CalibAnyView.from_pretrained_with_args(path, kwargs)
    return model.to(device).eval(), "pinhole"
