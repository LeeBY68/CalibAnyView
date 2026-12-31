"""Load G3T camera inference from an explicitly supplied upstream checkout."""

from functools import lru_cache
from importlib import import_module
from importlib.machinery import PathFinder
from importlib.util import module_from_spec
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from safetensors import safe_open
import torch
from torch.overrides import TorchFunctionMode


def upstream_g3t(source):
    if source is None:
        raise ValueError("Supply --g3t-source with a local upstream G3T checkout")
    return _upstream_g3t(Path(source).expanduser().resolve())


@lru_cache(maxsize=1)
def _upstream_g3t(root):
    if not (root / "vggt/models/g3t.py").is_file():
        raise FileNotFoundError(f"G3T source checkout missing vggt/models/g3t.py: {root}")

    # G3T keeps its upstream import name during loading. Bind that name to the
    # selected checkout even when another VGGT package is installed.
    def is_vggt(name):
        return name == "vggt" or name.startswith("vggt.")

    spec = PathFinder.find_spec("vggt", [str(root)])
    spec.submodule_search_locations = [str(root / "vggt")]
    package = module_from_spec(spec)
    original = {name: sys.modules.pop(name) for name in tuple(sys.modules) if is_vggt(name)}
    search_path = sys.path[:]
    sys.path.insert(0, str(root))
    try:
        sys.modules["vggt"] = package
        if spec.loader is not None:
            spec.loader.exec_module(package)
        model = import_module("vggt.models.g3t")
        images = import_module("vggt.utils.load_fn")
        poses = import_module("vggt.utils.pose_enc")
        if not all(Path(module.__file__).resolve().is_relative_to(root) for module in (model, images, poses)):
            raise ImportError(f"G3T imports did not resolve to {root}")
        return SimpleNamespace(model=model.G3T,
                               load_images=images.load_and_preprocess_images_square,
                               decode_pose=poses.pose_encoding_to_extri_intri)
    finally:
        sys.path[:] = search_path
        for name in tuple(sys.modules):
            if is_vggt(name):
                del sys.modules[name]
        sys.modules.update(original)


class _HostSchedule(TorchFunctionMode):
    """Keep the upstream stochastic-depth schedule on the host during initialization."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.linspace and "device" not in kwargs:
            kwargs = dict(kwargs, device="cpu")
        return func(*args, **kwargs)


def load_g3t(source, checkpoint, device):
    api = upstream_g3t(source)
    config_path = checkpoint / "config.json"
    weight_path = checkpoint / "model.safetensors"
    if not config_path.is_file() or not weight_path.is_file():
        raise FileNotFoundError("G3T requires local config.json and model.safetensors files")

    config = json.loads(config_path.read_text())
    config.update(enable_point=False, enable_depth=False)
    with torch.device("meta"), _HostSchedule():
        model = api.model(**config)
    with safe_open(str(weight_path), framework="pt", device="cpu") as weights:
        active = {name: weights.get_tensor(name) for name in model.state_dict()}
    model.load_state_dict(active, strict=True, assign=True)
    return model.to(device).eval()
