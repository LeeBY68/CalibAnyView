"""Resolve vendored dependencies in a checkout or in an installed package."""

from functools import lru_cache
import importlib.util
import os
from pathlib import Path
import sys


SOURCE_ROOT = Path(__file__).resolve().parents[2]


def _source_path(*parts):
    path = SOURCE_ROOT.joinpath(*parts)
    if path.is_dir() and str(path) not in sys.path:
        sys.path.insert(0, str(path))


def geocalib_dependencies():
    os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
    _source_path("thirdparty", "GeoCalib")
    geo = importlib.util.find_spec("geocalib")
    siclib = importlib.util.find_spec("siclib")
    if geo is None or siclib is None:
        raise ImportError("CalibAnyView requires the bundled GeoCalib packages")
    if Path(geo.origin).resolve().parents[1] != Path(siclib.origin).resolve().parents[1]:
        raise ImportError("Use a separate Python environment for AnyCalib's siclib")
    # Both checkouts can share a site-packages parent. Only GeoCalib has this module.
    if not (Path(siclib.origin).parent / "models/optimization/lm_optimizer.py").is_file():
        raise ImportError("Expected GeoCalib's siclib for calibration")


def anycalib_dependency():
    if importlib.util.find_spec("anycalib") is None:
        # Import the public AnyCalib package without exposing its siclib sibling.
        directory = SOURCE_ROOT / "thirdparty" / "AnyCalib" / "anycalib"
        if not directory.is_dir():
            raise ImportError("AnyCalib requires the optional anycalib package")
        spec = importlib.util.spec_from_file_location("anycalib", directory / "__init__.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(spec.name, None)
            raise
    from anycalib import AnyCalib

    return AnyCalib


def ucpe_camera_control():
    """Load the external compatibility helper for legacy UCM metadata."""
    path = os.environ.get("CALIBANYVIEW_UCPE_CAMERA_CONTROL")
    if path is None:
        raise ImportError("Set CALIBANYVIEW_UCPE_CAMERA_CONTROL to a local compatible camera_control.py")
    return _load_ucpe_camera_control(Path(path).expanduser().resolve())


@lru_cache(maxsize=1)
def _load_ucpe_camera_control(path):
    if not path.is_file():
        raise FileNotFoundError(f"UCPE camera helper not found: {path}")
    spec = importlib.util.spec_from_file_location("_calibanyview_ucpe", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
