"""Model and mode names for calibration evaluation and existing result files."""

import json


VGGT_MODEL_NAMES = ("vggt", "camera_head", "camera-head")


def canonical_model_type(name):
    if name == "calibanyview":
        return "ours"  # Paper result filenames and Table 2 use this identifier.
    return "vggt" if name in VGGT_MODEL_NAMES else name


def canonical_mode(name):
    for prefix in ("single", "multi"):
        if name in (f"{prefix}_camera_head", f"{prefix}_camera-head"):
            return f"{prefix}_vggt"
    return name


def load_eval_result(path):
    """Read old and new multiview JSON under the same model and mode names."""
    with open(path) as f:
        result = json.load(f)
    args = result.get("args", {})
    if "model_type" in args:
        args["model_type"] = canonical_model_type(args["model_type"])
    for section in ("summary", "per_seq"):
        for modes in result.get(section, {}).values():
            for mode in tuple(modes):
                canonical = canonical_mode(mode)
                if canonical != mode:
                    modes.setdefault(canonical, modes.pop(mode))
    return result
