"""Replay paper camera assignments or score all Table 2 camera candidates."""

import json
from collections import Counter
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory

from .model_names import load_eval_result
from .schema import _manifest_ids, result_purpose
from .table2 import CAMERA_CANDIDATES as CANDIDATES
from .table2 import TABLE_ORDER, VIEWS, _rows, _validate_pairs, combo, summarize


GROUP_STREAMS = {"stanford2d3d": None, "scannetpp": None, "aria-rgb": "214-1", "aria-gray": "1201-1,1201-2"}
STANFORD_CAMERA_MODELS = {
    "ours": {"pinhole": "pinhole", "radial:1": "simple_radial", "eucm": "eucm"},
    "colmap": {"pinhole": "SIMPLE_PINHOLE", "radial:1": "SIMPLE_RADIAL", "eucm": "SIMPLE_DIVISION"},
    "geocalib_dist": {"pinhole": "pinhole", "radial:1": "simple_radial", "eucm": "simple_divisional"},
}
MODEL_OPTIONS = {"ours": "--pred_cam_model", "colmap": "--colmap_camera_model",
                 "geocalib_pin": "--gc_camera_model", "geocalib_dist": "--gc_camera_model"}
FRAME_OPTIONS = ["--frame_grid", str(VIEWS), "--frame_sampling", "linspace", "--view_frame_mode", "prefix"]
PAPER_DRIVER_OPTIONS = {
    "ours": ["--field_interp", "bilinear", "--eucm_solver", "lm", "--eucm_jac_mode", "analytic_batch",
             "--eucm_max_iter", "60", "--eucm_no_conf"],
    "colmap": ["--colmap_timeout", "600"],
    "g3t": ["--g3t_preproc", "native", "--g3t_load_res", "1024",
            "--g3t_focal_mode", "anisotropic", "--g3t_up_sign", "-1"],
}
CONTROLLED_OPTIONS = {
    *MODEL_OPTIONS.values(), "--streams", "--frame_grid", "--frame_sampling", "--view_frame_mode",
    "--sequence_manifest", "--data_dir", "--output_dir", "--tag", "--checkpoint", "--weights",
    "--model_type", "--view_steps", "--pred_mode", "--optim_mode", "--dataset",
    "--branch_from", "--field_source", "--eucm_init",
}


def _public_name(method):
    return "calibanyview" if method == "ours" else method


def _paper_group(group):
    path = files(__package__).joinpath("data", f"table2-{group}.json")
    return json.loads(path.read_text(encoding="utf-8"))


def _camera_assignments(group, method, paper):
    if group == "stanford2d3d":
        mapping = STANFORD_CAMERA_MODELS.get(method)
        return {
            name: mapping[family] if mapping else CANDIDATES[method][0]
            for name, family in paper["ground_truth_camera_models"].items()
        }

    label = _public_name(method)
    path = files(__package__).joinpath("data", f"table2-{group}-{label}.json")
    document = json.loads(path.read_text(encoding="utf-8"))
    assignments = document["camera_models"]
    if (document["dataset"], document["method"], document["manuscript_revision"]) != (
            group, label, paper["manuscript_revision"]):
        raise ValueError(f"Mismatched camera assignment file: {path.name}")
    if set(assignments) != set(paper["video_stems"]):
        raise ValueError(f"Camera assignment sequence IDs differ from the cohort: {path.name}")
    if any(camera is not None and camera not in CANDIDATES[method] for camera in assignments.values()):
        raise ValueError(f"Unsupported model in camera assignment file: {path.name}")
    return assignments


def _result_path(root, group, method, policy):
    return root / f"table2-{group}-{_public_name(method)}-{policy}.json"


def _group(args):
    if args.dataset == "aria":
        return f"aria-{args.aria_split or 'rgb'}"
    return args.dataset


def _expected_modes(method):
    prediction = "single" if method == "geocalib" else "multi"
    intrinsics = "independent" if method in {"vggt", "g3t"} else "shared"
    return prediction, intrinsics


def _driver_overrides(extra):
    return {option.split("=", 1)[0] for option in extra} & CONTROLLED_OPTIONS


def selection_policy(args, extra):
    """Default to the released cohort; preserve explicit driver-level experiments."""
    if args.camera_selection:
        return args.camera_selection
    prediction, intrinsics = _expected_modes(args.method)
    if (
        args.method in {"anycalib", "droidcalib-predict"} or args.tag or args.views != str(VIEWS)
        or args.prediction != prediction or args.intrinsics not in (None, intrinsics)
        or _driver_overrides(extra)
    ):
        return None
    if args.sequence_manifest:
        ids = _manifest_ids(args.sequence_manifest)
        if not set(ids).issubset(_paper_group(_group(args))["video_stems"]):
            return None
    return "json"


def evaluate(args, extra, run_driver, policy):
    method = args.method
    if method == "geocalib":
        method = f"geocalib_{args.geocalib_variant}"
    if method not in CANDIDATES:
        raise ValueError("Camera selection is available for the seven Table 2 methods; run DroidCalib stage 1 separately.")
    group = _group(args)
    stanford = group == "stanford2d3d"
    if stanford and policy == "all-types":
        print("Stanford2D3D follows the Table 2 ground-truth camera assignments.")
        policy = "json"

    expected_prediction, expected_intrinsics = _expected_modes(args.method)
    if args.views != str(VIEWS) or args.prediction != expected_prediction or args.intrinsics not in (None, expected_intrinsics):
        raise ValueError("Camera selection uses the Table 2 views, prediction mode and intrinsics protocol.")
    if overrides := sorted(_driver_overrides(extra)):
        raise ValueError(f"Camera selection sets these driver options: {', '.join(overrides)}")
    if args.tag:
        raise ValueError("Camera selection names results by benchmark group, method and policy; omit --tag.")

    paper = _paper_group(group)
    ids = _manifest_ids(args.sequence_manifest) if args.sequence_manifest else paper["video_stems"]
    if unknown := sorted(set(ids) - set(paper["video_stems"])):
        raise ValueError(f"Sequences outside the {group} paper cohort: {unknown[:5]}")
    if policy == "json":
        assignments = _camera_assignments(group, method, paper)
        trials = {}
        for name in ids:
            camera = assignments[name] or CANDIDATES[method][0]
            trials.setdefault(camera, []).append(name)
    else:
        trials = {camera: ids for camera in CANDIDATES[method]}
    if not stanford and method == "geocalib_dist" and trials.get("simple_radial") and not args.geocalib_pin_checkpoint:
        raise ValueError("This run needs --geocalib-pin-checkpoint for the simple_radial branch.")

    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rows_by_camera = {}
    options = [*PAPER_DRIVER_OPTIONS.get(method, ()), *extra, *FRAME_OPTIONS]
    if streams := GROUP_STREAMS[group]:
        options += ["--streams", streams]

    with TemporaryDirectory(dir=out) as tmp:
        root = Path(tmp)
        for camera, names in trials.items():
            if not names:
                continue
            trial = root / camera
            trial.mkdir()
            manifest = trial / "sequences.json"
            manifest.write_text(json.dumps({"video_stems": names}), encoding="utf-8")
            trial_args = type(args)(**(vars(args) | {
                "output_dir": trial, "sequence_manifest": manifest, "tag": "",
                "intrinsics": expected_intrinsics,
            }))
            if not stanford and method == "geocalib_dist" and camera == "simple_radial":
                trial_args.checkpoint = args.geocalib_pin_checkpoint
            option = None if stanford and method == "ours" else MODEL_OPTIONS.get(method)
            camera_options = [option, camera] if option else []
            run_driver(trial_args, options + camera_options)

            result_file = trial / f"{args.dataset}_multiview_{args.method}.json"
            if not result_file.is_file():
                raise ValueError(f"The evaluation did not produce standard benchmark output for {method}/{camera}.")
            result = load_eval_result(result_file)
            if result.get("purpose") != "evaluation" or result_purpose(result["args"]) != "evaluation":
                raise ValueError(f"Expected a benchmark evaluation for {method}/{camera}")
            rows = _rows(result, args.method)
            _validate_pairs(rows, names, paper["frame_ids"], f"{group}/{method}/{camera}")
            if stanford:
                ground_truth = paper["ground_truth_camera_models"]
                if mismatch := [name for name in names if rows[name]["cam_type"] != ground_truth[name]]:
                    raise ValueError(f"Stanford2D3D ground-truth camera differs from the JSON for {mismatch[:5]}")
            rows_by_camera[camera] = rows

        chosen, selected = {}, {}
        for name in ids:
            rows = {camera: result[name] for camera, result in rows_by_camera.items() if name in result}
            camera, row = combo(rows)
            chosen[name] = camera
            selected[name] = row
        metrics, count = summarize(list(selected.values()))
        report = {
            "group": group, "method": _public_name(method), "camera_selection": policy,
            "frame_ids": paper["frame_ids"], "sequence_order": ids,
            "choices": chosen, "selected": selected,
            "evaluated_camera_models": {
                name: [camera for camera, rows in rows_by_camera.items() if name in rows] for name in ids
            },
            "metrics": metrics, "success": count, "branch_counts": dict(Counter(chosen.values())),
        }
        if policy == "json":
            report["recorded_camera_models"] = {name: assignments[name] for name in ids}
        else:
            report["candidates"] = rows_by_camera
        staged = root / "result.json"
        staged.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        target = _result_path(out, group, method, policy)
        staged.replace(target)
    print(f"Camera selection results: {target}")


def load_group(root, name, group, policy, frame_ids):
    """Read a full group evaluated with one of the two camera selection policies."""
    paper = _paper_group(group)
    ids = paper["video_stems"]
    results, sources = {}, {}
    for method in TABLE_ORDER:
        path = _result_path(root, group, method, policy)
        report = json.loads(path.read_text(encoding="utf-8"))
        if (report["group"], report["method"], report["camera_selection"], report["frame_ids"]) != (
                group, _public_name(method), policy, frame_ids):
            raise ValueError(f"Mismatched Table 2 result: {path}")
        _validate_pairs(report["selected"], ids, frame_ids, path.name)
        values, count = summarize([report["selected"][name] for name in ids])
        results[method] = {
            "metrics": values, "success": count, "choices": report["choices"],
            "branch_counts": report["branch_counts"], "selected": report["selected"],
            "candidates": report.get("candidates", {}),
        }
        sources[method] = str(path.relative_to(root))
    return {"dataset": name, "frame_ids": frame_ids, "sequence_order": ids,
            "camera_selection": policy, "sources": sources, "results": results}
