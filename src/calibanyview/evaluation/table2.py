"""Recompute camera-ready Table 2 from paired, per-sequence results."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re

import numpy as np

from .model_names import VGGT_MODEL_NAMES, load_eval_result
from .schema import droid_diagnostic, result_purpose
from .view_frame_plan import build_view_frame_plan


GROUPS = (("Stanford2D3D", "stanford2d3d", None), ("Aria-ADT-RGB", "aria", "ARIA_RGB_100s"),
          ("Aria-ADT-Gray", "aria", "ARIA_SLAM_100s"), ("ScanNet++", "scannetpp", "SPfull_100s"))
MODE = {"ours": "multi_shared", "vggt": "multi_vggt", "g3t": "multi_g3t",
        "geocalib": "geocalib_shared", "colmap": "colmap_shared", "droidcalib": "droidcalib_shared"}
TABLE_ORDER = ("droidcalib", "colmap", "vggt", "g3t", "geocalib_pin", "geocalib_dist", "ours")
COLUMNS = ("roll_mean", "roll_median", "roll_auc1", "roll_auc5", "roll_auc10",
           "pitch_mean", "pitch_median", "pitch_auc1", "pitch_auc5", "pitch_auc10",
           "ac_ang_mean", "ac_reproj_ng_mean", "ac_vfov_mean", "ac_vfov_median",
           "ac_vfov_auc1", "ac_vfov_auc5", "ac_vfov_auc10")
DECIMALS = (2, 2, 1, 1, 1, 2, 2, 1, 1, 1, 2, 1, 2, 2, 1, 1, 1)
STANFORD_TAGS = {"ours": "V2_2D3DS_100s", "vggt": "VGGTorig_100s", "g3t": "G3T_100s",
                 "droidcalib": "DC_mei_100s", "colmap": "COLMAP_auto_100s",
                 "geocalib_pin": "GC_pin_sr_100s", "geocalib_dist": "GC_dist_auto_100s"}
OURS_BRANCHES = ("eucm", "simple_radial", "pinhole")
# Archive tags and the corresponding camera models share the same tie order.
_COLMAP_MODELS = {"CMsd": "SIMPLE_DIVISION", "CMsr": "SIMPLE_RADIAL",
                 "CMfe1": "SIMPLE_RADIAL_FISHEYE", "CMfe4": "OPENCV_FISHEYE"}
_GEOCALIB_MODELS = {"GCpin": "simple_radial", "GCdist": "simple_divisional"}
COLMAP_BRANCHES = tuple(_COLMAP_MODELS)
GEOCALIB_BRANCHES = tuple(_GEOCALIB_MODELS)
CAMERA_CANDIDATES = {
    "ours": OURS_BRANCHES,
    "colmap": tuple(_COLMAP_MODELS.values()),
    "geocalib_dist": tuple(_GEOCALIB_MODELS.values()),
    "geocalib_pin": (_GEOCALIB_MODELS["GCpin"],),
    "droidcalib": ("mei",),
    "vggt": ("pinhole",),
    "g3t": ("pinhole",),
}
VIEWS = 10


def accuracy_present(value):
    return value is not None and not math.isnan(value)


def success(entry):
    return all(accuracy_present(entry.get(key)) for key in ("ac_reproj_ng", "ac_vfov"))


def combo(candidates):
    """Use the original order to resolve ties and retain the first failure row."""
    valid = {branch: entry for branch, entry in candidates.items() if success(entry)}
    if not valid:
        return None, next(iter(candidates.values()))
    minimum_re = min(entry["ac_reproj_ng"] for entry in valid.values()) or 1e-12
    minimum_vfov = min(entry["ac_vfov"] for entry in valid.values()) or 1e-12
    chosen = min(valid, key=lambda branch: valid[branch]["ac_reproj_ng"] / minimum_re
                 + valid[branch]["ac_vfov"] / minimum_vfov)
    return chosen, valid[chosen]


def _auc(errors):
    errors = np.sort(np.asarray(errors, dtype=float))
    if not errors.size:
        return [0.0] * 3
    n = np.searchsorted(errors, 1.0, side="right")
    recall = (np.arange(errors.size) + 1) / errors.size
    recall = np.r_[n / errors.size, n / errors.size, recall[n:]]
    errors = np.r_[0.0, 1.0, errors[n:]]
    outputs = []
    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    for threshold in (1, 5, 10):
        last = np.searchsorted(errors, threshold, side="right")
        value = trapezoid(np.r_[recall[:last], recall[last - 1]], x=np.r_[errors[:last], threshold])
        outputs.append(round(float(value / threshold) * 100, 2))
    return outputs


def _stats(rows, key):
    data = [r[key] for r in rows if accuracy_present(r.get(key))]
    return [float(np.mean(data)), float(np.median(data))] if data else [None, None]


def summarize(rows):
    values = []
    for key in ("roll", "pitch"):
        stats = _stats(rows, key)
        errors = [error for row in rows for error in row[f"{key}_per_frame"] if accuracy_present(error)]
        values.extend(stats + _auc(errors) if stats[0] is not None else [None] * 5)
    errors = [error if accuracy_present(error) else np.inf
              for row in rows for error in row["ac_vfov_per_frame"]]
    values += _stats(rows, "ac_ang")[:1] + _stats(rows, "ac_reproj_ng")[:1]
    values += _stats(rows, "ac_vfov") + _auc(errors)
    return dict(zip(COLUMNS, values)), sum(success(row) for row in rows)


def _load(directory, method, tag, *, optional=False):
    prefix = directory.name
    models = VGGT_MODEL_NAMES if method == "vggt" else (method,)
    expected = directory / f"{prefix}_{models[0]}_{tag}.json"
    path = next((p for name in models if (p := directory / f"{prefix}_{name}_{tag}.json").is_file()), None)
    if not path:
        if optional:
            return None, None
        raise FileNotFoundError(expected)
    data = load_eval_result(path)
    if data.get("purpose", "evaluation") != "evaluation" or result_purpose(data["args"]) != "evaluation":
        raise ValueError(f"Diagnostic results are not Table 2 inputs: {path}")
    return data, path


def _rows(data, method):
    entries = data["per_seq"][str(VIEWS)][MODE[method]]
    rows = {entry["seq"]: entry for entry in entries}
    if len(rows) != len(entries):
        raise ValueError(f"Duplicate sequence identifiers for {method}")
    return rows


def _validate_pairs(rows, ids, frame_ids, label):
    if rows.keys() != set(ids):
        raise ValueError(f"Sequence identities differ for {label}: {sorted(rows.keys() ^ set(ids))[:5]}")
    for name, row in rows.items():
        if row.get("frame_ids", frame_ids) != frame_ids:
            raise ValueError(f"Frame identity differs for {label}/{name}")
        if len(row["ac_vfov_per_frame"]) != VIEWS:
            raise ValueError(f"Expected {VIEWS} vFoV errors including failures for {label}/{name}")


def recompute(results_root, camera_selection=None):
    root = Path(results_root).resolve()
    frame_ids, _ = build_view_frame_plan([VIEWS], "linspace", "prefix", VIEWS)
    frame_ids = [int(i) for i in frame_ids]
    all_groups = []
    if camera_selection is None and any(root.glob("table2-*-json.json")):
        camera_selection = "json"
    for name, dataset, tag in GROUPS:
        if camera_selection:
            from .camera_selection import load_group

            aria_group = {"ARIA_RGB_100s": "aria-rgb", "ARIA_SLAM_100s": "aria-gray"}
            group = aria_group.get(tag, dataset)
            policy = "json" if dataset == "stanford2d3d" else camera_selection
            all_groups.append(load_group(root, name, group, policy, frame_ids))
            continue
        directory = root / f"{dataset}_multiview"
        files, results = {}, {}

        def read(method, run):
            data, path = _load(directory, method, run)
            files[f"{method}/{run}"] = str(path.relative_to(root))
            return _rows(data, method)

        by_group = {}
        if tag is None:
            for label, run in STANFORD_TAGS.items():
                method = "geocalib" if label.startswith("geocalib") else label
                by_group[label] = {"fixed": read(method, run)}
            ids = list(by_group["ours"]["fixed"])
        else:
            ours_tag = f"V2_{tag}"
            merged, _ = _load(directory, "ours", f"{ours_tag}_BEST_combo", optional=True)
            runs = merged["args"].get("_merged_from") if merged else None
            ours_runs = runs or [f"{ours_tag}_{branch}" for branch in OURS_BRANCHES]
            by_group["ours"] = {branch: read("ours", run) for branch, run in zip(OURS_BRANCHES, ours_runs, strict=True)}
            ids = list(_rows(merged, "ours") if merged else next(iter(by_group["ours"].values())))
            by_group["colmap"] = {branch: read("colmap", f"{tag}_{branch}") for branch in COLMAP_BRANCHES}
            by_group["geocalib_dist"] = {branch: read("geocalib", f"{tag}_{branch}") for branch in GEOCALIB_BRANCHES}
            by_group["geocalib_pin"] = {"fixed": by_group["geocalib_dist"]["GCpin"]}
            by_group["droidcalib"] = {"fixed": read("droidcalib", f"{tag}_DCmei")}
            by_group["g3t"] = {"fixed": read("g3t", f"{tag}_G3T")}
            vggt_tag = "SPfull_100pair_VGGTorig" if dataset == "scannetpp" else f"{tag}_VGGTorig"
            by_group["vggt"] = {"fixed": read("vggt", vggt_tag)}
        if len(ids) != 100:
            raise ValueError(f"{name} has {len(ids)} sequences, expected 100")

        pred_tag = f"{tag}_DCmei" if tag else STANFORD_TAGS["droidcalib"]
        stage1 = directory / f"droidcalib_pred_{pred_tag}.json"
        if stage1.is_file():
            with stage1.open() as file:
                stage1_data = json.load(file)
            if droid_diagnostic(stage1_data):
                raise ValueError(f"DroidCalib diagnostic inputs cannot be scored as Table 2: {stage1}")
            frame_records = stage1_data["preds"][str(VIEWS)]
            if frame_records.keys() != set(ids) or any(row.get("frame_ids") != frame_ids for row in frame_records.values()):
                raise ValueError(f"DroidCalib stage-1 sequence or frame identities differ for {name}")

        for method in TABLE_ORDER:
            branches = by_group[method]
            for branch, rows in branches.items():
                _validate_pairs(rows, ids, frame_ids, f"{name}/{method}/{branch}")
            selected, choices = {}, {}
            for sequence in ids:
                branch, row = combo({branch: rows[sequence] for branch, rows in branches.items()})
                if len(branches) == 1:
                    if tag is None and method in ("ours", "colmap", "geocalib_dist"):
                        branch = row["cam_type"]
                    else:
                        branch = None
                elif branch is None and method == "ours":
                    branch = OURS_BRANCHES[0]
                selected[sequence], choices[sequence] = row, branch
            if tag is not None and method == "ours" and merged is not None:
                expected = _rows(merged, "ours")
                for sequence, choice in choices.items():
                    if choice != expected[sequence].get("chosen_branch"):
                        raise ValueError(f"Ours choice differs for {name}/{sequence}")
                    archived = {k: v for k, v in expected[sequence].items() if k != "chosen_branch"}
                    if json.dumps(selected[sequence], sort_keys=True) != json.dumps(archived, sort_keys=True):
                        raise ValueError(f"Ours selected metrics differ for {name}/{sequence}")
            values, n_success = summarize(list(selected.values()))
            results[method] = {"metrics": values, "success": n_success,
                               "branch_counts": dict(Counter(choices.values())), "choices": choices,
                               "selected": selected, "candidates": branches if len(branches) > 1 else {}}
        all_groups.append({"dataset": name, "frame_ids": frame_ids, "sequence_order": ids,
                           "stage1_pairs_verified": stage1.is_file(), "sources": files, "results": results})
    return all_groups


def _display(value, precision):
    if value is None or math.isnan(value):
        return "-"
    if value == math.inf or value > 1e3:
        return r"$\infty$"
    return f"{value:.{precision}f}"


def compare_manuscript(groups, tex_path):
    """Compare displayed metric cells and success count against the local TeX."""
    body = Path(tex_path).read_text().split(r"\begin{tabular}", 1)[1].split(r"\end{tabular}", 1)[0]
    blocks = body.split(r"\midrule")[1:]
    if len(blocks) != len(groups):
        raise ValueError("Expected four Table 2 dataset blocks")
    labels = ("DroidCalib", "COLMAP", "VGGT", "G3T", r"GeoCalib$_\text{pin}$",
              r"GeoCalib$_\text{dist}$", r"\textbf{Ours}")
    for group, block in zip(groups, blocks, strict=True):
        rows = [line.strip() for line in block.splitlines() if line.lstrip().startswith("&")]
        for method, label, line in zip(TABLE_ORDER, labels, rows, strict=True):
            result = group["results"][method]
            fields = [re.sub(r"\\c(?:first|second|third)\s*", "", cell).strip()
                      for cell in line.removesuffix(r"\\").split("&")[1:]]
            if not fields[0].startswith(label):
                raise ValueError(f"Unexpected Table 2 row: {fields[0]}")
            cells = fields[1:-1]
            if cells[0].startswith(r"\multicolumn{10}"):
                cells[:1] = ["-"] * 10
            rendered = [_display(result["metrics"][key], d) for key, d in zip(COLUMNS, DECIMALS)]
            success_cell = "ALL" if result["success"] == 100 and fields[-1] == "ALL" else str(result["success"])
            if (rendered, success_cell) != (cells, fields[-1]):
                raise ValueError(f"Table 2 mismatch at {group['dataset']}/{method}: "
                                 f"{rendered + [success_cell]} != {cells + [fields[-1]]}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Recompute the 28 rows of Table 2 from local JSON files")
    parser.add_argument("--results-root", required=True, type=Path)
    parser.add_argument("--compare-tex", type=Path)
    parser.add_argument("--output", type=Path, help="Save local per-candidate and selected rows")
    parser.add_argument("--camera-selection", choices=("json", "all-types"),
                        help="Read eval results for this camera selection mode (default: json)")
    args = parser.parse_args(argv)
    groups = recompute(args.results_root, args.camera_selection)
    if args.compare_tex:
        compare_manuscript(groups, args.compare_tex)
        print(f"Verified {len(groups) * len(TABLE_ORDER)} rows, all 17 metric columns and success counts")
    for group in groups:
        print(group["dataset"], {method: row["success"] for method, row in group["results"].items()})
    if args.output:
        args.output.write_text(json.dumps({"view_count": VIEWS, "groups": groups}, indent=2) + "\n")
