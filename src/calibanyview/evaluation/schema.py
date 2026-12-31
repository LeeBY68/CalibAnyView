"""Sequence pairing and versioned result files shared across benchmarks."""

import json
from pathlib import Path

from .model_names import canonical_model_type


def _manifest_ids(manifest):
    with open(manifest) as file:
        names = json.load(file)["video_stems"]
    if not names or len(set(names)) != len(names):
        raise ValueError("Expected a nonempty sequence list with unique video stems")
    return names


def select_from_manifest(sequences, manifest):
    """Return the requested sequences in manifest order, with exact identities."""
    names = _manifest_ids(manifest)
    index = {seq["video_stem"]: seq for seq in sequences}
    if len(index) != len(sequences):
        raise ValueError("Duplicate video stems in dataset")
    absent = [name for name in names if name not in index]
    if absent:
        raise ValueError(f"Manifest contains {len(absent)} unavailable sequences: {absent[:5]}")
    return [index[name] for name in names]


def result_purpose(args):
    """Identify runs that explicitly use labels beyond the benchmark protocol."""
    init_modes = {mode.strip() for mode in (args.get("eucm_init") or "").split(",")}
    if (args.get("field_source", "pred") != "pred" or args.get("branch_from")
            or "gt_params" in init_modes):
        return "ground_truth_diagnostic"
    if args.get("_droidcalib_diagnostic"):
        return "baseline_diagnostic"
    return "evaluation"


def diagnostic_suffix(args):
    return {"ground_truth_diagnostic": "_gt_diagnostic",
            "baseline_diagnostic": "_diagnostic"}.get(result_purpose(args), "")


def droid_diagnostic(stage1):
    config = stage1.get("config", {})
    return any(config.get(key) for key in ("dc_init_json", "dc_frozen", "dc_all_frames"))


def validate_droid_frames(predictions, frame_union, view_indices):
    """Reject a stage-1 prediction whose recorded views differ from stage 2."""
    for views, indices in view_indices.items():
        expected = [int(frame_union[index]) for index in indices]
        for sequence, entry in predictions.get(str(views), {}).items():
            actual = entry.get("frame_ids")
            if actual and actual != expected:
                raise ValueError(f"DroidCalib frame identity differs for {sequence} at {views} views")


def write_result(path, dataset, summary, per_seq, args):
    """Emit the historical metric layout with explicit dataset and units."""
    method = canonical_model_type(args["model_type"])
    purpose = result_purpose(args)
    if manifest := args.get("sequence_manifest"):
        expected = set(_manifest_ids(manifest))
        for views, modes in per_seq.items():
            for mode, rows in modes.items():
                if "@" in mode:  # Optional solver diagnostics apply to EUCM sequences only.
                    continue
                actual = {row["seq"] for row in rows}
                if actual != expected or len(rows) != len(actual):
                    raise ValueError(f"Incomplete manifest results at {views}/{mode}: "
                                     f"missing={sorted(expected - actual)[:5]}, "
                                     f"unexpected={sorted(actual - expected)[:5]}, rows={len(rows)}")
    result = {"schema_version": 1, "purpose": purpose, "dataset": dataset, "model_type": method,
              "units": {"roll": "deg", "pitch": "deg", "ac_vfov": "deg",
                        "ac_ang": "deg", "ac_reproj": "px", "ac_reproj_ng": "px",
                        "ac_reproj_vf": "percent"},
              "summary": summary, "per_seq": per_seq, "args": args}
    with Path(path).open("w") as file:
        json.dump(result, file, indent=2, default=str)
