"""Select a benchmark, a calibration method and the view protocol."""

import argparse
from importlib import import_module
from pathlib import Path

from .model_names import canonical_model_type


DATASETS = ("stanford2d3d", "scannetpp", "aria")
METHODS = ("ours", "vggt", "g3t", "geocalib", "colmap", "droidcalib", "anycalib", "droidcalib-predict")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate camera calibration on a prepared benchmark",
                                     epilog="Dataset-specific options are forwarded after --. "
                                            "Run with --driver-help for their descriptions.")
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    public_methods = ("calibanyview", *METHODS[1:])
    parser.add_argument("--method", type=canonical_model_type, choices=METHODS, required=True,
                        metavar="{" + ",".join(public_methods) + "}",
                        help="Calibration method. The historical CalibAnyView name 'ours' is also accepted.")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--sequence-manifest", type=Path, help="Fixed list of video_stems in a local JSON file")
    parser.add_argument("--prediction", choices=("single", "multi", "both"))
    parser.add_argument("--intrinsics", choices=("shared", "independent", "both"), default=None)
    parser.add_argument("--views", default="10", help="Comma-separated frame counts per sequence")
    parser.add_argument("--tag", default="")
    parser.add_argument("--camera-selection", choices=("json", "all-types"),
                        help="Use Table 2 camera assignments (default) or evaluate all model candidates.")
    parser.add_argument("--aria-split", choices=("rgb", "gray"), help="Aria group for camera selection (default: rgb)")
    parser.add_argument("--geocalib-variant", choices=("pin", "dist"), default="dist")
    parser.add_argument("--geocalib-pin-checkpoint", type=Path, help="Pinhole weights for the GeoCalib-dist simple-radial candidate")
    parser.add_argument("--driver-help", action="store_true")
    args, extra = parser.parse_known_args(argv)
    extra = extra[1:] if extra and extra[0] == "--" else extra

    if args.method == "colmap":
        driver = ".eval_stanford2d3d_multiview_colmap"
    elif args.method == "droidcalib-predict":
        driver = ".eval_stanford2d3d_multiview_droidcalib"
    else:
        driver = f".eval_{args.dataset}_multiview"
    if args.driver_help:
        import_module(driver, __package__).main(["--help"])
        return

    if args.data_dir is None or args.output_dir is None:
        parser.error("Specify --data-dir and --output-dir")
    if not args.data_dir.is_dir():
        parser.error(f"Data directory does not exist: {args.data_dir}")
    if args.prediction is None:
        args.prediction = "single" if args.method in {"geocalib", "anycalib"} else "multi"
    if args.method in {"colmap", "droidcalib", "droidcalib-predict"}:
        if args.prediction != "multi" or args.intrinsics not in (None, "shared"):
            parser.error(f"{args.method} uses multi-view shared intrinsics")
    elif args.method in {"vggt", "g3t", "anycalib"} and args.intrinsics not in (None, "independent"):
        parser.error(f"{args.method} outputs independent intrinsics")
    if args.method in {"geocalib", "anycalib"} and args.prediction != "single":
        parser.error(f"{args.method} predicts each frame independently")

    if args.method not in {"colmap", "droidcalib", "droidcalib-predict"} and args.checkpoint is None:
        parser.error(f"Specify --checkpoint for {args.method}")
    from .camera_selection import evaluate, selection_policy

    try:
        if policy := selection_policy(args, extra):
            return evaluate(args, extra, lambda trial_args, trial_extra: _run_driver(driver, trial_args, trial_extra), policy)
    except ValueError as error:
        parser.error(str(error))
    return _run_driver(driver, args, extra)


def _run_driver(driver, args, extra):
    options = ["--data_dir", str(args.data_dir.resolve()), "--output_dir", str(args.output_dir.resolve()),
               "--view_steps", args.views, "--tag", args.tag]
    if args.sequence_manifest is not None:
        options += ["--sequence_manifest", str(args.sequence_manifest.resolve())]
    if args.method in {"colmap", "droidcalib-predict"}:
        options += ["--dataset", args.dataset]
    else:
        predict = {"single": "single-pred", "multi": "multi-pred", "both": "single-pred,multi-pred"}
        modes = {"shared": "multi-optim", "independent": "single-optim", "both": "single-optim,multi-optim"}
        default_intrinsics = "independent" if args.prediction == "single" and args.method == "ours" else "shared"
        options += ["--model_type", args.method, "--checkpoint", str(args.checkpoint or "stage-1"),
                    "--pred_mode", predict[args.prediction], "--optim_mode", modes[args.intrinsics or default_intrinsics]]
        if args.config:
            options += ["--config", str(args.config.resolve())]

    import_module(driver, __package__).main([*extra, *options])
