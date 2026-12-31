"""Run the GeoCalib single-image evaluation pipeline with local inputs."""

import argparse
import json
from pathlib import Path

from omegaconf import OmegaConf, open_dict
import torch

from ...dependencies import geocalib_dependencies


DATASETS = ("stanford2d3d", "tartanair", "megadepth")


def _predictor_config(conf):
    """Read the legacy model.vggt settings under their shared predictor name."""
    model = conf.get("model", {})
    if "vggt" in model:
        legacy = model.pop("vggt")
        model["predictor"] = OmegaConf.merge(legacy, model.get("predictor", {}))
    return conf


@torch.no_grad()
def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate independent images with the GeoCalib pipeline")
    parser.add_argument("--datasets", required=True, help="Comma-separated names: " + ", ".join(DATASETS))
    parser.add_argument("--data-dir", type=Path, help="Dataset root when running one dataset")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--weights", "--checkpoint", type=Path)
    parser.add_argument("--config", type=Path, help="Training model config beside or separate from the weights")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--conf", type=Path, help="Local pipeline overrides in YAML")
    parser.add_argument("--tag")
    parser.add_argument("--use-vggt", "--use_vggt", action="store_true")
    parser.add_argument("--use_camera_head", dest="use_vggt", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--crop_square", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--overwrite_eval", action="store_true")
    parser.add_argument("dotlist", nargs="*")
    args = parser.parse_intermixed_args(argv)
    datasets = [x.strip() for x in args.datasets.split(",")]
    if unknown := set(datasets) - set(DATASETS):
        parser.error(f"Unknown datasets: {sorted(unknown)}")
    if args.data_dir and len(datasets) != 1:
        parser.error("Use --data-dir for one dataset or put per-dataset roots in --conf")
    dotlist = _predictor_config(OmegaConf.from_dotlist(args.dotlist))
    supplied = OmegaConf.load(args.conf) if args.conf else OmegaConf.create({})

    geocalib_dependencies()
    from .pipeline import CalibAnyViewWithGeoOpt, SingleViewCalibrationPipeline, VGGTCameraBaseline, print_eval_table

    root = args.output_dir.resolve() / "single_view"
    summaries = {}
    for dataset in datasets:
        config = _predictor_config(supplied.get(dataset, supplied))
        conf = OmegaConf.merge(SingleViewCalibrationPipeline.default_conf, config, dotlist)
        if conf.data.get("num_workers") == 0:
            with open_dict(conf.data):
                conf.data.prefetch_factor = None
        if args.data_dir:
            conf.data.dataset_dir = str(args.data_dir.resolve())
        if not conf.data.dataset_dir or not Path(conf.data.dataset_dir).is_dir():
            parser.error(f"Provide the local dataset root for {dataset}")
        predictor = conf.model.predictor
        with open_dict(predictor):
            if args.weights:
                predictor.model_path = str(args.weights.resolve())
            if args.config:
                predictor.config_path = str(args.config.resolve())
            predictor.device = args.device
        with open_dict(conf):
            conf.url = None
        checkpoint = predictor.get("model_path")
        if not checkpoint or not Path(checkpoint).expanduser().is_file():
            parser.error(f"Provide local model weights for {dataset}")
        predictor.model_path = str(Path(checkpoint).expanduser().resolve())
        if args.crop_square:
            with open_dict(conf.data):
                conf.data.preprocessing.mode = "crop_square"

        tag = args.tag or ("vggt" if args.use_vggt else "calibanyview")
        if Path(tag).name != tag or tag in {".", ".."}:
            parser.error("--tag must be a single directory name")
        out = root / dataset / tag
        summary = out / "summaries.json"
        if summary.is_file() and not (args.overwrite or args.overwrite_eval):
            with summary.open() as f:
                summaries[dataset] = json.load(f)
            continue
        model = VGGTCameraBaseline(predictor) if args.use_vggt else CalibAnyViewWithGeoOpt(conf.model)
        pipe = SingleViewCalibrationPipeline(conf)
        if args.use_vggt:
            pipe.export_keys = ["camera"]
        out.mkdir(parents=True, exist_ok=True)
        result, _, _ = pipe.run(out, model=model, overwrite=args.overwrite, overwrite_eval=args.overwrite_eval)
        print_eval_table(result, out, ds_name=dataset)
        summaries[dataset] = result
    root.mkdir(parents=True, exist_ok=True)
    (root / "results_summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
