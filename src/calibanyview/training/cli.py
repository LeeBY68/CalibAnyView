"""Compose a training recipe and run the local, distributed trainer."""

import argparse
import os
from pathlib import Path
import sys
import tempfile

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, ListConfig, OmegaConf, open_dict

from ..dependencies import geocalib_dependencies


CONFIGS = Path(__file__).parent / "configs"
LEGACY_TARGETS = {"data.": "calibanyview.training.data.",
                  "training.data.": "calibanyview.training.data.",
                  "train_utils.": "calibanyview.training.train_utils.",
                  "training.train_utils.": "calibanyview.training.train_utils.",
                  "loss.": "calibanyview.training.loss.",
                  "training.loss.": "calibanyview.training.loss."}


def _targets(value):
    if isinstance(value, DictConfig):
        target = value.get("_target_")
        if target == "vggt.models.vggt.VGGT":
            value._target_ = "calibanyview.models.CalibAnyView"
        elif isinstance(target, str):
            for old, new in LEGACY_TARGETS.items():
                if target.startswith(old):
                    value._target_ = new + target.removeprefix(old)
                    break
        for _, item in value.items_ex(resolve=False):
            _targets(item)
    elif isinstance(value, ListConfig):
        for item in value:
            _targets(item)


def compose_training(recipe, overrides=()):
    path = Path(recipe).expanduser()
    if path.is_file():
        directory = path.resolve().parent
    elif len(path.parts) == 1:
        directory = CONFIGS
        if not (directory / f"{path.stem}.yaml").is_file():
            raise FileNotFoundError(f"Unknown training config: {recipe}")
    else:
        raise FileNotFoundError(f"Training config is not a local file: {path}")
    with initialize_config_dir(config_dir=str(directory), version_base=None):
        cfg = compose(config_name=path.stem, overrides=list(overrides))
    _targets(cfg)
    return cfg


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train CalibAnyView with a local Hydra recipe")
    parser.add_argument("--config", default="paper")
    parser.add_argument("--data-root", type=Path, help="Root for the bundled paper data layout")
    parser.add_argument("--output", type=Path, required=True)
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--init", type=Path, help="Initialize model tensors from local weights")
    weights.add_argument("--resume", type=Path, help="Restore a full local training checkpoint")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--dry-run", action="store_true", help="Resolve configuration without training")
    args, overrides = parser.parse_known_args(argv)
    if any("=" not in override or override.startswith("--") for override in overrides):
        parser.error("Additional arguments must be Hydra key=value overrides")
    cfg = compose_training(args.config, overrides)
    with open_dict(cfg), open_dict(cfg.checkpoint):
        if args.data_root is not None:
            cfg.data_root = str(args.data_root.expanduser().resolve())
        output = args.output.expanduser().resolve()
        cfg.logging.log_dir = str(output)
        cfg.checkpoint.save_dir = str(output / "ckpts")
        if "path" in cfg.logging.tensorboard_writer:
            cfg.logging.tensorboard_writer.path = str(output / "tensorboard")
        if args.init or args.resume:
            cfg.checkpoint.init_checkpoint_path = str(args.init.expanduser().resolve()) if args.init else None
            cfg.checkpoint.resume_checkpoint_path = str(args.resume.expanduser().resolve()) if args.resume else None
        cfg.checkpoint.auto_resume = False
        cfg.checkpoint.require_resume_state = True
        if args.device:
            cfg.device = args.device
            if args.device == "cpu":
                cfg.distributed.backend = "gloo"
                cfg.optim.amp.enabled = False
    OmegaConf.resolve(cfg)
    if args.dry_run:
        print(OmegaConf.to_yaml(cfg, resolve=True))
        return

    import torch
    import torch.distributed as dist

    device = cfg.get("device", "cuda")
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Select --device cpu for a small local test")
    if not (cfg.checkpoint.get("init_checkpoint_path") or cfg.checkpoint.get("resume_checkpoint_path")):
        parser.error("Supply --init or --resume, or set the corresponding local checkpoint in the config")
    for key in ("init_checkpoint_path", "resume_checkpoint_path"):
        if cfg.checkpoint.get(key) and not Path(cfg.checkpoint[key]).is_file():
            parser.error(f"Invalid local checkpoint: {cfg.checkpoint[key]}")

    geocalib_dependencies()
    from .trainer import Trainer

    with tempfile.TemporaryDirectory(prefix="calibanyview-ddp-") as rendezvous:
        standalone = "RANK" not in os.environ
        excepthook = sys.excepthook
        if standalone:
            os.environ.update(RANK="0", LOCAL_RANK="0", WORLD_SIZE="1")
        try:
            if standalone:
                dist.init_process_group(cfg.distributed.backend, init_method=(Path(rendezvous) / "store").as_uri(),
                                        rank=0, world_size=1)
            if int(os.environ["RANK"]) == 0:
                output.mkdir(parents=True, exist_ok=True)
                OmegaConf.save(cfg, output / "config.yaml", resolve=True)
            Trainer(**cfg).run()
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()
            sys.excepthook = excepthook
            if standalone:
                for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
                    os.environ.pop(key, None)
