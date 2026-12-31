"""Single-image predictors and their shared benchmark pipeline."""

import time
import torch
import inspect
import numpy as np
import torch.nn.functional as F
from omegaconf import OmegaConf, open_dict
from pathlib import Path

from ...checkpoints import model_config
from ...dependencies import geocalib_dependencies

geocalib_dependencies()


def _cuda_sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()

from siclib.models.base_model import BaseModel
from siclib.models import get_model
from siclib.utils.conversions import rad2deg
from siclib.geometry.camera import camera_models

from ...models import CalibAnyView
from ..baselines import load_vggt_baseline
from calibanyview.models.image_preprocessing import load_and_preprocess_images
from calibanyview.geometry.pose_encoding import pose_encoding_to_extri_intri

class VGGTCameraBaseline(BaseModel):
    """Adapt VGGT's camera-head estimates to the GeoCalib evaluation interface."""
    default_conf = {
        "model_path": None,
        "config_path": None,
        "device": "cuda",
        "use_amp": True,
        "use_dataset_image": True,
    }

    def _init(self, conf):
        self.device = conf.device
        print(f"Loading VGGT model from {conf.model_path}")

        path = Path(conf.model_path)
        config = conf.get("config_path")
        final_conf = conf
        if config or any((parent / "config.yaml").is_file() for parent in (path.parent, path.parent.parent)):
            final_conf = OmegaConf.merge(model_config(path, config), conf)

        model_args = OmegaConf.to_container(final_conf, resolve=True)
        sig = inspect.signature(CalibAnyView.__init__)
        model_args = {k: v for k, v in model_args.items() if k in sig.parameters}

        self.model = load_vggt_baseline(conf.model_path, model_args, self.device)

        if self.device == "cuda" and torch.cuda.is_available():
            major_cc = torch.cuda.get_device_capability()[0]
            self.dtype = torch.bfloat16 if major_cc >= 8 else torch.float16
        else:
            self.dtype = torch.float32
        self._times_total = []
        self._peaks_total = []  # GPU peak memory (MB) per image, warmup skipped
        self._warmup_done = False

    def _forward(self, data):
        """Return camera predictions at the network input resolution."""
        mode = data.get("mode", "")
        if isinstance(mode, (list, tuple)):
            mode = mode[0]

        if mode == "crop_square":
            images = load_and_preprocess_images(data["path"], mode="crop").to(self.device)
        elif self.conf.use_dataset_image:
            images = data["image"].to(self.device).float()
        else:
            paths = data["path"]
            images = load_and_preprocess_images(paths).to(self.device)

        Hi, Wi = images.shape[-2], images.shape[-1]

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        _cuda_sync()
        t0 = time.perf_counter()
        if "original_image_size" in data:
            ois = data["original_image_size"]
            ois0 = ois[0] if hasattr(ois, "__len__") and len(ois) > 0 and hasattr(ois[0], "__len__") else ois
            try:
                W_orig, H_orig = int(ois0[0]), int(ois0[1])
                print(f"[image size] before resize: H={H_orig}, W={W_orig}  →  after resize: H={Hi}, W={Wi}  (shape={tuple(images.shape)})")
            except Exception:
                print(f"[image size] before resize: {ois}  →  after resize: H={Hi}, W={Wi}  (shape={tuple(images.shape)})")
        else:
            print(f"[image size] after resize: H={Hi}, W={Wi}  (shape={tuple(images.shape)})  [original_image_size not in data]")

        if self.conf.use_amp and self.device == "cuda":
            with torch.cuda.amp.autocast(dtype=self.dtype):
                preds = self.model(images)
        else:
            preds = self.model(images)

        _cuda_sync()
        elapsed = time.perf_counter() - t0
        peak_mb = (torch.cuda.max_memory_allocated() / 1024 ** 2
                   if torch.cuda.is_available() else 0.0)
        if self._warmup_done:
            self._times_total.append(elapsed)
            self._peaks_total.append(peak_mb)
        else:
            self._warmup_done = True

        # Extract intrinsic from pose encoding
        pose_enc = preds["pose_enc"] # [B, 1, 9]
        if pose_enc.ndim == 4:
           pose_enc = pose_enc[:, -1]

        _, intrinsic = pose_encoding_to_extri_intri(pose_enc, (Hi, Wi))

        fx = intrinsic[..., 0, 0]
        fy = intrinsic[..., 0, 0]
        cx = intrinsic[..., 0, 2]
        cy = intrinsic[..., 1, 2]

        cam_params = torch.stack([
            torch.full_like(fx, Wi),
            torch.full_like(fx, Hi),
            fx, fy, cx, cy
        ], dim=-1)

        if cam_params.ndim == 3: cam_params = cam_params.squeeze(1)

        return {
            "camera": cam_params,
        }

    def loss(self, pred, data):
        return {}, {}


class CalibAnyViewFields(BaseModel):
    """Adapt CalibAnyView perspective fields to the GeoCalib evaluation interface."""
    default_conf = {
        "model_path": None,
        "config_path": None,
        "device": "cuda",
        "use_amp": True,
        "use_dataset_image": True,
    }

    def _init(self, conf):
        self.device = conf.device
        print(f"Loading CalibAnyView model from {conf.model_path}")

        path = Path(conf.model_path)
        config = conf.get("config_path")
        final_conf = conf
        if config or any((parent / "config.yaml").is_file() for parent in (path.parent, path.parent.parent)):
            final_conf = OmegaConf.merge(model_config(path, config), conf)

        model_args = OmegaConf.to_container(final_conf, resolve=True)
        sig = inspect.signature(CalibAnyView.__init__)
        model_args = {k: v for k, v in model_args.items() if k in sig.parameters}

        # Ensure enable_uni_camera is True as it's required for this wrapper
        model_args["enable_uni_camera"] = True
        # Fair-comparison footprint: only uni_camera_head is consumed (its fields feed the LM
        # optimizer). The training config typically has enable_camera/depth/point/track set
        # and FLOPs without being used. Override training-side values to False, but respect
        # any explicit CLI override (e.g. `model.predictor.enable_camera=true`).
        for _k in ("enable_camera", "enable_depth", "enable_point", "enable_track"):
            if _k not in conf:  # not given by CLI -> ignore training-config value
                model_args[_k] = False

        self.model = CalibAnyView.from_pretrained_with_args(
            conf.model_path, model_args, map_location="cpu"
        ).to(self.device).eval()

        if self.device == "cuda" and torch.cuda.is_available():
            major_cc = torch.cuda.get_device_capability()[0]
            self.dtype = torch.bfloat16 if major_cc >= 8 else torch.float16
        else:
            self.dtype = torch.float32

    def _forward(self, data):
        mode = data.get("mode", "")
        if isinstance(mode, (list, tuple)):
            mode = mode[0]

        if mode == "crop_square":
            images = load_and_preprocess_images(data["path"], mode="crop").to(self.device)
        elif self.conf.use_dataset_image:
            images = data["image"].to(self.device).float()
        else:
            paths = data["path"]
            images = load_and_preprocess_images(paths).to(self.device)

        target_h, target_w = images.shape[-2:]

        if self.conf.use_amp and self.device == "cuda":
            with torch.cuda.amp.autocast(dtype=self.dtype):
                preds = self.model(images)
        else:
            preds = self.model(images)

        output = {}
        if "uni_camera_fields" in preds:
            fields = preds["uni_camera_fields"].float()
            if fields.ndim == 5:
                fields = fields[:, -1]
            fields = fields.permute(0, 3, 1, 2)
            # [Original]
            fields = F.interpolate(fields, size=(target_h, target_w), mode="bilinear", align_corners=False)
            output["up_field"] = fields[:, :2, :, :]
            output["latitude_field"] = fields[:, 2:, :, :]

        if "uni_camera_conf" in preds:
            conf = preds["uni_camera_conf"].float()
            if conf.ndim == 4:
                conf = conf[:, -1]
            conf = conf.unsqueeze(1)
            conf = F.interpolate(conf, size=(target_h, target_w), mode="bilinear", align_corners=False)
            conf = (conf - 1.0) / conf.clamp(min=1e-6)
            output["up_confidence"] = conf.squeeze(1)
            output["latitude_confidence"] = conf.squeeze(1)

        return output

    def loss(self, pred, data):
        return {}, {}

# ──────────────────────────────────────────────────────────────────────────
#
# BACKGROUND:
#   The training-side dataset preprocessing `training/data/base_dataset.py::
#   process_one_image` (used when `use_flexible_res: False`) applies a
#   pixel_center ±0.5 correction + safe_bound=4 + strict integer crop that
#   leaves a subpixel residue in the intrinsic. For 640×640 raw → 518×518
#   target, cx ends at 259.908 rather than 259.000.
#
#   The eval-side siclib SimpleDataset uses `camera.scale()` (simple
#   multiplication, no pixel_center correction), producing cx=259.000
#   exactly for both `crop_and_resize` and `crop_square` modes.
#
#   CalibAnyView trained on `use_flexible_res: False` learns to emit PF encoding
#   ~0.12% fx error, ~0.087° pitch error, ~1e-4 k1 error (A/B on GT PF:
#   these all drop by 10³–10⁴× when LM is initialized with cx=259.908).
#
# COMPENSATION:
#   `_compute_training_cx` reverse-engineers `process_one_image` given raw
#   image size and preprocessing config — completely deterministic, no GT
#   camera params needed. Feed the result to LM init to close the gap.
#
# CONTROL:
#   `CalibAnyViewWithGeoOpt.default_conf["use_train_cx_init"]` — default False
#   preserves the original eval behavior. Set True (or pass CLI override
#   `model.use_train_cx_init=true`) for checkpoints trained with
#   `use_flexible_res: False`. For checkpoints trained with
#   `use_flexible_res: True` (or a future retrain with pixel_center=False
#   matches eval.
# ──────────────────────────────────────────────────────────────────────────
import math
from contextlib import contextmanager


def _compute_training_cx(orig_w: int, orig_h: int,
                         target: int = 518, safe_bound: int = 4,
                         axis: str = "w") -> float:
    """Reverse-engineer training's `process_one_image` output cx / cy.

    Mirrors `training/data/base_dataset.py::process_one_image` +
    `training/data/dataset_util.py::resize_image_depth_and_intrinsic` +
    `crop_image_depth_and_intrinsic_by_pp` for the val path
    (rescale_aug=False, training=False, aug_scale=False).

    Assumptions:
      - Raw principal point at (orig_w/2, orig_h/2) — true for all four
        training datasets (openpano/openpano_radial/openpano_mv/panshot_v3
        write `px = raw_w/2, py = raw_h/2` in dataset code).
      - Landscape-check disabled (`landscape_check: False` in default_dataset.yaml).

    Args:
        orig_w, orig_h: raw image size.
        target: preprocessed image size (default 518).
        safe_bound: `safe_bound` param passed to resize helper (default 4).
        axis: "w" -> compute cx from orig_w; "h" -> compute cy from orig_h.

    Returns:
        cx (or cy) as would appear in `batch["intrinsics"]` after training's
        `process_one_image`. Matches empirical 259.908 for 640×640 → 518.
    """
    orig = orig_w if axis == "w" else orig_h
    raw_pp = orig / 2.0
    # Step 2: resize with pixel_center=True + scale = (target + safe_bound) / max_side
    scale = (target + safe_bound) / max(orig_w, orig_h)
    pp_after_resize = (raw_pp + 0.5) * scale - 0.5
    # Step 3: strict crop to target — start = floor(pp) - floor(target/2)
    start = math.floor(pp_after_resize) - math.floor(target / 2)
    return pp_after_resize - start


@contextmanager
def _train_cx_init_context(cx: float, cy: float):
    """Monkey-patch `get_trivial_estimation` to override cx/cy after init.

    LM never touches cx/cy in the delta (see lm_optimizer.py: focal_delta_dims,
    dist_delta_dims, gravity_delta_dims — no pp entry). Injecting the correct
    cx/cy at init is therefore equivalent to running LM with fixed-but-correct
    principal point. No LM math changes.
    """
    from siclib.models.optimization import utils as _init_utils
    orig = _init_utils.get_trivial_estimation

    def _patched(data, camera_model):
        cam, grav = orig(data, camera_model)
        cx_t = torch.tensor([cx], device=cam._data.device, dtype=cam._data.dtype)
        cy_t = torch.tensor([cy], device=cam._data.device, dtype=cam._data.dtype)
        # Camera._data layout: [W, H, fx, fy, cx, cy, k1_or_0, k2_or_0]
        cam._data[..., 4] = cx_t
        cam._data[..., 5] = cy_t
        return cam, grav

    _init_utils.get_trivial_estimation = _patched
    try:
        yield
    finally:
        _init_utils.get_trivial_estimation = orig


class CalibAnyViewWithGeoOpt(BaseModel):
    """Estimate intrinsics and gravity from CalibAnyView fields using the GeoCalib optimizer."""
    default_conf = {
        "predictor": {},
        "optimizer": {
            "name": "optimization.lm_optimizer",
            "camera_model": "pinhole",
            "num_steps": 30,
            "early_stop": True,
            "verbose": False,
        },
        # compensate for use_flexible_res=False training (0.9 px cx shift).
        "use_train_cx_init": False,
        # process_one_image params (only read when use_train_cx_init=True)
        "train_cx_target": 518,
        "train_cx_safe_bound": 4,
    }

    def _init(self, conf):
        self.field_predictor = CalibAnyViewFields(conf.predictor)
        self.optimizer = get_model(conf.optimizer["name"])(conf.optimizer)
        self._use_train_cx_init = bool(conf.get("use_train_cx_init", False))
        self._train_cx_target = int(conf.get("train_cx_target", 518))
        self._train_cx_safe_bound = int(conf.get("train_cx_safe_bound", 4))
        if self._use_train_cx_init:
            print(f"[CalibAnyViewWithGeoOpt] use_train_cx_init=True — LM init cx/cy "
                  f"will be reverse-engineered from `original_image_size` "
                  f"(target={self._train_cx_target}, "
                  f"safe_bound={self._train_cx_safe_bound}). "
                  f"For checkpoints trained with `use_flexible_res: False`.")
        self._times_fields = []
        self._times_lm = []
        # GPU peak memory (MB), warmup skipped:
        #   _peaks_fields : peak during CalibAnyView field prediction
        #   _peaks_lm   : peak during the LM optimizer step (field outputs are still allocated,
        #                 i.e. counted as baseline — reflects the realistic peak of this stage)
        #   _peaks_total: max(peak_fields, peak_lm) -- conservative end-to-end estimate
        self._peaks_fields = []
        self._peaks_lm = []
        self._peaks_total = []
        self._warmup_done = False

    def _resolve_train_cxcy(self, data) -> tuple[float | None, float | None]:
        """Compute the expected (cx, cy) after training's process_one_image.

        Returns (None, None) when disabled or when original_image_size is not
        available (defensive fallback = original LM behavior).
        """
        if not self._use_train_cx_init:
            return None, None
        ois = data.get("original_image_size")
        if ois is None:
            return None, None
        # ois is (B, 2) [W, H] per siclib convention. Batch B is typically 1 at eval.
        try:
            if hasattr(ois, "tolist"):
                ois_list = ois.tolist()
            else:
                ois_list = list(ois)
            # Unpack first batch entry (assume shared preprocessing per batch)
            first = ois_list[0] if hasattr(ois_list[0], "__len__") else ois_list
            orig_w, orig_h = int(first[0]), int(first[1])
        except Exception as e:
            print(f"[CalibAnyViewWithGeoOpt] use_train_cx_init: could not read "
                  f"original_image_size ({e!r}); falling back to LM default.")
            return None, None
        cx = _compute_training_cx(orig_w, orig_h,
                                  self._train_cx_target,
                                  self._train_cx_safe_bound, axis="w")
        cy = _compute_training_cx(orig_w, orig_h,
                                  self._train_cx_target,
                                  self._train_cx_safe_bound, axis="h")
        return cx, cy

    def _forward(self, data):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        _cuda_sync()
        t0 = time.perf_counter()

        field_predictions = self.field_predictor(data)

        _cuda_sync()
        t1 = time.perf_counter()
        peak_fields = (torch.cuda.max_memory_allocated() / 1024 ** 2
                     if torch.cuda.is_available() else 0.0)

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        opt_input = field_predictions

        # a context that overrides cx/cy in the initial camera. Disabled or
        # missing original_image_size → falls through to original behavior
        # (LM assumes cx=W/2, cy=H/2 unchanged).
        cx_train, cy_train = self._resolve_train_cxcy(data)
        if cx_train is not None and cy_train is not None:
            with _train_cx_init_context(cx_train, cy_train):
                opt_out = self.optimizer(opt_input)
        else:
            opt_out = self.optimizer(opt_input)

        _cuda_sync()
        t2 = time.perf_counter()
        peak_lm = (torch.cuda.max_memory_allocated() / 1024 ** 2
                   if torch.cuda.is_available() else 0.0)

        if self._warmup_done:
            self._times_fields.append(t1 - t0)
            self._times_lm.append(t2 - t1)
            self._peaks_fields.append(peak_fields)
            self._peaks_lm.append(peak_lm)
            self._peaks_total.append(max(peak_fields, peak_lm))
        else:
            self._warmup_done = True

        if "camera" in opt_out:
            cam_tensor = opt_out["camera"]._data
            opt_out["camera"] = cam_tensor

        if "gravity" in opt_out:
            grav_tensor = opt_out["gravity"]._data
            opt_out["gravity"] = grav_tensor

        return {**field_predictions, **opt_out}

    def loss(self, pred, data):
        return {}, {}

from siclib.eval.simple_pipeline import SimplePipeline

class SingleViewCalibrationPipeline(SimplePipeline):
    """Base class for single-image calibration evaluation."""
    default_conf = {
        "data": {
            "name": "simple_dataset",
            "dataset_dir": "",
            "test_img_dir": "${.dataset_dir}/images",
            "test_csv": "${.dataset_dir}/images.csv",
            "preprocessing": {
                "mode": "crop_and_resize",
                "resize": 518,
                "edge_divisible_by": 14,
            },
            "test_batch_size": 1,
            "max_num_images": None,
        },
        "model": {
            "predictor": {
                "model_path": None,
            },
            "optimizer": {
                "num_steps": 30,
                "early_stop": True,
                "camera_model": "pinhole",
            }
        },
        "eval": {
            "thresholds": [1, 5, 10],
            "pixel_thresholds": [0.5, 1, 3, 5],
            "num_vis": 5,
            "verbose": True,
        },
    }

    def _init(self, conf):
        with open_dict(conf):
            if "url" not in conf:
                conf.url = None

            if hasattr(conf.data, "dataset_dir") and Path(conf.data.dataset_dir).exists():
                conf.url = None
        super()._init(conf)

        cam_model_name = conf.model.optimizer.get("camera_model", "pinhole")
        BaseCamClass = camera_models[cam_model_name]

        class CameraSwitcher(BaseCamClass):
            def undo_scale_crop(self, data):
                mode = data.get("mode")
                # Handle both single string and list of strings from DataLoader
                if isinstance(mode, (list, tuple)):
                    mode = mode[0]

                if mode in ("crop_and_resize", "crop_square"):
                    return self.undo_crop_and_resize(data)
                return super().undo_scale_crop(data)

        self.CameraModel = CameraSwitcher

    @classmethod
    def get_dataloader(cls, data_conf=None, batch_size=None):
        """Returns a data loader with samples for each eval datapoint"""
        data_conf = data_conf or cls.default_conf["data"]

        if batch_size is not None:
            data_conf["test_batch_size"] = batch_size

        from siclib.datasets import get_dataset
        dataset_obj = get_dataset(data_conf["name"])(data_conf)

        original_get_dataset = dataset_obj.get_dataset
        def limited_get_dataset(split):
            ds = original_get_dataset(split)
            if "max_num_images" in data_conf and data_conf["max_num_images"] is not None:
                num = data_conf["max_num_images"]
                if hasattr(ds, "infos"):
                    ds.infos = ds.infos[:num]
                if hasattr(ds, "parameters"):
                    ds.parameters = ds.parameters[:num]
                if hasattr(ds, "gravity"):
                    ds.gravity = ds.gravity[:num]
                print(f"Limiting {split} dataset to first {len(ds)} samples.")
            return ds

        dataset_obj.get_dataset = limited_get_dataset

        return dataset_obj.get_data_loader("test", shuffle=False)

import json

def print_eval_table(s, experiment_dir, ds_name=None):
    try:
        display_name = ds_name if ds_name else experiment_dir.name
        sep = "┃"
        headers = [
            "dataset", sep,
            "mean_roll", "med_roll", sep, "auc_roll@1", "auc_roll@5", "auc_roll@10", sep,
            "mean_pitch", "med_pitch", sep, "auc_pitch@1", "auc_pitch@5", "auc_pitch@10", sep,
            "mean_vfov", "med_vfov", sep, "auc_vfov@1", "auc_vfov@5", "auc_vfov@10", sep,
            "mean_ae", "med_ae", sep,
            "mean_re", "med_re"
        ]
        table_row = [
            display_name, sep,
            s.get("mean_roll_error", 0), s.get("median_roll_error", 0), sep,
            s.get("auc_roll_error@1", 0), s.get("auc_roll_error@5", 0), s.get("auc_roll_error@10", 0), sep,
            s.get("mean_pitch_error", 0), s.get("median_pitch_error", 0), sep,
            s.get("auc_pitch_error@1", 0), s.get("auc_pitch_error@5", 0), s.get("auc_pitch_error@10", 0), sep,
            s.get("mean_ac_vfov_error", 0), s.get("median_ac_vfov_error", 0), sep,
            s.get("auc_ac_vfov_error@1", 0), s.get("auc_ac_vfov_error@5", 0), s.get("auc_ac_vfov_error@10", 0), sep,
            s.get("mean_ac_ang_error", 0), s.get("median_ac_ang_error", 0), sep,
            s.get("mean_ac_reproj_error", 0), s.get("median_ac_reproj_error", 0)
        ]

        csv_header = ",".join(headers)
        csv_row = ",".join([str(x) for x in table_row])

        md_header = "| " + " | ".join(headers) + " |"
        md_divider = "| " + " | ".join(["---" if h != sep else sep for h in headers]) + " |"
        md_row = "| " + " | ".join([str(x) for x in table_row]) + " |"

        print("\nTable Row (CSV format - for Excel/Sheets):")
        print(csv_header)
        print(csv_row)

        print("\nTable Row (Markdown format - for Docs/Notion):")
        print(md_header)
        print(md_divider)
        print(md_row)

        summary_path = experiment_dir / "summaries.json"

        if summary_path.exists():
            with open(summary_path, "r") as f:
                summary_data = json.load(f)
        else:
            summary_data = s.copy()

        summary_data["table_csv_row"] = csv_row
        summary_data["table_md_row"] = md_row

        summary_data["table_csv_full"] = f"{csv_header}\n{csv_row}"
        summary_data["table_md_full"] = f"{md_header}\n{md_divider}\n{md_row}"

        with open(summary_path, "w") as f:
            json.dump(summary_data, f, indent=4)
        print(f"\nResults also saved to {summary_path}")

    except Exception as e:
        print(f"Could not generate table row: {e}")
