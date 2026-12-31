# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
import torch
import torch.nn as nn
from huggingface_hub import PyTorchModelHubMixin  # used for model hub
import logging

from .backbone.aggregation import CalibAnyViewBackbone
from .heads.camera_head import CameraHead
from .heads.dpt_head import DPTHead


class CalibAnyView(nn.Module, PyTorchModelHubMixin):
    def __init__(self, img_size=518, patch_size=14, embed_dim=1024,
                 enable_camera=True, enable_point=False, enable_depth=False, enable_track=False,
                 enable_uni_camera=False, uni_camera_init_from=None, flag_ba=False, enable_ba_iter=False,
                 uni_head_conf=None, uni_head_type="dpt", dpt_head_conf=None, mlp_head_conf=None,
                 aggregator_conf=None):
        super().__init__()
        if enable_point or enable_depth or enable_track or flag_ba or enable_ba_iter:
            raise ValueError("The calibration model supports camera and perspective-field heads")
        if enable_uni_camera and uni_head_type != "dpt":
            raise ValueError("The released perspective-field head is DPT")

        agg_kwargs = {
            "img_size": img_size,
            "patch_size": patch_size,
            "embed_dim": embed_dim
        }
        if aggregator_conf is not None:
            agg_kwargs.update(aggregator_conf)

        self.aggregator = CalibAnyViewBackbone(**agg_kwargs)
        actual_depth = self.aggregator.depth

        # Helper to auto-scale DPT indices if depth is non-standard
        def scale_dpt_conf(conf, depth):
            if conf is None or "intermediate_layer_idx" not in conf:
                return conf
            # If depth is not 24 (standard), we scale indices to maintain relative positions
            if depth != 24:
                indices = conf["intermediate_layer_idx"]
                logging.info(f"Aggregator depth is {depth} (standard=24). Scaling DPT indices to maintain relative depth.")
                conf = dict(conf) # Work on a copy to avoid side effects
                # Scale relative to 24-layer baseline
                conf["intermediate_layer_idx"] = [min(int(idx * (depth / 24.0)), depth - 1) for idx in indices]
            return conf

        self.camera_head = CameraHead(dim_in=2 * embed_dim) if enable_camera else None
        self.uni_camera_head = None
        if enable_uni_camera:
            dpt_kwargs = {
                "dim_in": 2 * embed_dim,
                "output_dim": 4,
                "num_conf": 1,
                "activation": "uni_cam",
                "conf_activation": "expp1",
            }
            config = dpt_head_conf if dpt_head_conf is not None else uni_head_conf
            if config:
                dpt_kwargs.update(scale_dpt_conf(dict(config), actual_depth))
            self.uni_camera_head = DPTHead(**dpt_kwargs)

        self.uni_camera_init_from = uni_camera_init_from

    def print_model_summary(self):
        """Report parameter counts by component."""
        def get_params(module):
            if module is None: return 0
            return sum(p.numel() for p in module.parameters() if p.requires_grad) / 1e6

        print("\n" + "CALIBANYVIEW COMPONENT SIZE SUMMARY".center(60, "="))

        if hasattr(self, 'aggregator') and self.aggregator:
            agg_total = get_params(self.aggregator)
            dino_params = get_params(self.aggregator.patch_embed)
            frame_params = get_params(self.aggregator.frame_blocks)
            global_params = get_params(self.aggregator.global_blocks)
            other_agg = agg_total - dino_params - frame_params - global_params

            print(f"Aggregator (Total): {agg_total:>10.2f} M")
            print(f"  ├── DINO (Backbone): {dino_params:>10.2f} M")
            print(f"  ├── Frame Blocks:    {frame_params:>10.2f} M")
            print(f"  ├── Global Blocks:   {global_params:>10.2f} M")
            print(f"  └── Other (Tokens):  {other_agg:>10.2f} M")

        heads = [
            ("Camera Head", self.camera_head),
            ("Perspective-Field Head", self.uni_camera_head),
        ]

        print("-" * 60)
        for name, head in heads:
            if head:
                print(f"{name:20}: {get_params(head):>10.2f} M")

        total = get_params(self)
        print("=" * 60)
        print(f"TOTAL TRAINABLE PARAMS: {total/1000:.3f} B ({total:.1f} M)")
        print("=" * 60 + "\n")


    def initialize_uni_camera_head(self):
        """Keep the paper recipe's initialization when its source head is disabled."""
        if self.uni_camera_head is not None and self.uni_camera_init_from is not None:
            logging.info("Initialization head '%s' is disabled", self.uni_camera_init_from)

    def load_state_dict(self, state_dict, strict=True):
        """
        Custom load_state_dict to handle 'shrunk' models.
        If the checkpoint has 24 layers but the current model has 12,
        it will automatically select a subset of layers.
        """
        curr_state_dict = self.state_dict()
        new_state_dict = {}

        # 1. Check for Aggregator layer mismatch
        # We look for aggregator.frame_blocks.N.weight to count layers in checkpoint
        def count_blocks(prefix):
            indices = set()
            for k in state_dict.keys():
                if k.startswith(prefix):
                    parts = k.split('.')
                    if len(parts) > 2 and parts[2].isdigit():
                        indices.add(int(parts[2]))
            return len(indices)

        old_depth = count_blocks("aggregator.frame_blocks")
        new_depth = len(self.aggregator.frame_blocks)

        if old_depth > 0 and old_depth != new_depth:
            logging.info(f"Aggregator depth mismatch detected: Checkpoint={old_depth}, Current={new_depth}")
            # Calculate stride, e.g., if old=24 and new=12, stride=2
            stride = old_depth // new_depth
            logging.info(f"Applying shrinking strategy: Picking every {stride}-th layer from checkpoint.")

            # Filter and remap keys
            for k, v in state_dict.items():
                if "aggregator.frame_blocks" in k or "aggregator.global_blocks" in k:
                    parts = k.split('.')
                    old_idx = int(parts[2])
                    # Only keep layers that fit the new indexing
                    if old_idx % stride == 0:
                        new_idx = old_idx // stride
                        if new_idx < new_depth:
                            new_key = ".".join(parts[:2] + [str(new_idx)] + parts[3:])
                            new_state_dict[new_key] = v
                else:
                    new_state_dict[k] = v

            # Replace the state_dict with our remapped one
            state_dict = new_state_dict
            # If we've manually remapped, we might need to be less strict about other missing keys
            # but we try to keep it strict for now to catch other errors.

        # 2. Call parent load_state_dict
        return super().load_state_dict(state_dict, strict=strict)

    def forward(self, images: torch.Tensor):
        """Predict calibration from RGB images of shape (B, S, 3, H, W)."""
        if images.ndim == 4:
            images = images.unsqueeze(0)

        aggregated_tokens_list, patch_start_idx = self.aggregator(images)

        predictions = {}

        with torch.cuda.amp.autocast(enabled=False):
            if self.camera_head is not None:
                pose_enc_list = self.camera_head(aggregated_tokens_list)
                predictions["pose_enc"] = pose_enc_list[-1]  # pose encoding of the last iteration
                predictions["pose_enc_list"] = pose_enc_list

            if self.uni_camera_head is not None:
                uni_head_result = self.uni_camera_head(
                    aggregated_tokens_list, images=images, patch_start_idx=patch_start_idx
                )
                predictions["uni_camera_fields"] = uni_head_result[0]  # [B, S, H, W, 3] -> (Up_x, Up_y, Lat)
                if len(uni_head_result) == 3:
                    # Dual confidence: (fields, conf_up, conf_lat)
                    predictions["uni_camera_conf_up"] = uni_head_result[1]
                    predictions["uni_camera_conf_lat"] = uni_head_result[2]
                    predictions["uni_camera_conf"] = uni_head_result[1]  # backward compat
                else:
                    # Single confidence: (fields, conf)
                    predictions["uni_camera_conf"] = uni_head_result[1]

        if not self.training:
            predictions["images"] = images
        return predictions

    @classmethod
    def from_pretrained(cls, model_name_or_path, map_location="cpu"):
        return cls.from_pretrained_with_args(model_name_or_path, {}, map_location)

    @classmethod
    def from_pretrained_with_args(cls, model_name_or_path, args, map_location="cpu"):
        from ..checkpoints import checkpoint_state, model_state

        state = model_state(checkpoint_state(model_name_or_path, map_location=map_location))
        model = cls(**args)
        missing, unexpected = model.load_state_dict(state, strict=False)
        logging.info("Weights: %s missing and %s extra keys", len(missing), len(unexpected))
        return model
