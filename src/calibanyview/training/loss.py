# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import gc
import torch
import torch.nn.functional as F
import torch.distributed as dist

from dataclasses import dataclass
from calibanyview.geometry.pose_encoding import extri_intri_to_pose_encoding, pose_encoding_to_extri_intri
from calibanyview.training.train_utils.general import check_and_fix_inf_nan
from .train_utils.pose_metrics import se3_to_relative_pose_error
from math import ceil, floor

@dataclass(eq=False)
class MultitaskLoss(torch.nn.Module):
    """Supervise the camera and perspective-field heads."""

    def __init__(self, camera=None, uni_camera=None, **kwargs):
        super().__init__()
        self.camera = camera
        self.uni_camera = uni_camera
        if self.uni_camera is not None and self.uni_camera.get("use_optimizer", False):
            from siclib.models.optimization.lm_optimizer import LMOptimizer

            opt_conf = self.uni_camera.get("optimizer_conf", {"num_steps": 10, "verbose": False})
            self.uni_cam_optimizer = LMOptimizer(opt_conf).to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))

    def forward(self, predictions, batch, model=None, phase=None):
        total_loss = 0
        loss_dict = {}

        def is_frozen(module_name):
            if model is None:
                return False

            # Handle DDP wrapper
            raw_model = model.module if hasattr(model, 'module') else model
            module = getattr(raw_model, module_name, None)

            if module is None:
                return True

            for param in module.parameters():
                if param.requires_grad:
                    return False
            return True

        if "pose_enc_list" in predictions and not is_frozen("camera_head"):
            camera_loss_dict = compute_camera_loss(predictions, batch, **self.camera)
            camera_loss = camera_loss_dict["loss_camera"] * self.camera["weight"]
            total_loss = total_loss + camera_loss
            loss_dict.update(camera_loss_dict)

        # Unified Camera head loss (Up-field, Latitude-field)
        if "uni_camera_fields" in predictions and self.uni_camera is not None and "up_fields" in batch and not is_frozen("uni_camera_head"):
            optimizer = getattr(self, 'uni_cam_optimizer', None)
            uni_cam_loss_dict = compute_uni_camera_loss(predictions, batch, optimizer=optimizer, **self.uni_camera)
            uni_cam_loss = uni_cam_loss_dict["loss_uni_cam_conf"] + uni_cam_loss_dict["loss_uni_cam_reg"]

            # Add optimization losses if they exist
            if "loss_opt_total" in uni_cam_loss_dict:
                opt_weight = self.uni_camera.get("opt_weight", 1.0)
                uni_cam_loss = uni_cam_loss + uni_cam_loss_dict["loss_opt_total"] * opt_weight

            uni_cam_loss = uni_cam_loss * self.uni_camera["weight"]
            total_loss = total_loss + uni_cam_loss
            loss_dict.update(uni_cam_loss_dict)

        loss_dict["objective"] = total_loss

        if (phase in ['val', 'train']) and (not dist.is_initialized() or dist.get_rank() == 0):
            with torch.no_grad():
                if "pose_enc_list" in predictions:
                    pose_metrics = compute_pose_eval_metrics(predictions['pose_enc'], batch, **self.camera)
                    if pose_metrics is not None:
                        for k, v in pose_metrics.items():
                            loss_dict[f"eval/pose/{k}"] = float(v)
                    # safe_update_metrics(loss_dict, "eval/pose", pose_metrics)
                if "uni_camera_fields" in predictions and "up_fields" in batch:
                    uni_cam_metrics = compute_uni_camera_eval_metrics(predictions['uni_camera_fields'], batch)
                    if uni_cam_metrics is not None:
                        for k, v in uni_cam_metrics.items():
                            loss_dict[f"eval/uni_cam/{k}"] = float(v)

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return loss_dict



def compute_camera_loss(
    pred_dict,              # predictions dict, contains pose encodings
    batch_data,             # ground truth and mask batch dict
    loss_type="l1",         # "l1" or "l2" loss
    gamma=0.6,              # temporal decay weight for multi-stage training
    pose_encoding_type="absT_quaR_FoV",
    weight_trans=1.0,       # weight for translation loss
    weight_rot=1.0,         # weight for rotation loss
    weight_focal=0.5,       # weight for focal length loss
    **kwargs
):
    # List of predicted pose encodings per stage
    pred_pose_encodings = pred_dict['pose_enc_list']
    # Binary mask for valid points per frame (B, N, H, W)
    point_masks = batch_data['point_masks']
    # Only consider frames with enough valid points (>100)
    valid_frame_mask = point_masks[:, 0].sum(dim=[-1, -2]) > 100
    # Number of prediction stages
    n_stages = len(pred_pose_encodings)

    # Get ground truth camera extrinsics and intrinsics
    gt_extrinsics = batch_data['extrinsics']
    gt_intrinsics = batch_data['intrinsics']
    image_hw = batch_data['images'].shape[-2:]

    # Encode ground truth pose to match predicted encoding format
    gt_pose_encoding = extri_intri_to_pose_encoding(
        gt_extrinsics, gt_intrinsics, image_hw, pose_encoding_type=pose_encoding_type
    )

    # Initialize loss accumulators for translation, rotation, focal length
    total_loss_T = total_loss_R = total_loss_FL = 0

    # Compute loss for each prediction stage with temporal weighting
    for stage_idx in range(n_stages):
        # Later stages get higher weight (gamma^0 = 1.0 for final stage)
        stage_weight = gamma ** (n_stages - stage_idx - 1)
        pred_pose_stage = pred_pose_encodings[stage_idx]

        if valid_frame_mask.sum() == 0:
            # If no valid frames, set losses to zero to avoid gradient issues
            loss_T_stage = (pred_pose_stage * 0).mean()
            loss_R_stage = (pred_pose_stage * 0).mean()
            loss_FL_stage = (pred_pose_stage * 0).mean()
        else:
            # Only consider valid frames for loss computation
            loss_T_stage, loss_R_stage, loss_FL_stage = camera_loss_single(
                pred_pose_stage[valid_frame_mask].clone(),
                gt_pose_encoding[valid_frame_mask].clone(),
                loss_type=loss_type
            )
        # Accumulate weighted losses across stages
        total_loss_T += loss_T_stage * stage_weight
        total_loss_R += loss_R_stage * stage_weight
        total_loss_FL += loss_FL_stage * stage_weight

        # store last pose loss
        if stage_idx == n_stages - 1:
            last_loss_T = loss_T_stage
            last_loss_R = loss_R_stage
            last_loss_FL = loss_FL_stage

    # Average over all stages
    avg_loss_T = total_loss_T / n_stages
    avg_loss_R = total_loss_R / n_stages
    avg_loss_FL = total_loss_FL / n_stages

    # Compute total weighted camera loss
    total_camera_loss = (
        avg_loss_T * weight_trans +
        avg_loss_R * weight_rot +
        avg_loss_FL * weight_focal
    )
    total_camera_loss_baseline = (
        last_loss_T * weight_trans +
        last_loss_R * weight_rot
        # + loss_FL * weight_focal
    )

    # Return loss dictionary with individual components
    return {
        "loss_camera": total_camera_loss,
        "loss_T": avg_loss_T,
        "loss_R": avg_loss_R,
        "loss_FL": avg_loss_FL,
        "loss_camera_baseline": total_camera_loss_baseline,
        "loss_T_baseline": last_loss_T,
        "loss_R_baseline": last_loss_R,
    }



def camera_loss_single(pred_pose_enc, gt_pose_enc, loss_type="l1"):
    """
    Computes translation, rotation, and focal loss for a batch of pose encodings.

    Args:
        pred_pose_enc: (N, D) predicted pose encoding
        gt_pose_enc: (N, D) ground truth pose encoding
        loss_type: "l1" (abs error) or "l2" (euclidean error)
    Returns:
        loss_T: translation loss (mean)
        loss_R: rotation loss (mean)
        loss_FL: focal length/intrinsics loss (mean)

    NOTE: The paper uses smooth l1 loss, but we found l1 loss is more stable than smooth l1 and l2 loss.
        So here we use l1 loss.
    """
    if loss_type == "l1":
        # Translation: first 3 dims; Rotation: next 4 (quaternion); Focal/Intrinsics: last dims
        loss_T = (pred_pose_enc[..., :3] - gt_pose_enc[..., :3]).abs()
        loss_R = (pred_pose_enc[..., 3:7] - gt_pose_enc[..., 3:7]).abs()
        loss_FL = (pred_pose_enc[..., 7:] - gt_pose_enc[..., 7:]).abs()
    elif loss_type == "l2":
        # L2 norm for each component
        loss_T = (pred_pose_enc[..., :3] - gt_pose_enc[..., :3]).norm(dim=-1, keepdim=True)
        loss_R = (pred_pose_enc[..., 3:7] - gt_pose_enc[..., 3:7]).norm(dim=-1)
        loss_FL = (pred_pose_enc[..., 7:] - gt_pose_enc[..., 7:]).norm(dim=-1)
    elif loss_type == "l1_q":
        # Translation: first 3 dims; Rotation: next 4 (quaternion); Focal/Intrinsics: last dims
        loss_T = (pred_pose_enc[..., :3] - gt_pose_enc[..., :3]).abs()
        q_pred = F.normalize(pred_pose_enc[..., 3:7], dim=-1)
        q_gt = F.normalize(gt_pose_enc[..., 3:7], dim=-1)
        loss_R = 1 - (q_pred * q_gt).sum(-1).abs()
        loss_FL = (pred_pose_enc[..., 7:] - gt_pose_enc[..., 7:]).abs()
    elif loss_type == "geom_loss":
        # Translation: first 3 dims; Rotation: next 4 (quaternion); Focal/Intrinsics: last dims
        pred_q = pred_pose_enc[..., 3:7]
        gt_q   = gt_pose_enc[..., 3:7]
        pred_q = pred_q / pred_q.norm(dim=-1, keepdim=True)
        gt_q   = gt_q / gt_q.norm(dim=-1, keepdim=True)
        dot = torch.sum(pred_q * gt_q, dim=-1).abs()
        dot = torch.clamp(dot, -1.0 + 1e-6, 1.0 - 1e-6)
        loss_R = 2 * torch.acos(torch.abs(dot))

        loss_T = torch.norm(pred_pose_enc[..., :3] - gt_pose_enc[..., :3], dim=-1)
        loss_FL = torch.abs(pred_pose_enc[..., 7:] - gt_pose_enc[..., 7:])
    elif loss_type == "rel_geom_loss":
        ref_index = 0
        jj_all = torch.arange(pred_pose_enc.shape[1], device=pred_pose_enc.device)
        mask = (jj_all != ref_index)
        jj_all = jj_all[mask]
        ii_all = torch.full((pred_pose_enc.shape[1]-1,), fill_value=ref_index, dtype=torch.long, device=pred_pose_enc.device)
        ii_all = ii_all.unsqueeze(0).expand(pred_pose_enc.shape[0], -1)
        jj_all = jj_all.unsqueeze(0).expand(pred_pose_enc.shape[0], -1)

        loss_T, loss_R = [], []
        for i in range(pred_pose_enc.shape[0]):
            # calculate relative pose
            jj = jj_all[i,:]
            ii = ii_all[i,:]
            from lietorch import SE3

            pred_pose = SE3(pred_pose_enc[i,:,:7].unsqueeze(0))
            gt_pose = SE3(gt_pose_enc[i,:,:7].unsqueeze(0))

            pred_rel = pred_pose[:,jj] * pred_pose[:,ii].inv()
            gt_rel = gt_pose[:,jj] * gt_pose[:,ii].inv()
            error_rel = (gt_rel * pred_rel.inv()).log()

            loss_T_batch, loss_R_batch = error_rel.split([3,3], dim=-1) # [1,9,3]
            loss_T.append(loss_T_batch)   # [1,9]
            loss_R.append(loss_R_batch)
            pass
        loss_T = torch.cat(loss_T, dim=0).norm(dim=-1)   # (B, M-1, 3) -> (B, M-1)
        loss_R = torch.cat(loss_R, dim=0).norm(dim=-1)   # (B, M-1, 3) -> (B, M-1)
        loss_FL = torch.abs(pred_pose_enc[..., 7:] - gt_pose_enc[..., 7:])
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")

    # Check/fix numerical issues (nan/inf) for each loss component
    loss_T = check_and_fix_inf_nan(loss_T, "loss_T")
    loss_R = check_and_fix_inf_nan(loss_R, "loss_R")
    loss_FL = check_and_fix_inf_nan(loss_FL, "loss_FL")

    # Clamp outlier translation loss to prevent instability, then average
    loss_T = loss_T.clamp(max=100).mean()
    loss_R = loss_R.mean()
    loss_FL = loss_FL.mean()

    return loss_T, loss_R, loss_FL



def compute_uni_camera_loss(predictions, batch, optimizer=None, weight=1.0, gamma=1.0, alpha=0.2, loss_mode="Geom", gradient_loss_fn = None, **kwargs):
    """
    Compute unified camera head loss (Up-field and Latitude-field).

    Args:
        predictions: Dict containing 'uni_camera_fields' and 'uni_camera_conf'
        batch: Dict containing ground truth 'up_fields', 'latitude_fields', and 'point_masks'
        optimizer: (Optional) GeoCalib LM optimizer
        weight: Task weight
        gamma: Weight for confidence loss
        alpha: Weight for confidence regularization
        loss_mode: "L2" (L2 on fields) or "Geom" (cos/sine)
    """
    pred_fields = predictions['uni_camera_fields'] # [B, S, H, W, 3]
    pred_conf = predictions['uni_camera_conf']     # [B, S, H, W]

    # Dual confidence: separate conf for up-field and latitude-field
    dual_conf = "uni_camera_conf_up" in predictions
    pred_conf_up  = predictions['uni_camera_conf_up']  if dual_conf else None  # [B, S, H, W]
    pred_conf_lat = predictions['uni_camera_conf_lat'] if dual_conf else None  # [B, S, H, W]

    B, S, H, W, C = pred_fields.shape
    loss_res_mode = kwargs.get("loss_res_mode", "pred") # "pred" or "gt"

    # GT fields and mask [B, S, C, H_gt, W_gt]
    gt_up_raw = batch['up_fields'].to(pred_fields.device)
    gt_lat_raw = batch['latitude_fields'].to(pred_fields.device)
    mask_raw = batch['point_masks'].to(pred_fields.device).float() # [B, S, H_gt, W_gt]
    H_gt, W_gt = mask_raw.shape[-2:]

    if loss_res_mode == "gt" and (H != H_gt or W != W_gt):
        # --- Mode 1: Loss at GT resolution (Upsample Prediction) ---
        # Pred fields: [B*S, C, H, W] for interpolate
        # [Original] bilinear, align_corners=True
        # [New] bicubic, align_corners=False
        pred_fields = F.interpolate(pred_fields.reshape(B*S, H, W, 3).permute(0, 3, 1, 2),
                                   size=(H_gt, W_gt), mode='bicubic', align_corners=False).reshape(B, S, 3, H_gt, W_gt).permute(0, 1, 3, 4, 2)

        # [Original] bilinear, align_corners=True
        # [New] bilinear, align_corners=False
        pred_conf = F.interpolate(pred_conf.reshape(B*S, 1, H, W),
                                 size=(H_gt, W_gt), mode='bilinear', align_corners=False).reshape(B, S, H_gt, W_gt)
        if dual_conf:
            pred_conf_up  = F.interpolate(pred_conf_up.reshape(B*S, 1, H, W),
                                          size=(H_gt, W_gt), mode='bilinear', align_corners=False).reshape(B, S, H_gt, W_gt)
            pred_conf_lat = F.interpolate(pred_conf_lat.reshape(B*S, 1, H, W),
                                          size=(H_gt, W_gt), mode='bilinear', align_corners=False).reshape(B, S, H_gt, W_gt)

        mask = mask_raw > 0.5
        gt_up = gt_up_raw.permute(0, 1, 3, 4, 2)
        gt_lat = gt_lat_raw.permute(0, 1, 3, 4, 2)
        gt_fields = torch.cat([gt_up, gt_lat], dim=-1)
        H, W = H_gt, W_gt # Update for current resolution

    else:
        # --- Mode 2: Loss at Pred resolution (Downsample GT) ---
        if (H != H_gt or W != W_gt):
            # [Original] bilinear, align_corners=True
            # [New] bicubic, align_corners=False
            gt_up_raw = F.interpolate(gt_up_raw.reshape(B*S, *gt_up_raw.shape[2:]), size=(H, W), mode='bicubic', align_corners=False).reshape(B, S, -1, H, W)
            gt_lat_raw = F.interpolate(gt_lat_raw.reshape(B*S, *gt_lat_raw.shape[2:]), size=(H, W), mode='bicubic', align_corners=False).reshape(B, S, -1, H, W)
            mask_raw = F.interpolate(mask_raw.reshape(B*S, 1, *mask_raw.shape[2:]), size=(H, W), mode='nearest').reshape(B, S, H, W)

        mask = mask_raw > 0.5
        gt_up = gt_up_raw.permute(0, 1, 3, 4, 2)
        gt_lat = gt_lat_raw.permute(0, 1, 3, 4, 2)
        gt_fields = torch.cat([gt_up, gt_lat], dim=-1)

    if loss_mode == "L2":
        if dual_conf:
            # Dual confidence: separate L2 loss for up-field (2ch) and latitude (1ch)
            pred_up  = pred_fields[..., :2]   # [B, S, H, W, 2]
            pred_lat = pred_fields[..., 2:3]  # [B, S, H, W, 1]
            loss_conf_up,  _, loss_reg_up  = regression_loss(pred_up,  gt_up,  mask, conf=pred_conf_up,
                                                              gradient_loss_fn=gradient_loss_fn, gamma=gamma, alpha=alpha)
            loss_conf_lat, _, loss_reg_lat = regression_loss(pred_lat, gt_lat, mask, conf=pred_conf_lat,
                                                              gradient_loss_fn=gradient_loss_fn, gamma=gamma, alpha=alpha)
            loss_conf = loss_conf_up + loss_conf_lat
            loss_reg  = loss_reg_up  + loss_reg_lat
        else:
            # Shared confidence: joint L2 on all 3 channels
            loss_conf, _, loss_reg = regression_loss(pred_fields, gt_fields, mask, conf=pred_conf,
                                                     gradient_loss_fn=gradient_loss_fn, gamma=gamma, alpha=alpha)
    elif loss_mode == "Geom":
        if dual_conf:
            raise ValueError("loss_mode='Geom' is not supported with dual confidence. Use loss_mode='L2'.")
        # Split predictions
        p_up = pred_fields[..., :2]
        p_lat = pred_fields[..., 2:3]

        # Up-field: 1 - Cosine Similarity
        cos_sim = (p_up * gt_up).sum(dim=-1)
        loss_up = (1.0 - cos_sim)

        # Latitude-field: |sin(p) - sin(gt)|
        loss_lat = (torch.sin(p_lat) - torch.sin(gt_lat)).abs().squeeze(-1)

        # Combined error map for confidence estimation
        error_map = loss_up + loss_lat

        # Use regression_loss logic but with our custom error_map
        # regression_loss(pred, gt, ...) uses (gt-pred).norm(dim=-1) as error.
        # We can mock this by passing error_map as a 1-channel 'gt' and 0 as 'pred'
        loss_conf, _, loss_reg = regression_loss(error_map[..., None],
                                                 torch.zeros_like(error_map[..., None]),
                                                 mask, conf=pred_conf,
                                                 gradient_loss_fn = gradient_loss_fn,
                                                 gamma=gamma, alpha=alpha)
    else:
        raise ValueError(f"Unknown uni_camera loss mode: {loss_mode}")

    res_dict = {
        "loss_uni_cam_conf": loss_conf,
        "loss_uni_cam_reg": loss_reg,
    }
    if dual_conf:
        res_dict["loss_uni_cam_conf_up"]  = loss_conf_up
        res_dict["loss_uni_cam_conf_lat"] = loss_conf_lat

    # --- GeoCalib Optimization ---
    if optimizer is not None:
        from siclib.geometry.gravity import Gravity
        from siclib.geometry.camera import Pinhole

        B, S, H, W, C = pred_fields.shape
        # Permute to GeoCalib format: [Batch, Channel, H, W]
        # We process each image individually (collapse B and S)
        p_up_flat = pred_fields[..., :2].reshape(B * S, H, W, 2).permute(0, 3, 1, 2)
        p_lat_flat = pred_fields[..., 2:3].reshape(B * S, H, W, 1).permute(0, 3, 1, 2)

        # Perspective-field confidence is [1, inf) from expp1 activation
        # GeoCalib optimizer expects [0, 1] from sigmoid activation
        # Transformation: sigmoid(x) = (expp1(x) - 1) / expp1(x) = 1 - 1/expp1(x)
        p_conf_raw = pred_conf.reshape(B * S, H, W)
        p_conf_opt = (p_conf_raw - 1.0) / p_conf_raw.clamp(min=1e-6)

        if kwargs.get("debug_opt_with_gt", False):
            raise ValueError("The training optimizer requires predicted perspective fields")

        opt_input_data = {
            "up_field": p_up_flat,
            "latitude_field": p_lat_flat,
            "up_confidence": p_conf_opt,
            "latitude_confidence": p_conf_opt,
        }

        # Run optimization
        # Note: optimizer is a nn.Module, calling it invokes forward -> _forward
        # We wrap this in float32 to avoid numerical instability during backpropagation
        with torch.cuda.amp.autocast(enabled=False):
            # Explicitly cast to float32 to be safe
            opt_input_data_f32 = {k: v.float() if isinstance(v, torch.Tensor) else v for k, v in opt_input_data.items()}
            opt_results = optimizer(opt_input_data_f32)

        # Prepare GT for parameter loss
        # Use raw roll, pitch, vfov if available in batch
        has_extra_params = all(k in batch for k in ["roll", "pitch", "vfov"])
        if has_extra_params and batch['roll'].numel() > 0 and batch['roll'].shape[0] == B:
            # batch['roll'] shape [B, S]
            roll_gt = batch['roll'].reshape(B * S).to(pred_fields.device)
            pitch_gt = batch['pitch'].reshape(B * S).to(pred_fields.device)
            vfov_gt = batch['vfov'].reshape(B * S).to(pred_fields.device)

            gravity_gt = Gravity.from_rp(roll_gt, pitch_gt)

            # Determine camera class and params based on distortion
            k1_gt = batch.get('k1', torch.zeros_like(vfov_gt)).reshape(B * S).to(pred_fields.device)
            k2_gt = batch.get('k2', torch.zeros_like(vfov_gt)).reshape(B * S).to(pred_fields.device)

            from siclib.geometry.camera import SimpleRadial, Radial
            if torch.any(k2_gt != 0):
                cam_class = Radial
                dist_dict = {"dist": torch.stack([k1_gt, k2_gt], dim=-1)}
            elif torch.any(k1_gt != 0):
                cam_class = SimpleRadial
                dist_dict = {"dist": k1_gt.unsqueeze(-1)}
            else:
                cam_class = Pinhole
                dist_dict = {}

            camera_gt = cam_class.from_dict({
                "width": torch.full((B * S,), W, device=pred_fields.device),
                "height": torch.full((B * S,), H, device=pred_fields.device),
                "vfov": vfov_gt,
                **dist_dict
            })
        else:
            # Fallback to derivation from extrinsics/intrinsics
            extrinsics = batch['extrinsics'].reshape(B * S, 3, 4)
            R_gt = extrinsics[..., :3, :3]
            # Gravity: 3rd column of R (assuming world Z is up)
            gravity_gt = Gravity(R_gt[..., :, 2])

            K_gt = batch['intrinsics'].reshape(B * S, 3, 3)
            fx, fy = K_gt[:, 0, 0], K_gt[:, 1, 1]
            cx, cy = K_gt[:, 0, 2], K_gt[:, 1, 2]

            camera_gt = Pinhole(torch.stack([
                torch.full((B * S,), W, device=K_gt.device),
                torch.full((B * S,), H, device=K_gt.device),
                fx, fy, cx, cy
            ], dim=-1))

        gt_data = {
            "camera": camera_gt,
            "gravity": gravity_gt
        }

        # Calculate parameter loss using optimizer's loss method
        # Ensure GT data is also float32 for consistency
        with torch.cuda.amp.autocast(enabled=False):
            gt_data_f32 = {
                "camera": camera_gt,
                "gravity": gravity_gt
            }
            opt_loss_dict, opt_metrics = optimizer.loss(opt_results, gt_data_f32)

        # Collect results
        total_opt_loss = 0
        for k, v in opt_loss_dict.items():
            # v is typically [B*S], we reduce it to scalar for batch logging
            v_mean = v.mean()
            # Safety check: if loss is NaN/Inf, skip it to avoid breaking training
            if not torch.isfinite(v_mean):
                v_mean = torch.zeros_like(v_mean)
            res_dict[f"loss_opt_{k}"] = v_mean
            total_opt_loss = total_opt_loss + v_mean

        res_dict["loss_opt_total"] = total_opt_loss

        # Add metrics for logging
        for k, v in opt_metrics.items():
            res_dict[f"eval/uni_cam_opt/{k}"] = float(v.mean())

    return res_dict



def regression_loss(pred, gt, mask, conf=None, gradient_loss_fn=None, gamma=1.0, alpha=0.2, valid_range=-1):
    """
    Core regression loss function with confidence weighting and optional gradient loss.

    Computes:
    1. gamma * ||pred - gt||^2 * conf - alpha * log(conf)
    2. Optional gradient loss

    Args:
        pred: (B, S, H, W, C) predicted values
        gt: (B, S, H, W, C) ground truth values
        mask: (B, S, H, W) valid pixel mask
        conf: (B, S, H, W) confidence weights (optional)
        gradient_loss_fn: Type of gradient loss ("normal", "grad", etc.)
        gamma: Weight for confidence loss
        alpha: Weight for confidence regularization
        valid_range: Quantile range for outlier filtering

    Returns:
        loss_conf: Confidence-weighted loss
        loss_grad: Gradient loss (0 if not specified)
        loss_reg: Regular L2 loss
    """
    bb, ss, hh, ww, nc = pred.shape

    # Compute L2 distance between predicted and ground truth points gt: [B, F, H, W, C]; mask: [B, F, H, W]
    loss_reg = torch.norm(gt[mask] - pred[mask], dim=-1)
    loss_reg = check_and_fix_inf_nan(loss_reg, "loss_reg")

    # Confidence-weighted loss: gamma * loss * conf - alpha * log(conf)
    # This encourages the model to be confident on easy examples and less confident on hard ones
    loss_conf = gamma * loss_reg * conf[mask] - alpha * torch.log(conf[mask])
    loss_conf = check_and_fix_inf_nan(loss_conf, "loss_conf")

    # Initialize gradient loss
    loss_grad = 0

    # Prepare confidence for gradient loss if needed
    if "conf" in gradient_loss_fn:
        to_feed_conf = conf.reshape(bb*ss, hh, ww)
    else:
        to_feed_conf = None

    # Compute gradient loss if specified for spatial smoothness
    if "normal" in gradient_loss_fn:
        # Surface normal-based gradient loss
        loss_grad = gradient_loss_multi_scale_wrapper(
            pred.reshape(bb*ss, hh, ww, nc),
            gt.reshape(bb*ss, hh, ww, nc),
            mask.reshape(bb*ss, hh, ww),
            gradient_loss_fn=normal_loss,
            scales=3,
            conf=to_feed_conf,
        )
    elif "grad" in gradient_loss_fn:
        # Standard gradient-based loss
        loss_grad = gradient_loss_multi_scale_wrapper(
            pred.reshape(bb*ss, hh, ww, nc),
            gt.reshape(bb*ss, hh, ww, nc),
            mask.reshape(bb*ss, hh, ww),
            gradient_loss_fn=gradient_loss,
            conf=to_feed_conf,
        )

    # Process confidence-weighted loss
    if loss_conf.numel() > 0:
        # Filter out outliers using quantile-based thresholding
        if valid_range>0:
            loss_conf = filter_by_quantile(loss_conf, valid_range)

        loss_conf = check_and_fix_inf_nan(loss_conf, f"loss_conf_depth")
        loss_conf = loss_conf.mean()
    else:
        loss_conf = (0.0 * pred).mean()

    # Process regular regression loss
    if loss_reg.numel() > 0:
        # Filter out outliers using quantile-based thresholding
        if valid_range>0:
            loss_reg = filter_by_quantile(loss_reg, valid_range)

        loss_reg = check_and_fix_inf_nan(loss_reg, f"loss_reg_depth")
        loss_reg = loss_reg.mean()
    else:
        loss_reg = (0.0 * pred).mean()

    return loss_conf, loss_grad, loss_reg



def gradient_loss_multi_scale_wrapper(prediction, target, mask, scales=4, gradient_loss_fn = None, conf=None):
    """
    Multi-scale gradient loss wrapper. Applies gradient loss at multiple scales by subsampling the input.
    This helps capture both fine and coarse spatial structures.

    Args:
        prediction: (B, H, W, C) predicted values
        target: (B, H, W, C) ground truth values
        mask: (B, H, W) valid pixel mask
        scales: Number of scales to use
        gradient_loss_fn: Gradient loss function to apply
        conf: (B, H, W) confidence weights (optional)
    """
    total = 0
    for scale in range(scales):
        step = pow(2, scale)  # Subsample by 2^scale

        total += gradient_loss_fn(
            prediction[:, ::step, ::step],
            target[:, ::step, ::step],
            mask[:, ::step, ::step],
            conf=conf[:, ::step, ::step] if conf is not None else None
        )

    total = total / scales
    return total



def normal_loss(prediction, target, mask, cos_eps=1e-8, conf=None, gamma=1.0, alpha=0.2):
    """
    Surface normal-based loss for geometric consistency.

    Computes surface normals from 3D point maps using cross products of neighboring points,
    then measures the angle between predicted and ground truth normals.

    Args:
        prediction: (B, H, W, 3) predicted 3D coordinates/points
        target: (B, H, W, 3) ground-truth 3D coordinates/points
        mask: (B, H, W) valid pixel mask
        cos_eps: Epsilon for numerical stability in cosine computation
        conf: (B, H, W) confidence weights (optional)
        gamma: Weight for confidence loss
        alpha: Weight for confidence regularization
    """
    # Convert point maps to surface normals using cross products
    pred_normals, pred_valids = point_map_to_normal(prediction, mask, eps=cos_eps)
    gt_normals,   gt_valids   = point_map_to_normal(target,     mask, eps=cos_eps)

    # Only consider regions where both predicted and GT normals are valid
    all_valid = pred_valids & gt_valids  # shape: (4, B, H, W)

    # Early return if not enough valid points
    divisor = torch.sum(all_valid)
    if divisor < 10:
        return 0

    # Extract valid normals
    pred_normals = pred_normals[all_valid].clone()
    gt_normals = gt_normals[all_valid].clone()

    # Compute cosine similarity between corresponding normals
    dot = torch.sum(pred_normals * gt_normals, dim=-1)

    # Clamp dot product to [-1, 1] for numerical stability
    dot = torch.clamp(dot, -1 + cos_eps, 1 - cos_eps)

    # Compute loss as 1 - cos(theta), instead of arccos(dot) for numerical stability
    loss = 1 - dot

    # Return mean loss if we have enough valid points
    if loss.numel() < 10:
        return 0
    else:
        loss = check_and_fix_inf_nan(loss, "normal_loss")

        if conf is not None:
            # Apply confidence weighting
            conf = conf[None, ...].expand(4, -1, -1, -1)
            conf = conf[all_valid].clone()

            loss = gamma * loss * conf - alpha * torch.log(conf)
            return loss.mean()
        else:
            return loss.mean()



def gradient_loss(prediction, target, mask, conf=None, gamma=1.0, alpha=0.2):
    """
    Gradient-based loss. Computes the L1 difference between adjacent pixels in x and y directions.

    Args:
        prediction: (B, H, W, C) predicted values
        target: (B, H, W, C) ground truth values
        mask: (B, H, W) valid pixel mask
        conf: (B, H, W) confidence weights (optional)
        gamma: Weight for confidence loss
        alpha: Weight for confidence regularization
    """
    # Expand mask to match prediction channels
    mask = mask[..., None].expand(-1, -1, -1, prediction.shape[-1])
    M = torch.sum(mask, (1, 2, 3))

    # Compute difference between prediction and target
    diff = prediction - target
    diff = torch.mul(mask, diff)

    # Compute gradients in x direction (horizontal)
    grad_x = torch.abs(diff[:, :, 1:] - diff[:, :, :-1])
    mask_x = torch.mul(mask[:, :, 1:], mask[:, :, :-1])
    grad_x = torch.mul(mask_x, grad_x)

    # Compute gradients in y direction (vertical)
    grad_y = torch.abs(diff[:, 1:, :] - diff[:, :-1, :])
    mask_y = torch.mul(mask[:, 1:, :], mask[:, :-1, :])
    grad_y = torch.mul(mask_y, grad_y)

    # Clamp gradients to prevent outliers
    grad_x = grad_x.clamp(max=100)
    grad_y = grad_y.clamp(max=100)

    # Apply confidence weighting if provided
    if conf is not None:
        conf = conf[..., None].expand(-1, -1, -1, prediction.shape[-1])
        conf_x = conf[:, :, 1:]
        conf_y = conf[:, 1:, :]

        grad_x = gamma * grad_x * conf_x - alpha * torch.log(conf_x)
        grad_y = gamma * grad_y * conf_y - alpha * torch.log(conf_y)

    # Sum gradients and normalize by number of valid pixels
    grad_loss = torch.sum(grad_x, (1, 2, 3)) + torch.sum(grad_y, (1, 2, 3))
    divisor = torch.sum(M)

    if divisor == 0:
        return 0
    else:
        grad_loss = torch.sum(grad_loss) / divisor

    return grad_loss



def compute_pose_eval_metrics(pred_pose, batch,
            pose_encoding_type="absT_quaR_FoV", **kwargs):
    """
    Compute pose evaluation metrics.

    Args:
        predictions: Dict containing 'pose'
        batch: Dict containing ground truth 'pose_gt'
    """
    point_masks = batch['point_masks']
    gt_extrinsic = batch['extrinsics']       # [B,M,3,4]
    gt_intrinsic = batch['intrinsics']       # [B,M,3,3]
    image_hw = batch['images'].shape[-2:]
    num_frames = pred_pose.shape[1]
    pred_extrinsic, pred_intrinsic = pose_encoding_to_extri_intri(pred_pose, image_hw)

    add_row = torch.tensor([0, 0, 0, 1], device=gt_extrinsic.device).expand(gt_extrinsic.shape[0], gt_extrinsic.shape[1], 1, 4)
    pred_pose_se3 = torch.cat((pred_extrinsic, add_row), dim=2)  # [B,10,4,4]
    gt_pose_se3 = torch.cat((gt_extrinsic, add_row), dim=2)      # [B,10,4,4]

    rError,tError = [],[]
    for i in range(pred_pose.shape[0]):
        rel_rangle_deg, rel_tangle_deg = se3_to_relative_pose_error(pred_pose_se3[i], gt_pose_se3[i], num_frames)


        rError.append(rel_rangle_deg.mean().item())
        tError.append(rel_tangle_deg.mean().item())

    R_mean = torch.tensor(rError).mean().item()
    T_mean = torch.tensor(tError).mean().item()


    return {
                "rot_error_mean": R_mean,
                "trans_error_mean": T_mean,
                "valid_batches": len(rError),
            }



def point_map_to_normal(point_map, mask, eps=1e-6):
    """
    Convert 3D point map to surface normal vectors using cross products.

    Computes normals by taking cross products of neighboring point differences.
    Uses 4 different cross-product directions for robustness.

    Args:
        point_map: (B, H, W, 3) 3D points laid out in a 2D grid
        mask: (B, H, W) valid pixels (bool)
        eps: Epsilon for numerical stability in normalization

    Returns:
        normals: (4, B, H, W, 3) normal vectors for each of the 4 cross-product directions
        valids: (4, B, H, W) corresponding valid masks
    """
    with torch.cuda.amp.autocast(enabled=False):
        # Pad inputs to avoid boundary issues
        padded_mask = F.pad(mask, (1, 1, 1, 1), mode='constant', value=0)
        pts = F.pad(point_map.permute(0, 3, 1, 2), (1,1,1,1), mode='constant', value=0).permute(0, 2, 3, 1)

        # Get neighboring points for each pixel
        center = pts[:, 1:-1, 1:-1, :]   # B,H,W,3
        up     = pts[:, :-2,  1:-1, :]
        left   = pts[:, 1:-1, :-2 , :]
        down   = pts[:, 2:,   1:-1, :]
        right  = pts[:, 1:-1, 2:,   :]

        # Compute direction vectors from center to neighbors
        up_dir    = up    - center
        left_dir  = left  - center
        down_dir  = down  - center
        right_dir = right - center

        # Compute four cross products for different normal directions
        n1 = torch.cross(up_dir,   left_dir,  dim=-1)  # up x left
        n2 = torch.cross(left_dir, down_dir,  dim=-1)  # left x down
        n3 = torch.cross(down_dir, right_dir, dim=-1)  # down x right
        n4 = torch.cross(right_dir,up_dir,    dim=-1)  # right x up

        # Validity masks - require both direction pixels to be valid
        v1 = padded_mask[:, :-2,  1:-1] & padded_mask[:, 1:-1, 1:-1] & padded_mask[:, 1:-1, :-2]
        v2 = padded_mask[:, 1:-1, :-2 ] & padded_mask[:, 1:-1, 1:-1] & padded_mask[:, 2:,   1:-1]
        v3 = padded_mask[:, 2:,   1:-1] & padded_mask[:, 1:-1, 1:-1] & padded_mask[:, 1:-1, 2:]
        v4 = padded_mask[:, 1:-1, 2:  ] & padded_mask[:, 1:-1, 1:-1] & padded_mask[:, :-2,  1:-1]

        # Stack normals and validity masks
        normals = torch.stack([n1, n2, n3, n4], dim=0)  # shape [4, B, H, W, 3]
        valids  = torch.stack([v1, v2, v3, v4], dim=0)  # shape [4, B, H, W]

        # Normalize normal vectors
        normals = F.normalize(normals, p=2, dim=-1, eps=eps)

    return normals, valids



def filter_by_quantile(loss_tensor, valid_range, min_elements=1000, hard_max=100):
    """
    Filter loss tensor by keeping only values below a certain quantile threshold.

    This helps remove outliers that could destabilize training.

    Args:
        loss_tensor: Tensor containing loss values
        valid_range: Float between 0 and 1 indicating the quantile threshold
        min_elements: Minimum number of elements required to apply filtering
        hard_max: Maximum allowed value for any individual loss

    Returns:
        Filtered and clamped loss tensor
    """
    if loss_tensor.numel() <= min_elements:
        # Too few elements, just return as-is
        return loss_tensor

    # Randomly sample if tensor is too large to avoid memory issues
    if loss_tensor.numel() > 100000000:
        # Flatten and randomly select 1M elements
        indices = torch.randperm(loss_tensor.numel(), device=loss_tensor.device)[:1_000_000]
        loss_tensor = loss_tensor.view(-1)[indices]

    # First clamp individual values to prevent extreme outliers
    loss_tensor = loss_tensor.clamp(max=hard_max)

    # Compute quantile threshold
    quantile_thresh = torch_quantile(loss_tensor.detach(), valid_range)
    quantile_thresh = min(quantile_thresh, hard_max)

    # Apply quantile filtering if enough elements remain
    quantile_mask = loss_tensor < quantile_thresh
    if quantile_mask.sum() > min_elements:
        return loss_tensor[quantile_mask]
    return loss_tensor



def torch_quantile(
    input,
    q,
    dim = None,
    keepdim: bool = False,
    *,
    interpolation: str = "nearest",
    out: torch.Tensor = None,
) -> torch.Tensor:
    """Better torch.quantile for one SCALAR quantile.

    Using torch.kthvalue. Better than torch.quantile because:
        - No 2**24 input size limit (pytorch/issues/67592),
        - Much faster, at least on big input sizes.

    Arguments:
        input (torch.Tensor): See torch.quantile.
        q (float): See torch.quantile. Supports only scalar input
            currently.
        dim (int | None): See torch.quantile.
        keepdim (bool): See torch.quantile. Supports only False
            currently.
        interpolation: {"nearest", "lower", "higher"}
            See torch.quantile.
        out (torch.Tensor | None): See torch.quantile. Supports only
            None currently.
    """
    # https://github.com/pytorch/pytorch/issues/64947
    # Sanitization: q
    try:
        q = float(q)
        assert 0 <= q <= 1
    except Exception:
        raise ValueError(f"Only scalar input 0<=q<=1 is currently supported (got {q})!")

    # Handle dim=None case
    if dim_was_none := dim is None:
        dim = 0
        input = input.reshape((-1,) + (1,) * (input.ndim - 1))

    # Set interpolation method
    if interpolation == "nearest":
        inter = round
    elif interpolation == "lower":
        inter = floor
    elif interpolation == "higher":
        inter = ceil
    else:
        raise ValueError(
            "Supported interpolations currently are {'nearest', 'lower', 'higher'} "
            f"(got '{interpolation}')!"
        )

    # Validate out parameter
    if out is not None:
        raise ValueError(f"Only None value is currently supported for out (got {out})!")

    # Compute k-th value
    k = inter(q * (input.shape[dim] - 1)) + 1
    out = torch.kthvalue(input, k, dim, keepdim=True, out=out)[0]

    # Handle keepdim and dim=None cases
    if keepdim:
        return out
    if dim_was_none:
        return out.squeeze()
    else:
        return out.squeeze(dim)

    return out



def reduce_masked_mean(x, mask, dim=None, keepdim=False):
    for a, b in zip(x.size(), mask.size()):
        assert a == b
    prod = x * mask

    if dim is None:
        numer = torch.sum(prod)
        denom = torch.sum(mask)
    else:
        numer = torch.sum(prod, dim=dim, keepdim=keepdim)
        denom = torch.sum(mask, dim=dim, keepdim=keepdim)

    mean = numer / denom.clamp(min=1)
    mean = torch.where(denom > 0,
                       mean,
                       torch.zeros_like(mean))
    return mean



def compute_uni_camera_eval_metrics(pred_fields, batch):
    """
    Compute evaluation metrics for uni-camera fields.
    """
    if "up_fields" not in batch or "latitude_fields" not in batch:
        return None

    B, S, H, W, C = pred_fields.shape

    gt_up_raw = batch['up_fields'].to(pred_fields.device)
    gt_lat_raw = batch['latitude_fields'].to(pred_fields.device)
    mask_raw = batch['point_masks'].to(pred_fields.device).float()
    H_gt, W_gt = mask_raw.shape[-2:]

    # Resize GT if resolution mismatch (Scale down for faster eval)
    if (H != H_gt) or (W != W_gt):
        gt_up_raw = F.interpolate(gt_up_raw.reshape(B*S, *gt_up_raw.shape[2:]), size=(H, W), mode='bicubic', align_corners=False).reshape(B, S, -1, H, W)
        gt_lat_raw = F.interpolate(gt_lat_raw.reshape(B*S, *gt_lat_raw.shape[2:]), size=(H, W), mode='bicubic', align_corners=False).reshape(B, S, -1, H, W)
        mask_raw = F.interpolate(mask_raw.reshape(B*S, 1, H_gt, W_gt), size=(H, W), mode='nearest').reshape(B, S, H, W)


    # Convert to axial format [B, S, H, W, C]
    gt_up = gt_up_raw.permute(0, 1, 3, 4, 2)
    gt_lat = gt_lat_raw.permute(0, 1, 3, 4, 2)
    gt_fields = torch.cat([gt_up, gt_lat], dim=-1)

    mask = mask_raw.unsqueeze(-1) # [B, S, H, W, 1]

    # Calculate L1 error
    l1_error = (pred_fields - gt_fields).abs()

    # Masked mean
    l1_up = reduce_masked_mean(l1_error[..., :2], mask.expand_as(l1_error[..., :2]))
    l1_lat = reduce_masked_mean(l1_error[..., 2:3], mask)
    l1_total = reduce_masked_mean(l1_error, mask.expand_as(l1_error))

    return {
        "l1_total": l1_total,
        "l1_up": l1_up,
        "l1_lat": l1_lat
    }
