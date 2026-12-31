# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# + Uniform scale
# + Principal point stays at center
# + fx, fy scale equally
# Crop / pad / flexible-res / aspect-ratio change



import os
import os.path as osp
import pandas as pd
import numpy as np
import cv2
import torch
import math
import logging
from calibanyview.training.data.base_dataset import BaseDataset
from calibanyview.training.data.dataset_util import *

def fov2focal(fov, size):
    return size / (2 * math.tan(fov / 2))

class OpenPanoDataset(BaseDataset):
    is_single_image = True

    def __init__(
        self,
        common_conf,
        split: str = "train",
        OPENPANO_DIR: str = None,
        len_train: int = 50000,
        len_test: int = 2000,
    ):
        """
        Initialize the OpenPanoDataset.

        Args:
            common_conf: Configuration object with common settings.
            split (str): Dataset split, either 'train' or 'test'.
            OPENPANO_DIR (str): Directory path to OpenPano data (contains train/val folders and csv files).
            len_train: Virtual length of training dataset.
            len_test: Virtual length of test dataset.
        """
        super().__init__(common_conf=common_conf)

        self.debug = common_conf.debug
        self.training = common_conf.training
        self.use_flexible_res = common_conf.get("use_flexible_res", False)

        if OPENPANO_DIR is None:
            raise ValueError("OPENPANO_DIR must be specified (e.g. data/openpano/openpano).")

        self.OPENPANO_DIR = OPENPANO_DIR
        self.split = split

        # OpenPano structure: data/openpano/openpano/{train,val} and {train,val}.csv
        csv_path = osp.join(self.OPENPANO_DIR, f"{split}.csv")
        self.img_dir = osp.join(self.OPENPANO_DIR, split)

        if not osp.exists(csv_path):
            raise FileNotFoundError(f"OpenPano CSV not found: {csv_path}")
        self.df = pd.read_csv(csv_path)

        self.len_data = len(self.df)

        logging.info("OpenPano %s: %s entries from %s", split, self.len_data, csv_path)

        if split == "train":
            self.len_train = len_train
        else:
            self.len_train = len_test

    def get_data(
        self,
        seq_index: int = None,
        img_per_seq: int = 1, # OpenPano is single-image, but we can sample it as a sequence of 1
        seq_name: str = None,
        ids: list = None,
        aspect_ratio: float = 1.0,
        **kwargs
    ) -> dict:
        if self.len_data == 0:
            raise RuntimeError("OpenPano dataset is empty.")

        # Sample an index
        idx = seq_index % self.len_data
        row = self.df.iloc[idx]

        # Load image
        img_name = row['fname']
        img_path = osp.join(self.img_dir, img_name)
        image = cv2.imread(img_path)
        if image is None:
            logging.error(f"Failed to read image: {img_path}")
            # Try next
            return self.get_data(seq_index + 1, img_per_seq, aspect_ratio=aspect_ratio)

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        height, width = image.shape[:2]

        # Camera Intrinsics (GT)
        # OpenPano CSV: vfov is usually Vertical FOV
        vfov = row['vfov']      # rad
        f = fov2focal(vfov, height)
        px = row.get('px', width / 2.0)
        py = row.get('py', height / 2.0)
        k1 = row.get('k1', 0.0)
        k2 = row.get("k2", 0.0)

        base_intrinsic = np.array([
            [f, 0, px],
            [0, f, py],
            [0, 0, 1]
        ], dtype=np.float32)

        # Camera Pose (GT from roll/pitch)
        roll = row['roll']
        pitch = row['pitch']

        # Construct Rotation matrix (c2w)
        # （tocheck）siclib/utils/conversions.py: def rad2rotmat
        # Roll is around z (forward), Pitch is around x (right)
        cos_r, sin_r = np.cos(roll), np.sin(roll)
        cos_p, sin_p = np.cos(pitch), np.sin(pitch)

        R_roll = np.array([
            [cos_r, -sin_r, 0],
            [sin_r,  cos_r, 0],
            [0,      0,     1]
        ])
        R_pitch = np.array([
            [1, 0,      0],
            [0, cos_p, -sin_p],
            [0, sin_p,  cos_p]
        ])
        R_c2w = R_roll @ R_pitch

        # The training loader expects world-to-camera poses.
        c2w = np.eye(4)
        c2w[:3, :3] = R_c2w
        # Translation is usually 0 for single-images unless specified
        # c2w[:3, 3] = ...

        w2c = np.linalg.inv(c2w)
        extri_opencv = w2c[:3, :4].astype(np.float32)

        # Processing (Resize/Crop)
        target_image_shape = self.get_target_shape(aspect_ratio)
        depth_map = np.ones((height, width), dtype=np.float32) # Dummy depth

        if self.use_flexible_res:
             (
                img_proc,
                _,
                extri_proc,
                intri_proc,
                world_coords_points,
                cam_coords_points,
                point_mask,
                _,
            ) = self.process_one_image_flexible(
                image,
                depth_map,
                extri_opencv,
                base_intrinsic,
                np.array([height, width]),
                target_image_shape,
                filepath=f"openpano_{img_name}"
            )
        else:
            (
                img_proc,
                _,
                extri_proc,
                intri_proc,
                world_coords_points,
                cam_coords_points,
                point_mask,
                _,
            ) = self.process_one_image(
                image,
                depth_map,
                extri_opencv,
                base_intrinsic,
                np.array([height, width]),
                target_image_shape,
                filepath=f"openpano_{img_name}"
            )

        if self.training and self.geom_aug_cfg is not None:
            from calibanyview.training.data.geometric_aug import apply_im_geom_transform
            geom_cfg = self.geom_aug_cfg
            _h0, _w0 = img_proc.shape[:2]
            img_proc, intri_proc, _, _ = apply_im_geom_transform(
                img_proc, intri_proc, _h0, _w0,
                cfg=geom_cfg, output_size=(_h0, _w0),
            )

        h_proc, w_proc = img_proc.shape[:2]

        # Compute Perspective Fields GT (Method 1: UCPE Tool)
        # We need R_c2w in torch format [B, N, 3, 3]
        c2w_proc = np.eye(4)
        c2w_proc[:3, :4] = np.linalg.inv(np.vstack([extri_proc, [0,0,0,1]]))[:3, :4]
        R_c2w_proc = torch.from_numpy(c2w_proc[:3, :3]).float().unsqueeze(0).unsqueeze(0)

        # Re-derive x_fov from processed focal and width
        # Re-derive FOVs from processed focal and dimensions to account for any cropping/resizing
        fx_proc = intri_proc[0, 0]
        fy_proc = intri_proc[1, 1]
        vfov_proc_rad = 2 * math.atan(h_proc / (2 * fy_proc))
        hfov_proc_rad = 2 * math.atan(w_proc / (2 * fx_proc))

        xi = row.get('xi', 0.0) # Usually 0 for pinhole OpenPano


        # Compute Perspective Fields GT (Method 2: GeoCalib Internal)
        # 1. Choose Camera class based on distortion
        from siclib.geometry.camera import Pinhole, SimpleRadial, Radial
        from siclib.geometry.gravity import Gravity
        from siclib.geometry.perspective_fields import get_perspective_field

        if k2 != 0:
            cam_class = Radial
            dist_params = [k1, k2]
        elif k1 != 0:
            cam_class = SimpleRadial
            dist_params = [k1]
        else:
            cam_class = Pinhole
            dist_params = []

        # 2. Create GeoCalib Camera object with processed parameters
        camera_gc = cam_class(torch.tensor([
            [w_proc, h_proc, fx_proc, fy_proc, intri_proc[0, 2], intri_proc[1, 2]] + dist_params
        ]).float())

        # 3. Create GeoCalib Gravity object
        # Note: Using from_rp with original roll/pitch.
        gravity_gc = Gravity.from_rp(torch.tensor([roll]).float(), torch.tensor([pitch]).float())

        # 4. Compute fields using GeoCalib's native method
        u_map_gc, l_map_gc = get_perspective_field(camera_gc, gravity_gc)
        # u_map_gc: [1, 2, H, W], l_map_gc: [1, 1, H, W]


        #     "seq_name": "openpano_" + img_name,
        #     "ids": np.array([0]),
        #     "frame_num": 1,
        #     "images": [img_proc],
        #     "extrinsics": [extri_proc],
        #     "intrinsics": [intri_proc],
        #     "depths": [np.zeros_like(img_proc[..., 0])], # dummy
        #     # "up_fields": [u_map_gc.squeeze(0).cpu().numpy()], # [2, H, W]
        #     # "latitude_fields": [l_map_gc.squeeze(0).cpu().numpy()], # [1, H, W]
        #     "up_fields": [u_map.squeeze(0).squeeze(0).permute(2, 0, 1).cpu().numpy()],
        #     "latitude_fields": [l_map.squeeze(0).squeeze(0).permute(2, 0, 1).cpu().numpy()],
        #     # For debugging/comparison: GeoCalib fields
        #     "up_fields_gc": [u_map_gc.squeeze(0).cpu().numpy()],
        #     "latitude_fields_gc": [l_map_gc.squeeze(0).cpu().numpy()],
        #     # GT Camera and Gravity for validation (in GeoCalib format)
        #     "gt_camera": camera_gc,
        #     "gt_gravity": gravity_gc,
        #     ## ===
        #     "cam_points": [cam_coords_points],
        #     "world_points": [world_coords_points],
        #     "point_masks": [point_mask],
        #     "original_sizes": [np.array([height, width])],
        # }

        # For OpenPano (single-view), we force it to 1 to save memory and computation.
        # It's a single image dataset, so a sequence length of 1 is its natural state.
        actual_count = 1

        batch = {
            "seq_name": "openpano_" + img_name,
            "ids": np.zeros(actual_count, dtype=int),
            "frame_num": actual_count,
            "images": [img_proc] * actual_count,
            "extrinsics": [extri_proc] * actual_count,
            "intrinsics": [intri_proc] * actual_count,
            "depths": [np.zeros_like(img_proc[..., 0])] * actual_count, # dummy
            "up_fields": [u_map_gc.squeeze(0).cpu().numpy()] * actual_count, # [2, H, W]
            "latitude_fields": [l_map_gc.squeeze(0).cpu().numpy()] * actual_count, # [1, H, W]
            "cam_points": [cam_coords_points] * actual_count,
            "world_points": [world_coords_points] * actual_count,
            "point_masks": [point_mask] * actual_count,
            "original_sizes": [np.array([height, width])] * actual_count,
            "roll": np.array([roll] * actual_count, dtype=np.float32),
            "pitch": np.array([pitch] * actual_count, dtype=np.float32),
            "vfov": np.array([vfov_proc_rad] * actual_count, dtype=np.float32),
            "hfov": np.array([hfov_proc_rad] * actual_count, dtype=np.float32),
            # "vfov": np.array([vfov] * actual_count, dtype=np.float32),
            "k1": np.array([k1] * actual_count, dtype=np.float32),
            "k2": np.array([k2] * actual_count, dtype=np.float32),
        }

        return batch
