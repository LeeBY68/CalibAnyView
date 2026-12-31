import os
import os.path as osp
import json
import numpy as np
import torch
import cv2
import logging
import random
import math
from torch.utils.data import Dataset
from ....dependencies import ucpe_camera_control
from calibanyview.dependencies import geocalib_dependencies

geocalib_dependencies()

from siclib.geometry.gravity import Gravity
from calibanyview.training.data.base_dataset import BaseDataset
from pathlib import Path
import jsonlines

import geocalib.camera as gccam
from geocalib.gravity import Gravity as GeoGravity
from geocalib.perspective_fields import get_perspective_field

from calibanyview.geometry.eucm_solver import EUCM  # EUCM camera (alpha/beta)

# For computing fx from fov/xi if needed
def compute_fx_from_fov_xi(x_fov, xi, width):
    """
    Numpy-based fx calculation to match ucpe_camera_control().compute_fx_from_fov_xi
    """
    theta = np.deg2rad(0.5 * x_fov)
    eps = np.finfo(np.float32).eps
    denom = np.sin(theta)
    denom = np.maximum(denom, eps)
    fx = (width * 0.5) * (np.cos(theta) + xi) / denom
    return fx

class PanshotDatasetV2(BaseDataset):
    seq_name_prefix = "panshot_v2"

    """
    PanShot Dataset Version 2
    Structure:
    - meta-train/*.json (flattened match items)
    - videos-train/*.mp4
    - pose-train/*.npy (81, 3, 4)
    """
    def __init__(
        self,
        common_conf,
        split: str = "train",
        PANSHOT_DIR=None,
        PANFLOW_DIR=None,
        min_num_images: int = 12,
        len_train: int = 50000,
        len_test: int = 2000,
    ):
        super().__init__(common_conf=common_conf)
        self.common_conf = common_conf
        self.training = (split == "train")
        self.split = split

        if PANSHOT_DIR is None or PANFLOW_DIR is None:
            raise ValueError("Supply PANSHOT_DIR and PANFLOW_DIR")
        self.PANSHOT_DIR = Path(PANSHOT_DIR)
        self.PANFLOW_DIR = Path(PANFLOW_DIR)

        # Load near depths from PanFlow jsonl
        near_depths = {}
        near_depth_file = self.PANFLOW_DIR / f"near_plane_depth-{split}.jsonl"
        if near_depth_file.exists():
            with jsonlines.open(near_depth_file) as reader:
                for obj in reader:
                    video_id = obj["video_id"]
                    clip_id = obj["clip_id"]
                    near_depths[f"{video_id}-{clip_id}"] = obj["near_depth"]
            logging.info(f"Loaded {len(near_depths)} near depth entries from {near_depth_file}.")
        else:
            logging.warning(f"Near depth file not found: {near_depth_file}. Defaulting to 1.0.")

        # Load Metas
        meta_path = self.PANSHOT_DIR / f"meta-{split}"
        meta_files = list(meta_path.glob("*.json"))
        metas = {}
        self.sequence_list = []
        for meta_file in meta_files:
            with open(meta_file, "r") as f:
                matches = json.load(f)
            for match in matches:
                for video in match["videos"]:
                    # Safely get available keys
                    x_fov = video.get("x_fov")
                    xi = video.get("xi", 0.0)

                    meta = {
                        "pose_id": video["pose"],
                        "xi": xi,
                        "near_depth": near_depths.get(meta_file.stem, 1.0),
                        "type": video["type"],
                        "video_id": video["video"] # helper for sequence_list
                    }

                    if x_fov is not None:
                        meta["x_fov"] = float(x_fov)
                        # estimate y_fov by 16:9 aspect ratio
                        fx = ucpe_camera_control().compute_fx_from_fov_xi(meta["x_fov"], meta["xi"], 16)
                        y_fov = ucpe_camera_control().compute_fov_from_fx_xi(fx, meta["xi"], 9)
                        meta["y_fov"] = float(y_fov)
                    else:
                        meta["x_fov"] = 0.0 # Default or handle as missing
                        # Try to use vfov as y_fov if present
                        if "vfov" in video:
                            meta["y_fov"] = float(video["vfov"])
                        else:
                            meta["y_fov"] = 90.0 # Fallback (not used)

                    # Copy other potential keys like k1, k1_hat if they exist
                    for k in ["k1", "k1_hat", "k2", "vfov"]:
                        if k in video:
                            meta[k] = video[k]

                    metas[video["video"]] = meta

        print(f"Loaded {len(metas)} video metas.")

        # Filter by filtered list if it exists
        filtered_file_name = "filtered-train.txt" if split == "train" else "filtered-test.txt"
        filtered_file = self.PANSHOT_DIR / filtered_file_name
        if filtered_file.exists():
            with open(filtered_file, "r") as f:
                filtered_ids = set(line.strip() for line in f if line.strip())
            print(f"\n" + "="*50)
            print(f"  [PANSHOT_V2] INITIALIZING SPLIT: {split.upper()}  ".center(50, "="))
            print(f"  [STATUS] Loading filtered list from: {filtered_file.name}")
            print(f"  [STATUS] Entries in filter file:     {len(filtered_ids)}")

            metas = {vid: meta for vid, meta in metas.items() if vid in filtered_ids}

            print(f"  [RESULT] Matching metas detected:    {len(metas)}")
            print("="*50 + "\n")

        self.metas = []
        caption_file = self.PANSHOT_DIR / f"captioned-{split}.jsonl"

        if caption_file.exists():
            logging.info(f"Loading captions from {caption_file}...")
            with jsonlines.open(caption_file) as reader:
                for obj in reader:
                    if obj["video"] not in metas:
                        continue
                    meta = metas[obj["video"]]
                    meta["caption"] = obj["caption"]
                    meta["video_id"] = obj["video"]
                    self.metas.append(meta)
                    self.sequence_list.append(obj["video"]) # Restore sequence_list
            print(f"Loaded {len(self.metas)} captioned videos.")
        else:
            logging.warning(f"Caption file not found: {caption_file}. Using all {len(metas)} metas without captions.")
            for video_id, meta in metas.items():
                meta["caption"] = ""
                meta["video_id"] = video_id
                self.metas.append(meta)
                self.sequence_list.append(video_id)

        args = common_conf # Map common_conf to args for compatibility
        skip_cached = args.get("skip_cached", False)
        video_ids = args.get("video_ids", None)
        result_root = args.get("result_root", None)
        self.load_keys = args.get("load_keys", ["video"]) # Default keys

        if "model_id" in args:
            self.cache_prefix = f"cache-{args.model_id.split('/')[-1]}"
            self.cache_folder = self.PANSHOT_DIR / f"{self.cache_prefix}-{split}"
            cache_names = set(c.stem for c in self.cache_folder.glob("*.pth"))
            print(f"Found {len(cache_names)} cached videos.")
            if skip_cached:
                self.metas = [m for m in self.metas if m["video_id"] not in cache_names]
                self.sequence_list = [m["video_id"] for m in self.metas]
                print(f"Skipped cached, {len(self.metas)} videos remaining.")
            elif "cache" in self.load_keys:
                self.metas = [m for m in self.metas if m["video_id"] in cache_names]
                self.sequence_list = [m["video_id"] for m in self.metas]
                print(f"Only use cached, {len(self.metas)} videos remaining.")

        if video_ids is not None:
            self.metas = [meta for meta in self.metas if meta["video_id"] in video_ids]
            self.sequence_list = [m["video_id"] for m in self.metas]
            print(f"Filtered by video_ids, {len(self.metas)} videos remaining.")

        self.result_root = None
        if result_root is not None:
            self.result_root = Path(result_root)
            video_ids = set(v.stem for v in self.result_root.glob("*.mp4"))
            self.metas = [m for m in self.metas if m["video_id"] in video_ids]
            self.sequence_list = [m["video_id"] for m in self.metas]
            print(f"Filtered by result_root, {len(self.metas)} videos remaining.")

        logging.info(f"PanshotDatasetV2 initialized with {len(self.metas)} sequences.")

        if split == "train":
            self.len_train = len_train
        else:
            self.len_train = len_test

        self.min_num_images = min_num_images
        self.use_flexible_res = common_conf.get("use_flexible_res", False)
        self.allow_duplicate_img = common_conf.get("allow_duplicate_img", False)
        self.inside_random = common_conf.get("inside_random", False)
        # up-field definition for EUCM GT ("legacy" | "exact"); MUST match the

        # Create a mapping for quick lookup by video_id during get_data
        self.meta_store = {m['video_id']: m for m in self.metas}

    def __len__(self):
        return len(self.metas)

    # __getitem__ is handled by BaseDataset

    def get_data(
        self,
        seq_index: int = None,
        img_per_seq: int = None,
        seq_name: str = None,
        ids: list = None,
        aspect_ratio: float = 1.0,
    ) -> dict:
        if self.inside_random:
            seq_index = random.randint(0, len(self.sequence_list) - 1)

        if seq_name is None:
            seq_name = self.sequence_list[seq_index]

        data = self.meta_store[seq_name]

        # Use str() for cv2
        video_path = str(self.PANSHOT_DIR / f"videos-{self.split}" / f"{seq_name}.mp4")
        pose_path = str(self.PANSHOT_DIR / f"pose-{self.split}" / f"{data['pose_id']}.npy")

        # Load Video
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if total_frames <= 0:
            cap.release()
            # If fail, try next
            return self.get_data(seq_index=(seq_index + 1) % len(self), img_per_seq=img_per_seq, ids=ids, aspect_ratio=aspect_ratio)

        # Load Poses
        if not os.path.exists(pose_path):
            cap.release()
            return self.get_data(seq_index=(seq_index + 1) % len(self), img_per_seq=img_per_seq, ids=ids, aspect_ratio=aspect_ratio)

        full_poses_raw = np.load(pose_path) # [T, 3, 4]
        # Pad to 4x4
        full_poses = np.zeros((full_poses_raw.shape[0], 4, 4), dtype=np.float32)
        full_poses[:, :3, :4] = full_poses_raw
        full_poses[:, 3, 3] = 1.0

        # Scale translation by near_depth (following v1 convention)
        full_poses[..., 3] /= data["near_depth"]

        if ids is None:
            if self.training:
                if self.allow_duplicate_img:
                    ids = np.random.choice(total_frames, img_per_seq, replace=True)
                else:
                    img_per_seq = min(img_per_seq, total_frames)
                    ids = np.sort(np.random.choice(total_frames, img_per_seq, replace=False))
            else:
                ids = np.linspace(0, total_frames - 1, img_per_seq, dtype=int)

        target_image_shape = self.get_target_shape(aspect_ratio)

        # no depth: depth_map placeholder (make batch["point_masks"] = true)
        depth_map = np.ones((orig_h, orig_w), dtype=np.float32)

        # Zero first yaw logic
        forward = full_poses[0, :, 2]
        forward_xz = np.array([forward[0], 0, forward[2]])
        norm = np.linalg.norm(forward_xz)
        if norm > 1e-8:
            forward_xz /= norm
            theta = np.arctan2(forward_xz[0], forward_xz[2])
            c, s = np.cos(-theta), np.sin(-theta)
            R_y = np.array([[c, 0, s],
                            [0, 1, 0],
                            [-s, 0, c]], dtype=full_poses.dtype)
            full_poses[..., :3, :3] = (R_y[None] @ full_poses[..., :3, :3])
            full_poses[..., :3, 3] = (R_y[None] @ full_poses[..., :3, 3:4]).squeeze(-1)

        # Process Frames
        images, depths, extrinsics, intrinsics = [], [], [], []
        up_fields, latitude_fields = [], []
        cam_points, world_points, point_masks = [], [], []
        original_sizes = []
        rolls, pitches, vfovs = [], [], []

        for i in ids:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ret, frame = cap.read()
            if not ret:
                frame = np.zeros((orig_h, orig_w, 3), dtype=np.uint8)
            else:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            d_map = depth_map

            c2w = full_poses[i]
            w2c = np.linalg.inv(c2w)
            extri_opencv = w2c[:3, :4]

            cam_type = data['type'] # data.get('type', 'pinhole')
            curr_xi = data['xi'] # data.get('xi', 0.0)

            # 1. Base Intrinsic Initialization
            if cam_type == 'ucm':
                # Follow PanShot/src/dataset.py: compute fx from horizontal FOV
                fov_val = data['x_fov']
                ref_size = orig_w
                fx_base = compute_fx_from_fov_xi(fov_val, curr_xi, ref_size)
                fy_base = fx_base
            elif cam_type == 'eucm':
                # EUCM: fx/fy taken directly from calibrated params (@ orig resolution)
                params_list = data['params']
                fx_base = float(params_list[0])
                fy_base = float(params_list[1])
            else:
                # Follow GeoCalib: compute focal from vertical FOV
                fov_val = data['vfov']
                # vfov in degrees -> radians
                fov_rad = np.deg2rad(fov_val)
                f_base = orig_h / (2 * np.tan(fov_rad / 2))
                fx_base = f_base
                fy_base = f_base

            intri_opencv = np.array([
                [fx_base, 0, orig_w / 2.0],
                [0, fy_base, orig_h / 2.0],
                [0, 0, 1]
            ], dtype=np.float32)

            if self.use_flexible_res:
                res = self.process_one_image_flexible(
                    frame, d_map, extri_opencv, intri_opencv,
                    original_size=(orig_h, orig_w),
                    target_image_shape=target_image_shape,
                    filepath=f"{seq_name}_{i}",
                    patch_size=self.patch_size
                )
            else:
                res = self.process_one_image(
                    frame, d_map, extri_opencv, intri_opencv,
                    original_size=(orig_h, orig_w),
                    target_image_shape=target_image_shape,
                    filepath=f"{seq_name}_{i}"
                )

            (
                proc_img_np,
                proc_depth_np,
                proc_extri,
                proc_intri,
                w_pts,
                c_pts,
                p_mask,
                _
            ) = res

            if self.training and self.geom_aug_cfg is not None:
                from calibanyview.training.data.geometric_aug import apply_im_geom_transform
                geom_cfg = self.geom_aug_cfg
                _h, _w = proc_img_np.shape[:2]
                proc_img_np, proc_intri, _, _ = apply_im_geom_transform(
                    proc_img_np, proc_intri, _h, _w,
                    cfg=geom_cfg, output_size=(_h, _w),
                )

            # Convert to tensors for the CalibAnyView training loader,
            # or just follow base class if it does it (it doesn't normalize to 0-1)
            # BaseDataset returns numpy image. We need to normalize and permute.
            images.append(proc_img_np)
            depths.append(proc_depth_np)
            extrinsics.append(proc_extri)
            intrinsics.append(proc_intri)
            cam_points.append(c_pts)
            world_points.append(w_pts)
            point_masks.append(p_mask)
            original_sizes.append([orig_h, orig_w])

            # Perspective Fields GT dimensions
            h_proc, w_proc = proc_img_np.shape[0], proc_img_np.shape[1]

            # 2. Robust GT for Roll, Pitch, VFOV & Gravity derivation
            # World Up in Panshot is [0, -1, 0]
            curr_g_vec = - torch.from_numpy(c2w[:3, :3]).float()[1, :]
            gravity_obj = Gravity(curr_g_vec)
            rolls.append(float(gravity_obj.roll.item()))
            pitches.append(float(gravity_obj.pitch.item()))

            fx_proc = proc_intri[0, 0]
            fy_proc = proc_intri[1, 1]
            # vfov depends on vertical focal length (fy)
            vfov_deg = ucpe_camera_control().compute_fov_from_fx_xi(torch.tensor([fy_proc]), torch.tensor([curr_xi]), h_proc)
            vfovs.append(math.radians(float(vfov_deg.item())))

            # 3. Field GT Calculation
            if cam_type == 'eucm':
                # EUCM: use standalone solver (params in processed image plane)
                eucm_params = torch.tensor([
                    float(proc_intri[0, 0]),  # fx
                    float(proc_intri[1, 1]),  # fy
                    float(proc_intri[0, 2]),  # cx
                    float(proc_intri[1, 2]),  # cy
                    float(data['alpha']),
                    float(data['beta']),
                ], dtype=torch.float32)
                up_map_e, lat_map_e, _ = EUCM.compute_up_lat_field(
                    params=eucm_params,
                    H=h_proc, W=w_proc,
                    up_c=curr_g_vec,
                )
                up_fields.append(up_map_e.cpu().numpy())          # (2, H, W)
                latitude_fields.append(lat_map_e.cpu().numpy())   # (1, H, W)
            elif cam_type == 'ucm':
                # Follow PanShot/camera_control.py logic
                # Need True UCM horizontal FOV of processed image
                h_fov_proc_tensor = ucpe_camera_control().compute_fov_from_fx_xi(torch.tensor([fx_proc]), torch.tensor([curr_xi]), w_proc)
                h_fov_proc = float(h_fov_proc_tensor.item())

                u_map, l_map = ucpe_camera_control().compute_up_lat_map(
                    R=torch.from_numpy(c2w[:3, :3]).unsqueeze(0).unsqueeze(0),
                    x_fov=torch.tensor([h_fov_proc]),
                    xi=torch.tensor([curr_xi]),
                    height=h_proc,
                    width=w_proc,
                    device=torch.device("cpu"),
                    delta=1e-2,
                )
                up_fields.append(u_map.squeeze(0).squeeze(0).numpy().transpose(2, 0, 1))
                latitude_fields.append(l_map.squeeze(0).squeeze(0).numpy().transpose(2, 0, 1))
            else:
                # Follow GeoCalib logic
                # Create Camera object from processed intrinsics
                cam_params = torch.tensor([
                    w_proc, h_proc,
                    proc_intri[0, 0], proc_intri[1, 1], # fx, fy
                    proc_intri[0, 2], proc_intri[1, 2], # cx, cy
                    data['k1'] if 'k1' in data else 0.0,
                    data['k2'] if 'k2' in data else 0.0,
                ]).float()

                if cam_type == 'simple_radial':
                    camera = gccam.SimpleRadial(cam_params[None])
                elif cam_type == 'radial':
                    camera = gccam.Radial(cam_params[None])
                elif cam_type == 'simple_divisional':
                    camera = gccam.SimpleDivisional(cam_params[None])
                else: # pinhole
                    camera = gccam.Pinhole(cam_params[None, :6])

                # Gravity definition is consistent: UP in camera frame
                gravity_geo = GeoGravity(curr_g_vec)
                u_map_tensor, l_map_tensor = get_perspective_field(camera, gravity_geo)
                # get_perspective_field returns [B, 2, H, W] and [B, 1, H, W]
                up_fields.append(u_map_tensor[0].cpu().numpy())
                latitude_fields.append(l_map_tensor[0].cpu().numpy())

        cap.release()

        batch = {
            "seq_name": self.seq_name_prefix + "_" + seq_name,
            "seq_path": [video_path] * len(ids),
            "ids": ids,
            "frame_num": len(ids),
            "images": images,
            "depths": depths,
            "extrinsics": extrinsics,
            "intrinsics": intrinsics,
            "up_fields": up_fields,
            "latitude_fields": latitude_fields,
            "cam_points": cam_points,
            "world_points": world_points,
            "point_masks": point_masks,
            "original_sizes": np.array(original_sizes),
            "roll": np.array(rolls, dtype=np.float32),
            "pitch": np.array(pitches, dtype=np.float32),
            "vfov": np.array(vfovs, dtype=np.float32),
            "k1": np.array([data['k1'] if 'k1' in data else 0.0] * len(ids), dtype=np.float32), # data.get('k1', 0.0)
            "k2": np.array([data['k2'] if 'k2' in data else 0.0] * len(ids), dtype=np.float32), # data.get('k2', 0.0)
            "meta": {
                "type": data['type'],
                "xi": data['xi'], # data.get('xi', 0.0)
                "x_fov": data['x_fov'] if 'x_fov' in data else 0.0, # data.get('x_fov', 0.0)
                "vfov": data['vfov'] if 'vfov' in data else 0.0,
                "near_depth": data["near_depth"]
            }
        }
        return batch
