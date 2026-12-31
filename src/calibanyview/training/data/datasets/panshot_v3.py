"""
PanShot_v3 dataset loader.

Structure (matches PanShot_v2 file layout):
- meta-{split}/*.json     : list of match dicts with "videos": [...]
- videos-{split}/*.mp4    : 81 frames
- pose-{split}/*.npy      : (81, 3, 4) c2w
- filtered-{split}.txt    : optional whitelist of video ids

Schema differences vs PanShot_v2 (relevant to loader):
- videos[] uses "cam_id" (pinhole / radial:1 / eucm) instead of "type"
- vfov is in RADIANS (v2 was degrees)
- No captioned-{split}.jsonl  -> caption = ""
- No PanFlow near_plane_depth -> near_depth = 1.0
- pinhole params: [fx, fy, cx, cy]
- radial:1 params: [..., k1]
- eucm  params: [..., alpha, beta]

Approach: reuse PanshotDatasetV2.get_data by pre-mapping meta into v2's
vocabulary (`type`, `vfov` in degrees, `k1`, etc.). eucm dropped for now.
"""

import os
import os.path as osp
import json
import logging
import math
from pathlib import Path
from collections import Counter

from calibanyview.training.data.datasets.panshot_v2 import PanshotDatasetV2
from calibanyview.training.data.base_dataset import BaseDataset


class PanshotDatasetV3(PanshotDatasetV2):
    seq_name_prefix = "panshot_v3"

    def __init__(
        self,
        common_conf,
        split: str = "train",
        PANSHOT_DIR: str = "data/PanShot_v3",
        min_num_images: int = 12,
        len_train: int = 50000,
        len_test: int = 2000,
        skip_eucm: bool = False,
        use_filtered_txt: bool = True,
    ):
        # Skip v2's __init__ (needs PANFLOW_DIR, expects "type" field).
        BaseDataset.__init__(self, common_conf=common_conf)

        self.common_conf = common_conf
        self.training = (split == "train")
        self.split = split

        self.PANSHOT_DIR = Path(PANSHOT_DIR)
        self.PANFLOW_DIR = None

        meta_dir = self.PANSHOT_DIR / f"meta-{split}"
        meta_files = sorted(meta_dir.glob("*.json"))
        if not meta_files:
            raise RuntimeError(f"No meta json under {meta_dir}")

        # Optional filtered whitelist
        allowed = None
        if use_filtered_txt:
            filt = self.PANSHOT_DIR / f"filtered-{split}.txt"
            if filt.exists():
                with open(filt, "r") as f:
                    allowed = set(line.strip() for line in f if line.strip())
                print(f"[PANSHOT_V3] filtered-{split}.txt: {len(allowed)} entries whitelisted")
            else:
                print(f"[PANSHOT_V3] filtered-{split}.txt not found, no id filtering")

        self.metas = []
        self.sequence_list = []
        cam_id_counter = Counter()
        dropped_eucm = 0
        dropped_filter = 0

        for mf in meta_files:
            with open(mf, "r") as f:
                matches = json.load(f)
            for match in matches:
                for video in match.get("videos", []):
                    cam_id = video.get("cam_id")
                    cam_id_counter[cam_id] += 1

                    if cam_id == "eucm" and skip_eucm:
                        dropped_eucm += 1
                        continue

                    if cam_id == "pinhole":
                        vtype = "pinhole"
                    elif cam_id == "radial:1":
                        vtype = "simple_radial"
                    elif cam_id == "eucm":
                        vtype = "eucm"
                    else:
                        continue

                    video_id = video["video"]
                    if allowed is not None and video_id not in allowed:
                        dropped_filter += 1
                        continue

                    vfov_rad = float(video["vfov"])
                    vfov_deg = math.degrees(vfov_rad)

                    params = video.get("params", [])
                    # params layout:
                    #   pinhole  : [fx, fy, cx, cy]
                    #   radial:1 : [fx, fy, cx, cy, k1]
                    #   eucm     : [fx, fy, cx, cy, alpha, beta]
                    k1 = float(params[4]) if (vtype == "simple_radial" and len(params) >= 5) else 0.0
                    alpha = float(video.get("alpha", params[4] if vtype == "eucm" else 0.0))
                    beta = float(video.get("beta", params[5] if (vtype == "eucm" and len(params) >= 6) else 0.0))

                    self.metas.append({
                        "video_id": video_id,
                        "pose_id": video["pose"],
                        "type": vtype,
                        "cam_id_raw": cam_id,
                        "xi": 0.0,
                        "x_fov": 0.0,
                        "y_fov": vfov_deg,
                        "vfov": vfov_deg,
                        "k1": k1,
                        "k2": 0.0,
                        "k1_hat": float(video.get("k1_hat", 0.0)),
                        "alpha": alpha,
                        "beta": beta,
                        "near_depth": 1.0,
                        "caption": "",
                        "params": params,
                    })
                    self.sequence_list.append(video_id)

        print("\n" + "=" * 50)
        print(f"  [PANSHOT_V3] INIT SPLIT: {split.upper()}  ".center(50, "="))
        print(f"  [STATUS] meta files scanned : {len(meta_files)}")
        print(f"  [STATUS] raw cam_id counts  : {dict(cam_id_counter)}")
        print(f"  [STATUS] dropped eucm       : {dropped_eucm}")
        print(f"  [STATUS] dropped by filter  : {dropped_filter}")
        print(f"  [RESULT] usable sequences   : {len(self.metas)}")
        print("=" * 50 + "\n")

        self.min_num_images = min_num_images
        self.use_flexible_res = common_conf.get("use_flexible_res", False)
        self.allow_duplicate_img = common_conf.get("allow_duplicate_img", False)
        self.inside_random = common_conf.get("inside_random", False)
        # up-field definition for EUCM GT (see panshot_v2.py) — v3 skips v2's
        # __init__ so it must set this itself.
        self.meta_store = {m["video_id"]: m for m in self.metas}

        self.len_train = len_train if split == "train" else len_test
        logging.info(
            f"PanshotDatasetV3[{split}] initialized: "
            f"{len(self.metas)} sequences (virtual len={self.len_train})."
        )
