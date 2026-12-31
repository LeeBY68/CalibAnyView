"""
OpenPano-mv Dataset (multi-view rendered from HDR panoramas).

Dataset layout (shared with PanShot v2):
- meta-{split}/*.json    : list of match dicts, each with "videos": [{cam_id, pose, vfov, params, k1_hat|alpha+beta, ...}]
- videos-{split}/*.mp4   : 81 frames, 640x640
- pose-{split}/*.npy     : (81, 3, 4) c2w matrices

Differences from PanShot_v2:
- No PanFlow near_plane_depth       -> near_depth = 1.0
- No captioned-{split}.jsonl        -> caption   = ""
- No filtered-{split}.txt           -> no id-level filtering
- cam_id vocabulary: "pinhole", "radial:1", "eucm"
- vfov in meta is RADIANS (v2's vfov is degrees) -> convert on load
- Intrinsics available via params array; we still let v2's get_data recompute
  focal from vfov, since params are consistent with vfov by construction.

eucm is not yet supported by the shared v2 get_data path (which only handles
pinhole/simple_radial/radial/simple_divisional/ucm). We drop eucm entries at
init with a warning; a follow-up will add an eucm branch.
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


class OpenPanoMVDataset(PanshotDatasetV2):
    seq_name_prefix = "openpano_mv"

    """OpenPano-mv loader — reuses PanshotDatasetV2.get_data."""

    def __init__(
        self,
        common_conf,
        split: str = "train",
        OPENPANOMV_DIR: str = "data/OpenPano-mv",
        min_num_images: int = 12,
        len_train: int = 100000,
        len_test: int = 2000,
        skip_eucm: bool = False,
    ):
        # Bypass PanshotDatasetV2.__init__ (it wants PANSHOT_DIR / PANFLOW_DIR etc.)
        # Call the grandparent BaseDataset.__init__ directly.
        BaseDataset.__init__(self, common_conf=common_conf)

        self.common_conf = common_conf
        self.training = (split == "train")
        self.split = split

        # Keep the attribute name PANSHOT_DIR so inherited get_data keeps working.
        self.PANSHOT_DIR = Path(OPENPANOMV_DIR)
        self.PANFLOW_DIR = None

        meta_dir = self.PANSHOT_DIR / f"meta-{split}"
        meta_files = sorted(meta_dir.glob("*.json"))
        if not meta_files:
            raise RuntimeError(f"No meta json under {meta_dir}")

        self.metas = []
        self.sequence_list = []
        cam_id_counter = Counter()
        dropped_eucm = 0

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

                    # Map cam_id -> v2 loader's `type` vocabulary
                    if cam_id == "pinhole":
                        vtype = "pinhole"
                    elif cam_id == "radial:1":
                        vtype = "simple_radial"
                    elif cam_id == "eucm":
                        vtype = "eucm"
                    else:
                        # unknown cam_id: skip defensively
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

                    meta = {
                        "video_id": video["video"],
                        "pose_id": video["pose"],
                        "type": vtype,
                        "cam_id_raw": cam_id,
                        "xi": 0.0,
                        "x_fov": 0.0,
                        "y_fov": vfov_deg,
                        "vfov": vfov_deg,   # v2 get_data treats vfov as degrees
                        "k1": k1,
                        "k2": 0.0,
                        "k1_hat": float(video.get("k1_hat", 0.0)),
                        "alpha": alpha,
                        "beta": beta,
                        "near_depth": 1.0,
                        "caption": "",
                        "params": params,
                    }
                    self.metas.append(meta)
                    self.sequence_list.append(meta["video_id"])

        print("\n" + "=" * 50)
        print(f"  [OPENPANO_MV] INIT SPLIT: {split.upper()}  ".center(50, "="))
        print(f"  [STATUS] meta files scanned: {len(meta_files)}")
        print(f"  [STATUS] raw cam_id counts:  {dict(cam_id_counter)}")
        print(f"  [STATUS] dropped eucm:       {dropped_eucm}")
        print(f"  [RESULT] usable sequences:   {len(self.metas)}")
        print("=" * 50 + "\n")

        # Fields the shared get_data / __getitem__ path expects.
        self.min_num_images = min_num_images
        self.use_flexible_res = common_conf.get("use_flexible_res", False)
        self.allow_duplicate_img = common_conf.get("allow_duplicate_img", False)
        self.inside_random = common_conf.get("inside_random", False)
        # up-field definition for EUCM GT (see panshot_v2.py) — mv skips v2's
        # __init__ so it must set this itself.
        self.meta_store = {m["video_id"]: m for m in self.metas}

        self.len_train = len_train if split == "train" else len_test

        logging.info(
            f"OpenPanoMVDataset[{split}] initialized: "
            f"{len(self.metas)} sequences (virtual len={self.len_train})."
        )
