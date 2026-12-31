#!/usr/bin/env python3
"""Isolated pycolmap worker for per-sequence reconstruction."""
import argparse
import json
import math
import tempfile
import time
import traceback
from pathlib import Path

import pycolmap

PARAM_NAMES = {
    "SIMPLE_PINHOLE":  ["f", "cx", "cy"],
    "PINHOLE":         ["fx", "fy", "cx", "cy"],
    "SIMPLE_RADIAL":   ["f", "cx", "cy", "k1"],
    "RADIAL":          ["f", "cx", "cy", "k1", "k2"],
    "SIMPLE_DIVISION": ["f", "cx", "cy", "k"],
    "SIMPLE_RADIAL_FISHEYE": ["f", "cx", "cy", "k"],
    "OPENCV_FISHEYE":        ["fx", "fy", "cx", "cy", "k1", "k2", "k3", "k4"],
}


def _fail(status, n_total, **extra):
    out = {"ok": False, "status": status, "camera_model": None, "params": None,
           "width": None, "height": None,
           "n_registered": 0, "n_total": n_total, "n_points3d": 0, "n_reconstructions": 0,
           "runtime_s": float("nan"), "t_extract_s": float("nan"),
           "t_match_s": float("nan"), "t_map_s": float("nan"),
           "pycolmap_version": pycolmap.__version__}
    out.update(extra)
    return out


def run_colmap(image_dir: Path, image_list, camera_model: str):
    """Run COLMAP on an ordered sequence and return reconstruction status and shared intrinsics."""
    n_total = len(image_list)
    pycolmap.set_random_seed(0)

    with tempfile.TemporaryDirectory(prefix="colmap_2d3dsmv_") as tmp:
        tmp = Path(tmp)
        db_path = tmp / "database.db"
        sfm_path = tmp / "sfm"
        sfm_path.mkdir()

        t0 = time.perf_counter()
        _ex = pycolmap.FeatureExtractionOptions()
        _ex.num_threads = 1
        pycolmap.extract_features(
            str(db_path), str(image_dir),
            image_names=list(image_list),
            camera_mode=pycolmap.CameraMode.SINGLE,
            reader_options=pycolmap.ImageReaderOptions(camera_model=camera_model),
            extraction_options=_ex,
        )
        t1 = time.perf_counter()

        _mt = pycolmap.FeatureMatchingOptions()
        _mt.num_threads = 1
        pycolmap.match_exhaustive(str(db_path), matching_options=_mt)
        t2 = time.perf_counter()

        opts = pycolmap.IncrementalPipelineOptions()
        opts.ba_refine_focal_length = True
        opts.ba_refine_principal_point = True
        opts.ba_refine_extra_params = True

        # ------------------------------------------------------------------
        #
        opts.random_seed = 0
        opts.num_threads = 1

        recs = pycolmap.incremental_mapping(
            str(db_path), str(image_dir), str(sfm_path), options=opts)
        t3 = time.perf_counter()

    timing = {"runtime_s": round(t3 - t0, 3), "t_extract_s": round(t1 - t0, 3),
              "t_match_s": round(t2 - t1, 3), "t_map_s": round(t3 - t2, 3),
              "pycolmap_version": pycolmap.__version__}

    if not recs:
        return _fail("no_reconstruction", n_total, **timing)

    best = max(recs.values(), key=lambda r: r.num_reg_images())
    cams = list(best.cameras.values())
    if not cams:
        return _fail("no_camera", n_total, n_reconstructions=len(recs), **timing)

    cam = cams[0]
    params = [float(x) for x in cam.params]
    model_name = cam.model.name if hasattr(cam.model, "name") else str(cam.model)

    if not all(math.isfinite(p) for p in params):
        return _fail("non_finite_params", n_total, camera_model=model_name,
                     params=params, n_reconstructions=len(recs), **timing)

    return {
        "ok": True,
        "status": "ok",
        "camera_model": model_name,
        "params": params,
        "param_names": PARAM_NAMES.get(model_name),
        "width": int(cam.width),
        "height": int(cam.height),
        "n_registered": int(best.num_reg_images()),
        "n_total": n_total,
        "n_points3d": int(best.num_points3D()),
        "n_reconstructions": len(recs),
        **timing,
    }


def main():
    ap = argparse.ArgumentParser(description="COLMAP SfM worker (runs in colmap_new2 env)")
    ap.add_argument("--image_dir", required=True)
    ap.add_argument("--image_list", default="",
                    help='Comma-separated image names. By default, use all PNG files in image_dir in sorted order.')
    ap.add_argument("--camera_model", default="SIMPLE_RADIAL", choices=sorted(PARAM_NAMES))
    ap.add_argument("--out_json", required=True)
    a = ap.parse_args()

    image_dir = Path(a.image_dir)
    names = ([s for s in a.image_list.split(",") if s] if a.image_list
             else sorted(p.name for p in image_dir.glob("*.png")))

    try:
        res = run_colmap(image_dir, names, a.camera_model)
    except Exception as e:
        res = _fail(f"worker_exception: {type(e).__name__}: {str(e)[:200]}", len(names))
        res["traceback"] = traceback.format_exc()[-800:]

    with open(a.out_json, "w") as f:
        json.dump(res, f, indent=2)
    print(f"[worker] status={res['status']} ok={res['ok']} → {a.out_json}")


if __name__ == "__main__":
    main()
