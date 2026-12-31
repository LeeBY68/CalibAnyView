# Dataset preparation

The CLI takes local paths. A training root for `--config paper` contains these
directories. Keep the original metadata and image or video geometry together.

| Directory relative to the training root | Contents |
| --- | --- |
| `OpenPano_v1/Laval/openpano/openpano` | `train.csv`, `val.csv` and the matching image directories. The CSV has `fname`, `roll`, `pitch` and `vfov` in radians. |
| `OpenPano_v1/Laval/openpano/openpano_radial` | Same layout with radial coefficients in the CSV. |
| `OpenPano-mv` | `meta-{split}`, `videos-{split}` and `pose-{split}`. The recipe uses `train` and `val`. |
| `PanShot_v3` | Same multi-view layout, with optional `filtered-{split}.txt`. The recipe uses `train` and `test`. |

The `meta-test`, `videos-test` and `pose-test` directories form each multi-view
evaluation root. Stanford2D3D has pinhole, radial and EUCM ground truth.
ScanNet++ uses the original KB4 camera. Aria uses native Fisheye624 with
`gt_params15` transformed to the output image geometry. The paired sequence
manifest has the form `{"video_stems": ["clip_a", "clip_b"]}`.

## Rendered data from PanShot-calib

Run these commands from a local PanShot-calib checkout with its rendering
dependencies and licensed inputs available. The command arguments were checked
against the source at revision `a66250851deb4f69c1f169e06cad9f56775166c0`.
The bundle does not include the datasets or rendered splits.

```bash
python -m tools.process_openpano_mv split=train openpano_root=/path/to/openpano \
  camerabench_pose_root=/path/to/poses out_root=/path/to/data out_name=OpenPano-mv
python -m tools.process_panshot split=train panflow_root=/path/to/panflow \
  panshot_root=/path/to/panshot out_name=PanShot_v3
python -m tools.process_2d3ds_mv split=test data_root=/path/to/2d3ds-panoramas \
  camerabench_pose_root=/path/to/poses out_root=/path/to/benchmarks out_name=2d3ds-mv
```

OpenPano-mv also needs its validation split. PanShot requires the matching
CameraBench, PanFlow and matching metadata from its own preparation workflow.
Generate its test split with the same recipe before validating.

## ScanNet++ and Aria

Run these commands from the extracted CalibAnyView source directory.

```bash
python tools/process_scannetpp_mv.py --root /path/to/scannetpp/data --out /path/to/scannetpp-mv
python tools/process_aria_mv.py --root /path/to/aria --out /path/to/aria-rgb \
  --subset /path/to/sequence_names.txt --streams 214-1 --target_vfov 102
python tools/process_aria_mv.py --root /path/to/aria --out /path/to/aria-gray \
  --subset /path/to/sequence_names.txt --streams 1201-1 1201-2 --target_vfov 0
```

ScanNet++ processing reads `dslr/colmap/cameras.txt` and its associated images
and poses. Aria processing requires Project Aria Tools and the local ADT files.
These processors accept `--help` and `--dry_run`. Full rendering and data
conversion belong on a compute machine.

The benchmark manifest lists unique sequence stems in evaluation order. Each
listed stem must resolve to a readable local video, its matching pose array
and metadata, with sufficient frames for the chosen frame plan. Use
original-image intrinsics and preserve the correspondence between frame
indices and pose rows. The evaluation scores the declared test cohort.

## Single-view evaluation

Prepare an `images/` directory and an `images.csv` with `fname`, `roll`,
`pitch`, `vfov`, `height` and `width` columns. Angles use radians, and image
names are relative to `images/`. Supply the prepared root to
`calibanyview eval-single --data-dir`.

Legacy UCM metadata in prepared sequence or training data may require an
authorized UCPE `camera_control.py`. Set `CALIBANYVIEW_UCPE_CAMERA_CONTROL`
to its local path when using that metadata.
