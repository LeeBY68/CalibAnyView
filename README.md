# 📷 CalibAnyView: Beyond Single-View Camera Calibration in the Wild

Boying Li · Cheng Zhang · Weirong Chen · Guyuan Chen · Daniel Cremers · Jianfei Cai · Ian Reid · Hamid Rezatofighi

[Paper](https://arxiv.org/abs/2605.14615v3) · [Project Page](https://leeby68.github.io/CalibAnyView/)

**TL;DR.** We propose CalibAnyView, a unified foundation model that estimates camera intrinsics, lens distortion, and gravity from one or more views in the wild, supporting camera models from pinhole to EUCM.

[Installation](#installation) · [Inference](#inference) · [Benchmarks](#benchmarks) · [Licenses](#licenses)

## 📢 Updates

- \[2026.12.31\] 🎯 **Training, inference, and benchmark evaluation code**

<a name="installation"></a>

## 🛠️ Installation

Run from the source directory with Python 3.10 or newer.

```bash
python -m pip install .
```

<a name="inference"></a>

## ⚡ Inference

Download the [model weights and configuration](https://huggingface.co/BoyingLi68/CalibAnyView/tree/main) into `checkpoints/` from the repository root.

```bash
hf download BoyingLi68/CalibAnyView model.safetensors config.yaml --local-dir checkpoints
```

The images must come from the same camera at the same resolution. Select
the camera model for your lens.

```bash
calibanyview infer image.jpg --checkpoint checkpoints/model.safetensors --camera-model pinhole
calibanyview infer frame1.jpg frame2.jpg --checkpoint checkpoints/model.safetensors --camera-model eucm
```

The commands print intrinsics in original-image pixels and a gravity direction
for each image. Inference uses RGB images and requires no ground truth.

<a name="benchmarks"></a>

## 🎯 Benchmarks

Use `calibanyview eval-single` for independent images and `calibanyview eval`
for multi-view sequences.

### Multi-view evaluation

Download the [benchmark data](https://huggingface.co/datasets/BoyingLi68/CalibAnyView-Benchmark) into `data/benchmarks/` from the repository root.

```bash
hf download BoyingLi68/CalibAnyView-Benchmark --repo-type dataset --local-dir data/benchmarks
```

Run multi-view evaluation on Stanford2D3D with:

```bash
calibanyview eval --dataset stanford2d3d --method calibanyview \
  --data-dir data/benchmarks/stanford2d3d --output-dir results/stanford2d3d \
  --checkpoint checkpoints/model.safetensors --config checkpoints/config.yaml
```

For Stanford2D3D, `eval` reads a shared JSON file and uses the ground-truth camera type for each method that supports it. ScanNet++, Aria RGB, and Aria Gray have no ground-truth camera type labels. For a fair comparison, we select the best camera model for each method and sequence using the command below. By default, `eval` reads the saved JSON for the selected benchmark and method.

Supported methods are CalibAnyView, GeoCalib-pin, GeoCalib-dist, VGGT, G3T, COLMAP, and DroidCalib.

To try all supported camera models and save the best choice for each sequence, run:

```bash
calibanyview eval --dataset scannetpp --method calibanyview \
  --data-dir data/benchmarks/scannetpp --output-dir results/scannetpp-all-types \
  --checkpoint checkpoints/model.safetensors --config checkpoints/config.yaml --camera-selection all-types
```

You can also use `all-types` with GeoCalib-dist or COLMAP.

#### Fast evaluation

We also propose a faster version that solves at quarter resolution while achieving similar accuracy.

```bash
calibanyview eval --dataset stanford2d3d --method calibanyview \
  --data-dir data/benchmarks/stanford2d3d --output-dir results/stanford2d3d-fast \
  --checkpoint checkpoints/model.safetensors --config checkpoints/config.yaml -- --solver_scale 0.25
```

<a name="licenses"></a>

## 📜 Licenses

The bundled components retain their respective upstream licenses in
`LICENSE.txt`, `licenses/`, and `thirdparty/`.

## 💡 Acknowledgements

We thank the authors and contributors of DINOv2, GeoCalib, AnyCalib, VGGT, G3T, COLMAP, and DroidCalib for sharing their excellent work.

## 📚 Citation

```bibtex
@inproceedings{li2027calibanyview,
  title     = {CalibAnyView: Beyond Single-View Camera Calibration in the Wild},
  author    = {Li, Boying and Zhang, Cheng and Chen, Weirong and Chen, Guyuan and
               Cremers, Daniel and Cai, Jianfei and Reid, Ian and Rezatofighi, Hamid},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
