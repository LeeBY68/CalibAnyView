<h1 align="center">📷 CalibAnyView: Beyond Single-View Camera Calibration in the Wild</h1>

<p align="center">
  <a href="https://leeby68.github.io/">Boying Li</a><sup>1</sup> ·
  <a href="https://chengzhag.github.io/">Cheng Zhang</a><sup>1</sup> ·
  <a href="https://wrchen530.github.io/">Weirong Chen</a><sup>2</sup> ·
  <a href="https://dblp.org/pid/199/7509.html">Guyuan Chen</a><sup>3</sup> ·
  <a href="https://www.professoren.tum.de/cremers-daniel">Daniel Cremers</a><sup>2</sup> ·
  <a href="https://jianfei-cai.github.io/">Jianfei Cai</a><sup>1</sup> ·
  <a href="https://mbzuai.ac.ae/academics/faculty-directory/ian-reid/">Ian Reid</a><sup>4</sup> ·
  <a href="https://research.monash.edu/en/persons/hamid-rezatofighi/">Hamid Rezatofighi</a><sup>1</sup>
</p>

<p align="center">
  <sup>1</sup> Monash University ·
  <sup>2</sup> Technical University of Munich ·
  <sup>3</sup> Zhejiang University ·
  <sup>4</sup> Mohamed bin Zayed University of Artificial Intelligence (MBZUAI)
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2605.14615v3">Paper</a> ·
  <a href="https://leeby68.github.io/CalibAnyView/">Project Page</a>
</p>

**TL;DR.** We propose CalibAnyView, a unified foundation model that estimates camera intrinsics, lens distortion, and gravity from one or more views in the wild, supporting camera models from pinhole to EUCM.

<p align="center">
  <a href="#installation">Installation</a> ·
  <a href="#inference">Inference</a> ·
  <a href="#benchmarks">Benchmarks</a>
</p>

## 📢 Updates

- \[2026.12.31\] 🎯 **Released model, benchmark data, and code for training, inference, and evaluation.**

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

### Single-view evaluation

Follow [GeoCalib's instructions](https://github.com/cvg/GeoCalib#stanford2d3d) to download the Stanford2D3D single-view benchmark into `data/stanford2d3d`, then run the evaluation.

```bash
calibanyview eval-single --datasets stanford2d3d \
    --data-dir data/stanford2d3d --output-dir results \
    --checkpoint checkpoints/model.safetensors --config checkpoints/config.yaml --crop_square
```

## 💡 Acknowledgements

We thank the authors and contributors of [DINOv2](https://github.com/facebookresearch/dinov2), [GeoCalib](https://github.com/cvg/GeoCalib), [AnyCalib](https://github.com/javrtg/AnyCalib), [VGGT](https://github.com/facebookresearch/vggt), [G3T](https://github.com/g3t-paper/g3t), [COLMAP](https://github.com/colmap/colmap), and [DroidCalib](https://github.com/boschresearch/DroidCalib) for sharing their excellent work.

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
