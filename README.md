# WaitLift-4D

**Short-Horizon Causal Tracklet Densification and Surface-Aware Semantic-Guided 2D-to-3D 4D Imaging Radar Lifting**

[English](README.md) | [中文](README_zh.md)

[![CI](https://github.com/iLoveTomato11/WaitLift-4D/actions/workflows/ci.yml/badge.svg)](https://github.com/iLoveTomato11/WaitLift-4D/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](#6-environment--installation)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Training-Free](https://img.shields.io/badge/Paradigm-Training--Free%20%7C%20Zero--3D--Label-009E73.svg)](#2-pipeline-overview)
[![Pure CPU Engine](https://img.shields.io/badge/Radar%20Engine-Pure%20CPU%2026.3ms%2Fframe-E69F00.svg)](#3-key-highlights)
[![Dataset](https://img.shields.io/badge/Evaluated%20On-TJ4DRadSet%20(2%2C040%20test%20frames)-0072B2.svg)](#4-documentation-map)

> **Scope & Positioning**: `WaitLift-4D` is a **training-free, zero-3D-label, semantic-guided 2D-to-3D lifting and diagnostic baseline** for calibrated monocular camera + 4D imaging radar perception. It isolates and mitigates three dominant physical failure modes when transferring LiDAR-centric 2D-to-3D lifting to sparse 4D automotive radar—without LiDAR supervision, 3D network retraining, or non-causal future lookahead.  
> **Known Scope Boundary**: Main benchmarks evaluate the 4 canonical closed-set classes (`Car`, `Truck`, `Cyclist`, `Pedestrian`). The best-performing factorized prior (`Decoupled-Dims`) relies on canonical class dimension anchors for metric stability; long-tail `Other`-class analysis and cross-dataset validation are tracked on the roadmap.

---

## 1. Motivation

Directly transferring single-frame 2D-to-3D lifting pipelines (originally built for dense LiDAR) to 4D automotive imaging radar fails for three physical reasons:

- **Extreme Sparsity & Zero-Point Frustums**: On real `TJ4DRadSet`, single-frame `Pedestrian` and `Cyclist` ground-truth boxes contain only `4.32` and `4.98` radar returns on average (`43.02%` and `26.53%` zero-point dropout rates), making single-frame clustering and bounding-box fitting unreliable.
- **Tangential Doppler Blindness**: Instantaneous radar Doppler measures only the line-of-sight radial velocity component, leaving crossing targets with near-zero radial speed and 180-degree heading ambiguity.
- **Front-Surface Depth Bias**: Millimeter-wave radar reflects off the nearest illuminated surface rather than the geometric center. A naive fixed half-length offset corrects rear-facing vehicles but severely overshoots broadside targets.

---

## 2. Pipeline Overview

```mermaid
flowchart LR
    IMG["Image + 4D Radar"] --> DET["2D Detector Cache\n(YOLO-World)"]
    DET --> TRK["2D ByteTrack\nTracklets"]
    IMG --> EGO["Planar 2D RANSAC\nEgo-Velocity"]
    TRK & EGO --> ACC["Causal Accum.\n(k=3..5)"]
    ACC --> VEL["Anisotropic MAP &\nSign Disambig."]
    VEL --> VLM["Factorized VLM\n(CLIP / Qwen2.5-VL)"]
    VLM --> BOX["Ray-OBB Offset\n(opt. Kish Shrink)"]
    BOX --> EVAL["KITTI R40 AP &\nDiagnostics"]
    BOX -.-> STU["Pure-Radar PointPillars\nStudent (564+ FPS)"]
```

*Overview of the WaitLift-4D pipeline: synchronized monocular camera and 4D radar inputs feed frozen 2D tracklets and planar 2D RANSAC ego-velocity compensation into a short-horizon causal accumulator (k = 3 to 5), followed by polar anisotropic MAP velocity fusion with tracklet sign disambiguation, factorized VLM priors, exact ray-OBB surface-to-center offsetting (with optional Kish shrinkage), R40 BEV/3D evaluation, and optional distillation into a pure-radar PointPillars student.*

---

## 3. Key Highlights

Evaluated on all **2,040 frames of the official `TJ4DRadSet` `test` split** (zero external ego-pose files, zero test-set calibration leakage):

- **Sparsity Rescue**: Short-horizon causal accumulation (`k=1` to `k=5`) cuts `Pedestrian`/`Cyclist` zero-point dropout from `19.3%` to `10.0%` (overall matched-target subset; raw single-frame 3D GT dropout is `43.02% / 26.53%`, see §1) and raises `mAP BEV-Off (50m)` from `6.61` to `8.62` (`W3`).
- **Physics-Refined Configuration (`W4_plus`)**: Combining exact ray-OBB intersection, polar anisotropic MAP fusion, 2D planar RANSAC, and tracklet sign disambiguation lifts `W4` from `11.78 / 7.89 / 3.27` to **`16.86 / 10.21 / 3.50`** (`Car BEV@0.5 / mAP BEV-Off / mAP 3D-Off`), and **`25.99 / 15.25 / 5.60`** (`Tangential MOE = 7.90°`) under 2D Oracle boxes.
- **Factorized VLM Decoupling**: Decoupling metric dimensions from `Qwen2.5-VL-7B-Instruct` (4-bit NF4) removes zero-shot continuous size regression variance, reaching **`16.90 / 11.52 / 4.52`** (`Tangential MOE = 20.40°`) on `W4_plus + Decoupled-Dims` across all `3,632` tracked objects.
- **Lightweight Runtime & Pure-Radar Distillation**: The core radar lifting engine runs on pure CPU at `~26.3 ms/frame` (`~38.0 FPS`). Distilling `W4_plus + Decoupled-Dims` into a self-contained pure-PyTorch 4D radar `PointPillars` student yields **`563.9–582.1 FPS`** camera-free/VLM-free inference (`0.43 GiB` VRAM), outperforming `Naive Pseudo` (`W1`) on `Truck BEV@0.5` (`3.06×`), `Pedestrian BEV@0.25` (`2.75×`), and `mAP 3D-Off` (`1.86×`), with detailed `Car` overfitting analysis reported in `EXPERIMENT_RESULTS.md`.

![Surface-to-center offset ablation on TJ4DRadSet](assets/figures/fig2_surface_offset_ablation.png)

*Figure 2: Surface-to-center offset ablation comparing centroid-only (`W0`), fixed half-length (`W1`), view-aware (`W2`, `W5`), and ray-OBB + anisotropic MAP (`W4_plus`) configurations on `TJ4DRadSet`.*

![Qualitative front camera RGB overlay and BEV velocity lifting](assets/figures/fig3_bev_and_projection.png)

*Figure 3: Qualitative front-camera 3D box projection and bird's-eye-view (BEV) velocity lifting produced by `WaitLift-4D` (`W4_plus`) on `TJ4DRadSet`, with radar returns colored by ego-compensated radial velocity `V_r,abs`.*

![Semantic prior latency versus accuracy Pareto frontier](assets/figures/fig5_vlm_pareto.png)

*Figure 5: Latency-vs-accuracy Pareto frontier on `TJ4DRadSet` (`W4_plus`), comparing `DeterministicFallback`, `CLIP ViT-B/32` variants, and `Qwen2.5-VL-7B-Instruct (Decoupled-Dims)`.*

---

## 4. Documentation Map

All documentation is strictly mirrored in **English** and **Chinese** with identical content:

- **Method & Math Formulation**: [`docs/TECHNICAL_SUMMARY.md`](docs/TECHNICAL_SUMMARY.md) | [`docs/TECHNICAL_SUMMARY_zh.md`](docs/TECHNICAL_SUMMARY_zh.md)
- **Full Experimental Results, Diagnostics & Attribution**: [`docs/EXPERIMENT_RESULTS.md`](docs/EXPERIMENT_RESULTS.md) | [`docs/EXPERIMENT_RESULTS_zh.md`](docs/EXPERIMENT_RESULTS_zh.md)

---

## 5. Repository Structure

```text
├── .github/workflows/ci.yml       # Automated pytest CI workflow
├── assets/figures/                # Publication figures (fig1–fig5)
├── configs/
│   ├── dataset.yaml               # Dataset paths & sequence-level train_cal / test split
│   ├── ablations.yaml             # Frozen W0–W5 & W4_plus parameters (calibrated strictly on train_cal)
│   └── vlm.yaml                   # BaseVLMProvider configuration (default: fallback)
├── docs/
│   ├── TECHNICAL_SUMMARY.md       # English mathematical formulation & assumptions
│   ├── TECHNICAL_SUMMARY_zh.md    # Chinese mirror
│   ├── EXPERIMENT_RESULTS.md      # English full tables, diagnostics & footnotes
│   └── EXPERIMENT_RESULTS_zh.md   # Chinese mirror
├── src/waitlift4d/                # Core installable Python package (pure-NumPy/SciPy lifting)
├── scripts/                       # EDA, caching, calibration, VLM & diagnostic scripts
├── tests/                         # Automated unit & integration test suite (pytest)
├── CITATION.cff                   # Citation metadata
├── environment.yml                # Conda environment specification
├── LICENSE                        # MIT License
├── README.md                      # English landing page
└── README_zh.md                   # Chinese landing page
```

---

## 6. Environment & Installation

Core radar lifting, evaluation, and cached VLM replay require only CPU dependencies (`numpy`, `scipy`, `pyyaml`, `pillow`, `matplotlib`, `pytest`). Pure-NumPy Sutherland-Hodgman polygon clipping replaces heavyweight geometry libraries (`shapely` / `pydantic` are not required).

```bash
# Option A: Conda environment
conda env create -f environment.yml
conda activate waitlift4d

# Option B: Editable install into an existing Python 3.11 environment
python -m pip install -e ".[dev]"

# Run complete unit & integration test suite
python -m pytest -v
```

---

## 7. Quick Reproduction Commands

Set `$DATA_ROOT` to your local `TJ4DRadSet` directory (containing `training/` or `image_2/`, `calib/`, `velodyne/`, `label_2/`, and `radar_track_labels/`).

```bash
# 0) 5-second synthetic smoke test (no dataset required)
python -m waitlift4d.cli ablate --synthetic --modes W0,W1,W2,W3,W4,W4_plus,W5 --output-dir outputs/synthetic_demo

export DATA_ROOT="/path/to/TJ4DRadSet"
export PYTHONPATH="src"

# 1) Dataset verification, ego-pose probe, and k=1 vs k=5 sparsity EDA
python scripts/run_eda.py --dataset-root "$DATA_ROOT" --output-dir outputs/tj4d/eda

# 2) Offline 2D detector caching (yolov8s-worldv2 FP16 + per-sequence CPU IoUByteTracker)
python scripts/cache_yolo_world.py --dataset-root "$DATA_ROOT" --split train_cal --track --output outputs/tj4d/cache/detections_train_cal.json
python scripts/cache_yolo_world.py --dataset-root "$DATA_ROOT" --split test --track --output outputs/tj4d/cache/detections_test.json
# Optional (required only for student pseudo-label export on train split):
python scripts/cache_yolo_world.py --dataset-root "$DATA_ROOT" --split train --track --output outputs/tj4d/cache/detections_train.json

# 3) Strictly train_cal-only physical grid calibration (locks configs/ablations.yaml)
python scripts/calibrate_on_train_cal.py --dataset-root "$DATA_ROOT" --det-cache outputs/tj4d/cache/detections_train_cal.json --ablations-config configs/ablations.yaml --output-dir outputs/tj4d/calibration

# 4) Official test ablation (all 2,040 frames, pure CPU) & KITTI export
python -m waitlift4d.cli ablate --dataset-root "$DATA_ROOT" --split test --det-cache outputs/tj4d/cache/detections_test.json --ablations-config configs/ablations.yaml --modes W0,W1,W2,W3,W4,W4_plus,W5 --output-dir outputs/tj4d/ablations --export-kitti-mode W4_plus

# 5) Render figures (fig1-fig4)
python -m waitlift4d.cli viz --dataset-root "$DATA_ROOT" --split test --det-cache outputs/tj4d/cache/detections_test.json --ablations-config configs/ablations.yaml --output-dir outputs/tj4d/figures

# 6) Optional: Factorized VLM ablation & pure-radar PointPillars distillation
python scripts/eval_vlm_ablation.py --dataset-root "$DATA_ROOT" --det-cache outputs/tj4d/cache/detections_test.json --vlm-cache outputs/tj4d/vlm_full_test/vlm_cache_qwen25vl_7b_4bit.json --manifest outputs/tj4d/vlm_full_test/subset_manifest.json
# Note: omit --vlm-cache to export pseudo-labels with DeterministicFallbackProvider
python scripts/export_pseudolabels.py --dataset-root "$DATA_ROOT" --det-cache outputs/tj4d/cache/detections_train.json --vlm-cache outputs/tj4d/vlm_full_train/vlm_cache_qwen25vl_7b_4bit.json --output-json outputs/tj4d/student/pseudo_labels_train.json
python scripts/train_student_pointpillars.py --dataset-root "$DATA_ROOT" --regime waitlift4d_filtered --pseudo-json outputs/tj4d/student/pseudo_labels_train.json --output-dir outputs/tj4d/student/run_filtered
```

> **Reproducing `Table 2` Without GPU**: Both the frozen `4.66 MB` `Qwen2.5-VL-7B-Instruct` (4-bit NF4) cache (`vlm_cache_qwen25vl_7b_4bit.json`) and the test object manifest (`subset_manifest.json`) are attached to the [`v1.0.0` GitHub Release](https://github.com/iLoveTomato11/WaitLift-4D/releases/tag/v1.0.0) so readers can replay all factorized VLM ablations on pure CPU without re-running cloud GPU inference.

---

## 8. Additional Figures

- **Figure 1 — Sparsity & Zero-Point Target Rescue (`k=1` vs. `k=3` vs. `k=5`)**: [`assets/figures/fig1_sparsity_rescue.png`](assets/figures/fig1_sparsity_rescue.png)
- **Figure 4 — 2×2 Paired RGB + Local BEV Failure Mode Analysis Gallery**: [`assets/figures/fig4_failure_gallery.png`](assets/figures/fig4_failure_gallery.png)

---

## 9. References

### Primary Datasets & Benchmarks
- Zheng, L., Ma, Z., Zhu, X., Tan, B., Li, S., Long, K., Sun, W., Chen, S., Zhang, L., Wan, M., Huang, L., & Bai, J. (2022). *TJ4DRadSet: A 4D Radar Dataset for Autonomous Driving*. IEEE ITSC 2022. ([arXiv:2204.13483](https://arxiv.org/abs/2204.13483))
- Palffy, A., Pool, E., Baratam, S., Kooij, J. F. P., & Gavrila, D. M. (2022). *Multi-Class Road User Detection with 3+1D Radar in the View-of-Delft Dataset*. IEEE RA-L 2022.
- Paek, D.-H., Kong, S.-H., & Wijaya, K. T. (2022). *K-Radar: 4D Radar Object Detection for Autonomous Driving in Various Weather Conditions*. NeurIPS 2022.

### Radar Ego-Motion Estimation & 4D Radar 3D Perception
- Kellner, D., Barjenbruch, M., Klappstein, J., Dickmann, J., & Dietmayer, K. (2013). *Instantaneous Ego-Motion Estimation Using Doppler Radar*. IEEE ITSC 2013.
- Liu, J., Zhao, Q., Xiong, W., Huang, T., Han, Q.-L., & Zhu, B. (2023). *SMURF: Spatial Multi-Representation Fusion for 3D Object Detection with 4D Imaging Radar*. IEEE T-IV 2023.
- Xiong, W., Liu, J., Huang, T., Han, Q.-L., Xia, Y., & Zhu, B. (2023). *LXL: LiDAR Excluded Lean 3D Object Detection with 4D Imaging Radar and Camera Fusion*. IEEE T-IV 2023.
- Xia, Z., Tang, Y., Wang, Y., Wang, Z., & Qin, W. (2026). *R4Det: 4D Radar-Camera Fusion for High-Performance 3D Object Detection*. CVPR 2026. ([arXiv:2603.11566](https://arxiv.org/abs/2603.11566))
- Peng, X., et al. (2025). *MoRAL: Motion-aware Multi-Frame 4D Radar and LiDAR Fusion for Robust 3D Object Detection*. ([arXiv:2505.09422](https://arxiv.org/abs/2505.09422))
- Han, J., et al. (2026). *Radar4D-VLM: Proposal-Grounded Temporal 4D Radar Reasoning Across Frozen Language Models*. ([arXiv:2608.04130](https://arxiv.org/abs/2608.04130)) *(Note: radar-only temporal reasoning, distinct from our camera + 4D radar 2D-to-3D lifting setting.)*

### Label-Efficient / Open-Vocabulary 3D Detection & Foundation Models
- You, Y., Diaz-Ruiz, C. A., Wang, Y., Chao, W.-L., Hariharan, B., Campbell, M., & Weinberger, K. Q. (2022). *Unleashing the Power of Repeated Traversals for Unsupervised 3D Object Detection (MODEST)*. CVPR 2022.
- Zhang, L., Yang, A. J., Xiong, Y., Casas, S., Yang, B., Ren, M., & Urtasun, R. (2023). *Towards Unsupervised Object Detection from LiDAR Point Clouds (OYSTER)*. CVPR 2023.
- Lu, Y., Xu, C., Wei, X., Xie, X., Tomizuka, M., Keutzer, K., & Zhang, S. (2023). *Open-Vocabulary Point-Cloud Object Detection without 3D Annotation (OV-3DET)*. CVPR 2023.
- Cao, Y., Zeng, Y., Xu, H., & Xu, D. (2023). *CoDA: Collaborative Novel Box Discovery and Cross-Modal Alignment for Open-Vocabulary 3D Object Detection*. NeurIPS 2023.
- Zhang, H., et al. (2024). *OpenSight: A Simple Open-Vocabulary Framework for LiDAR-Based Object Detection*. ECCV 2024.
- Goel, A., & Khurana, M. (2025). *Just Add Geometry: Gradient-Free Open-Vocabulary 3D Detection Without Human-in-the-Loop*. ([arXiv:2507.13363](https://arxiv.org/abs/2507.13363))
- Cheng, T., Song, L., Ge, Y., Liu, W., Wang, X., & Shan, Y. (2024). *YOLO-World: Real-Time Open-Vocabulary Object Detection*. CVPR 2024.
- Bai, S., et al. (2025). *Qwen2.5-VL Technical Report*. arXiv 2025.

---

## 10. Citation

See [`CITATION.cff`](CITATION.cff) or cite:

```bibtex
@software{waitlift4d2026,
  title   = {WaitLift-4D: Short-Horizon Causal Tracklet Densification and Surface-Aware Semantic-Guided 2D-to-3D 4D Imaging Radar Lifting},
  author  = {Yang, Yuheng},
  year    = {2026},
  license = {MIT}
}
```
