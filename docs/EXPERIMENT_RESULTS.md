# WaitLift-4D: Experimental Results & Diagnostics

[English](EXPERIMENT_RESULTS.md) | [中文](EXPERIMENT_RESULTS_zh.md)

> **Dataset**: Official `TJ4DRadSet` (`test` split: all `11` sequences, `2,040` frames, `7,163` GT objects within 50 m; `train_cal`: `3` disjoint sequences `seq_08/14/24`, `426` frames, zero sequence overlap).  
> **Unified Protocol**: All tables below share `DeterministicFallbackProvider()` as the baseline prior — **zero cross-table drift**.  
> **Verification Status**: `58/58` local `pytest` passed (`56` core CPU + `2` optional PyTorch student tests; CI without PyTorch reports `56 passed, 1 skipped` module); VLM replay cache `0` misses; zero external `SE(3)` ego-pose files (`has_ego_pose = false`).

---

## 1. Experimental Setup & Environment

### 1.1 Compute & Software Environment

| Node | Hardware | OS / Python | Core Packages | Verification |
| :--- | :--- | :--- | :--- | :--- |
| **Local Workstation** | CPU + RTX 3050 Laptop (4 GB VRAM) | Windows / `Python 3.11.15` | `torch 2.5.0+cu118`, `ultralytics 8.4.39`, `numpy`, `scipy`, `matplotlib`, `cv2`, `pytest 9.2.0` | `58/58` local `pytest` passed (`56` CPU + `2` PyTorch); 2D cache peak `660.29 MB` |
| **Cloud GPU Instance** | RTX 2080 Ti (22 GB VRAM) | Linux / `Python 3.12.3` | `torch 2.16.0+cu132`, `torchvision 0.29.2+cu132`, `transformers 5.27.1`, `accelerate 1.16.0`, `bitsandbytes 0.51.0`, `jinja2>=3.1.6` | `3,632/3,632` objects inferred; peak VRAM `6.11 GiB` (`49.2 min`) |

### 1.2 Calibration & Evaluation Protocol
- **Zero-Leakage Calibration (`train_cal`, `seq_08/14/24`, `426` frames)**: 27-point grid search locked `gamma_surf = 0.85`, `n0_shrink = 25.0`, `turn_residual_threshold = 0.50` (`Car BEV@0.5: 1.56 -> 4.86`, `mAP BEV-Off: 0.39 -> 1.21`, `Broadside |Δd|: 0.54 m -> 0.32 m`).
- **Unified Prior Protocol**: All quantitative tables share `DeterministicFallbackProvider()` as the baseline prior (`Facing Acc / Cov = 34.59% / 74.25%` under direct manifest evaluation). All turning-residual counts use `estimate_ego_velocity(..., max_iters=64, turn_residual_thresh=0.50)`.

---

## 2. `Table 1`: Unified Physical Module Ablation (`TJ4DRadSet` Official `test`, 2,040 Frames)

| Mode | Car BEV@0.5 | Car 3D@0.5 | mAP BEV-Off (50m) | mAP 3D-Off (50m) | Oblique $\|\Delta d\|$ (m) | Broadside $\|\Delta d\|$ (m) | Tangential MOE (°) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`W0`** (`k=1`, `none`, `zero`) | 2.35 | 0.00 | 5.84 | 3.32 | 0.608 | 0.491 | 3.63* |
| **`W1`** (`k=1`, `fixed`, `zero`) | 13.43 | 1.63 | 8.08 | 2.97 | 0.530 | 1.347 | 3.73* |
| **`W2`** (`k=1`, `view_aware`, `prior_or_doppler`) | 9.45 | 0.79 | 6.61 | 2.39 | 0.551 | 1.407 | 17.63 |
| **`W3_k3`** (`k=3`, `view_aware`, `doppler_only`) | 11.56 | 0.78 | 7.80 | 3.17 | 0.481 | 0.881 | 36.27 |
| **`W3`** (`k=5`, `view_aware`, `doppler_only`) | **13.53** | 1.15 | **8.62** | **3.42** | **0.434** | 0.605 | 48.11 |
| **`W4`** (`k=5`, `view_aware`, `map_fusion`) | 11.78 | 1.31 | 7.89 | 3.27 | 0.495 | 0.361 | 23.75 |
| **`W5`** (`k=5`, `kish_shrinkage l,w,h`) | 11.71 | 0.54 | 7.84 | 2.80 | 0.453 | **0.355** | **23.23** |
| **`W5_fixed_h`** (`k=5`, `kish_shrinkage_lw`) | 11.71 | 0.54 | 7.84 | 2.85 | 0.453 | **0.355** | **23.23** |

*\*Hardcoded `yaw=0` (`W0/W1`) scores `3.63°/3.73°` because `71.9%` of matched tangential GT boxes are static and `95.04%` have `|gt_yaw| < 10°`.*  
*Reference Supervised Scale (published PointPillars on `TJ4DRadSet`, NOT a training-free baseline): `Car BEV-50m@0.5 = 23.06`, `Car 3D-50m@0.5 = 12.63`, `Pedestrian BEV-50m@0.25 = 35.24`, `Cyclist BEV-50m@0.5 = 21.62`.*

---

## 3. Geometric & Velocity-Fusion Refinements (`W4_plus`)

All five geometric and velocity-fusion refinements (four tabulated univariate ablations below plus tracklet sign disambiguation `vtrk_sign` integrated into `W4_plus`) **independently improve** the baseline on the official 2,040-frame `test` split (zero retraining, unified `DeterministicFallbackProvider()`):

| Single-Variable Ablation | Car BEV@0.5 | Car 3D@0.5 | mAP BEV-Off | mAP 3D-Off | Oblique $\|\Delta d\|$ (m) | Broadside $\|\Delta d\|$ (m) | Tangential MOE (°) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `W4` (baseline `view_aware`, isotropic, 3D RANSAC) | 11.78 | 1.31 | 7.89 | 3.27 | 0.495 | 0.361 | 23.75 |
| **`W4 + ray_obb`** (exact ray-OBB intersection) | **16.82** (`+5.04`) | **1.51** | **10.19** (`+2.30`) | **3.50** | 0.528 | 0.476 | 23.92 |
| **`W4 + anisotropic_map`** (polar $\Sigma_{\text{trk}}$) | **11.85** | 1.31 | **7.92** | **3.28** | **0.494** | 0.361 | **21.08** (`-2.67°`) |
| **`W4 + planar_2d_ransac`** ($v_z=0$ + dynamic fallback) | **11.80** | 1.31 | **7.90** | **3.28** | **0.494** | **0.357** | 23.78 |
| `W5_fixed_h` (standard Kish) | 11.71 | 0.54 | 7.84 | 2.85 | 0.453 | **0.355** | 23.23 |
| **`W5_fixed_h + decorr_kish_lw`** (voxel-decorrelated) | **13.70** (`+1.99`) | **1.28** (`+0.74`) | **8.44** (`+0.60`) | **3.06** | 0.463 | 0.377 | 23.23 |

### Combined Champion (`W4_plus` = `ray_obb` + `anisotropic_map` + `planar_2d_ransac` + `vtrk_sign`)

| Variant | Car BEV@0.5 | Car 3D@0.5 | Truck BEV@0.5 | Ped BEV@0.25 | mAP BEV-Off (50m) | mAP 3D-Off (50m) | Radar-Sup mAP BEV-Off | Oblique $\|\Delta d\|$ | Broadside $\|\Delta d\|$ | Tangential MOE (°) | CPU (ms/f) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`W4_plus + Fallback`** | 16.86 | 1.51 | **5.94** | 18.03 | 10.21 | 3.50 | 12.06 | 0.527 | 0.478 | 21.66 | 26.45 |
| **`W4_plus + Decoupled-Dims (Qwen2.5-VL-7B)`** | **16.90** | **1.53** | 5.90 | **23.27** | **11.52** | **4.52** | **13.77** | **0.499** | **0.465** | **20.40** | **26.31** |

- **Principled 180° Sign-Flip Fix (`vtrk_sign`)**: Aligning undirected `l_shape` / `prior_fallback` principal axes with the tracklet displacement vector `v_trk` cuts `Tangential MOE` on `W4 + Decoupled-Dims` from `25.19° -> 22.02°` (`-3.17°`) and on `W5 + Decoupled-Dims` from `24.69° -> 22.01°` (`-2.68°`) with **zero AP loss**.

---

## 4. `Table 2`: Factorized VLM Prior & Lightweight `CLIP` Pareto Comparison (2,040 Frames / 3,632 Objects)

| Variant | Latency (ms/box) | Class Acc (%) | Dim MAE (m) | Facing Acc / Cov (%) | Car BEV@0.5 | mAP BEV-Off | mAP 3D-Off | Tangential MOE (°) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`W5 + Fallback`** | **0.020** | 85.58 | 0.3609 | 34.59 / 74.25 | 11.71 | 7.84 | 2.80 | 23.23 |
| **`W5 + Full (Qwen2.5-VL-7B)`** | 808.6 | **90.14** | 0.4944 | **56.15 / 94.29** | 9.46 | 5.02 | 0.74 | 25.42 |
| **`W5 + Decoupled-Facing`** | 808.6 | 85.58 | 0.3609 | **56.15 / 94.29** | 11.73 | 7.94 | 3.03 | 26.80 |
| **`W5 + Decoupled-Class`** | 808.6 | **90.14** | **0.3562** | 34.59 / 74.25 | 11.71 | 8.99 | 3.64 | 21.40 |
| **`W5 + Decoupled-Dims`** | 808.6 | **90.14** | **0.3562** | **56.15 / 94.29** | 11.73 | 9.09 | 3.72 | 24.69 |
| **`W3 + Decoupled-Dims`** | 808.6 | **90.14** | **0.3562** | **56.15 / 94.29** | 13.62 | 9.99 | 4.48 | 54.22 |
| **`W4 + Decoupled-Dims + vtrk_sign`** | 808.6 | **90.14** | **0.3562** | **56.15 / 94.29** | 11.81 | 9.44 | 4.03 | 22.02 |
| **`W4_plus + Decoupled-Dims`** | 808.6 | **90.14** | **0.3562** | **56.15 / 94.29** | **16.90** | **11.52** | **4.52** | **20.40** |
| **`W4 + CLIP (ViT-B/32)`** *(5-cls blind)* | 2.88 | 60.27 | — | — | 9.35 | 6.99 | 3.06 | **17.76** |
| **`W4_plus + CLIP (ViT-B/32)`** *(5-cls blind)* | 2.88 | 60.27 | — | — | 12.47 | 8.51 | 3.30 | **18.16** |
| **`W4_plus + CLIP (ViT-B/32)`** *(4-cls closed-set)* | 12.97* | 71.43 | — | — | 13.69 | 9.50 | 3.20 | 18.68 |
| **`W4_plus + CLIP (ViT-B/32)`** *(4-cls + `label_2d` prior)* | 12.97* | 87.23 | — | — | 16.88 | 10.50 | 3.60 | 21.60 |

- **Factorized Attribution**:
  - **Dimension anchor stabilization** (`Decoupled-Dims` vs. `Full`): **`+4.07 mAP BEV-Off / +2.98 mAP 3D-Off`** (`5.02/0.74 -> 9.09/3.72`).
  - **Semantic class correction** (`Decoupled-Class` vs. `Fallback`): **`+1.15 mAP BEV-Off / +0.84 mAP 3D-Off`** (`7.84/2.80 -> 8.99/3.64`) — >90% of `Decoupled-Dims`'s gain over `Fallback`.
  - **Visual facing hint** (`Decoupled-Facing` vs. `Fallback`): **`+0.10 mAP BEV-Off / +0.23 mAP 3D-Off`**.
- **Pareto Takeaway (`CLIP` vs. `Qwen2.5-VL-7B`)**: The original zero-shot `CLIP ViT-B/32` rows (`60.27%` `Class Acc`, `2.88 ms/box` forward pass) used a **5-class blind prompt** (including a broad `"Other"` prompt and **without** `label_2d` prior), whereas `Qwen2.5-VL-7B` receives both `label_2d` and `radar_stats`. Under a fair control protocol (removing `"Other"` -> **4-class closed-set**; adding soft `0.5 × CLIP + 0.5 × onehot(label_2d)` prior), `CLIP` climbs from **`60.27% -> 71.43% -> 87.23%`** `Class Acc` and `W4_plus` rises from **`12.47 / 8.51 / 3.30 -> 13.69 / 9.50 / 3.20 -> 16.88 / 10.50 / 3.60`**, beating `W4_plus + Fallback` (`16.86 / 10.21 / 3.50`) while remaining `~62×` faster than `Qwen2.5-VL-7B` (`12.97*` vs `808.6 ms/box`). Still, **`W4_plus + Decoupled-Dims (Qwen2.5-VL-7B)`** (`90.14%` `Class Acc`, `16.90 / 11.52 / 4.52`, `Tangential MOE = 20.40°`) remains the highest-accuracy teacher for distillation. *(`*12.97 ms/box` includes local disk image read + preprocessing on RTX 3050; `num_gt_matched = 3,063` at 2D IoU ≥ 0.30.)*
- **`Other`-Class Open-Vocab Boundary**: Among `105` 50 m `Other` GT instances on `test`, **`0`** were recalled by the frozen `yolov8s-worldv2` prompt cache, confirming our tightened *Semantic-Guided* positioning.

---

## 5. Root-Cause Audits, 2D Oracle Ceiling, Turning Scan & PR Calibration

### 5.1 Unified `W2 -> W3_k3` Single-Variable Unconfounding
- `W2 (k=1, prior_or_doppler)` == `W2_doppler (k=1, doppler_only)`: **`9.45 / 6.61 / 2.39`**, `Tangential MOE = 17.63°`.
- `W3_k3_prior (k=3, prior_or_doppler)` == `W3_k3 (k=3, doppler_only)`: **`11.56 / 7.80 / 3.17`**, `Tangential MOE = 36.27°`.
- 100% of the `W2 -> W3_k3` gain comes from short-horizon causal accumulation (`k=1 -> k=3`).

### 5.2 Diagnostic Root Causes & Turning Scan
1. **`Tangential MOE` Paradox**: On `map_fusion` (`~97%` of the tangential bucket), `Decoupled-Dims` reduced error (`22.02° -> 20.22°`); the raw average rose solely due to 9 rare `l_shape`/`prior_fallback` 180° sign flips (resolved by `vtrk_sign`).
2. **`Cyclist BEV@0.5 = 0.00`**: Only `556 / 1,965` (`28.3%`) of 50 m `Cyclist` GT match any 2D detection, and `337 / 556` (`60.6%`) are misclassified as `Pedestrian`.
3. **`W0 Tangential MOE = 3.63°` Bias**: `71.9%` (`174/242`) are static and `95.04%` have `|gt_yaw| < 10°`.
4. **33-Sequence Turning Scan (Non-Test `TJ4DRadSet`, `max_iters=64`)**: Only **2 sequences** contain frames with `turn_res > 0.50`: `seq_24` (`52/140` frames, `max=4.242`, in `train_cal`) and `seq_17` (`22/143` frames, `max=0.963`, held-out `val_turn` candidate); all 31 remaining `train` and all 11 `test` sequences (`max=0.217`) have `0` frames `> 0.50`.

### 5.3 2D Oracle Ceiling Probe (`test`, 2,040 Frames)

| Configuration | Car BEV@0.5 | Car 3D@0.5 | Cyclist BEV@0.5 | mAP BEV-Off (50m) | mAP 3D-Off (50m) | Tangential MOE (°) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`2D-Oracle + W3`** | 25.91 | 3.83 | 4.14 | 14.80 | 5.14 | 18.86 |
| **`2D-Oracle + W4_plus`** | **25.99** | **4.27** | **4.18** | **15.25** | **5.60** | **7.90** |

*With Oracle 2D boxes, `W4_plus` achieves `Car BEV@0.5 = 25.99` (exceeding the published supervised PointPillars reference `23.06`) and `Tangential MOE = 7.90°`, isolating 2D detection/tracking recall as the primary remaining bottleneck.*

### 5.4 `train_cal` Pseudo-Label Confidence PR Calibration (`W4_plus`)

| Score Thresh | Kept | Prec@0.25 (%) | Rec@0.25 (%) | Prec@0.50 (%) | Rec@0.50 (%) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.05` | 761 | 65.70 | 31.19 | 30.49 | 14.47 |
| `0.15` | 706 | 69.12 | 30.44 | 32.58 | 14.35 |
| **`0.25` (balanced)** | **599** | **74.46** | **27.82** | **37.40** | **13.97** |
| `0.30` | 517 | 76.02 | 24.52 | 39.85 | 12.85 |
| `0.40` | 286 | 77.62 | 13.85 | 44.41 | 7.92 |

---

## 6. Pure-Radar `PointPillars` Distillation Ladder (`test`, 2,040 Frames)

Using the identical self-contained pure-PyTorch `RadarPointPillars` architecture (`src/waitlift4d/student/pointpillars.py`, 5-channel `[X, Y, Z, V_r_comp, Power]`, `epochs=40`, `batch_size=16`, `lr=1.5e-3`, `seed=42`, checkpoint selected on held-out `val_sub` of 5 `train` sequences — **zero `test` leakage**):

- **`train` Qwen2.5-VL-7B Cache**: `10,910 / 10,910` crops inferred on RTX 3090 (`56.5 min`, `3.22 obj/s`, peak VRAM `6.55 GiB`).
- **Pseudo-Label Exports** (33 `train` seqs: `28 train_sub`, `5 val_sub`): `naive` `W1` kept `10,186 / 10,186` boxes; `waitlift4d_filtered` (`W4_plus + Decoupled-Dims`, `comb_score >= 0.25`, `n_accum >= 2`) kept `7,674 / 10,564` boxes (`vlm_hits = 10,564 / 0 misses`).

| Regime (Modalities at Test) | Car BEV@0.5 | Car 3D@0.5 | Truck BEV@0.5 | Cyclist BEV@0.5 *(0.25)* | Ped BEV@0.25 | mAP BEV@0.25 | mAP BEV-Off | mAP 3D-Off | Recovery vs. Oracle (BEV / 3D) | Peak VRAM | Train Time | Test FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Teacher Zero-Shot`** (`W4_plus + Decoupled-Dims`, Cam+Radar+VLM) | **16.90** | 1.53 | 5.90 | 0.00 *(—)* | **23.27** | 22.40 | **11.52** | **4.52** | 107.9% / 123.8% | — | — | CPU 38.0 |
| **`Naive Pseudo Student`** (`W1` raw, Pure 4D Radar) | 8.21 | 0.59 | 0.18 | 0.57 *(5.11)* | 1.69 | 7.86 | 2.66 | 0.35 | 24.9% / 9.6% | 0.435 GiB | 673.9 s | **582.1** |
| **`WaitLift-4D Filtered Student`** (`W4_plus + Decoupled-Dims + Ignore Zone`, Pure 4D Radar) | 2.85 | 0.00 | **0.55** | 0.36 *(5.27)* | **4.64** | 7.68 | 2.10 | **0.65** | 19.7% / **17.8%** | **0.433 GiB** | **652.6 s** | 563.9 |
| **`Same-Codebase Supervised Oracle`** (33-seq 3D GT, Pure 4D Radar) | 13.24 | **4.91** | **11.08** | **17.43** *(49.21)* | 0.97 | **23.39** | 10.68 | 3.65 | 100.0% / 100.0% | 0.439 GiB | 807.7 s | 580.1 |

### Empirical Findings & Limitations
- **Inference Efficiency**: Pure-radar `PointPillars` students run at **`563.9–582.1 FPS`** (`~15×` faster than pure-CPU teacher lifting, with zero camera and zero VLM at inference time) in only `0.43–0.44 GiB` VRAM. *(Timing protocol note: `FPS` measures post-voxelization forward pass + heatmap decoding only, excluding `_radar_5ch` ego-velocity estimation and CPU voxelization.)*
- **Reproducibility Details**: `_radar_5ch` uses `planar_2d=True, max_iters=64` for ego-velocity compensation, and training applies **`2×` frame oversampling** on frames containing `Cyclist` or `Pedestrian`.
- **Where `WaitLift-4D Filtered Student` Outperforms `Naive Pseudo`**: `Truck BEV@0.5` **`0.55` vs `0.18` (`3.06×`)**, `Pedestrian BEV@0.25` **`4.64` vs `1.69` (`2.75×`, and `4.78×` over same-codebase Oracle `0.97`)**, `Cyclist BEV@0.25` **`5.27` vs `5.11`**, and **`mAP 3D-Off` `0.65` vs `0.35` (`1.86×`, `17.8%` vs `9.6%` of Oracle)**. Both students also recover non-zero `Cyclist BEV@0.5` (`0.36–0.57`) from a `0.00` teacher.
- **`Car` Performance Analysis & Overfitting Diagnosis**: `Naive Pseudo` achieved higher `Car BEV@0.5` (`8.21` vs `2.85`, `62.0%` of Oracle `13.24`). Both pseudo-label students peaked sharply at epoch 10 before overfitting (`loss -> 0.006–0.017`, `val_sub_mAP_BEV` dropping after ep 10). Diagnostic analysis attributes the `Filtered Student` `Car` drop to three mechanisms: (1) `ignore_mask` suppresses hard clutter negatives while the `3×3` positive protection zone is smaller than a full `~4.35 m` car footprint, (2) the logged `s42` evaluation decoded heatmaps via `3×3` max-pooling only without BEV NMS (`decode_predictions()` supports `nms_iou_thresh=0.3`), and (3) strict filtering dropped `27.4%` of boxes (`7,674 / 10,564`) without data augmentation. Tighter early stopping (`eval_every=2`), milder filtering, and stronger augmentation remain priorities for future work.

---

## 7. Signature Figures

- **Figure 1 — Sparsity & Zero-Point Target Rescue (`k=1` vs. `k=3` vs. `k=5`)**: [`../assets/figures/fig1_sparsity_rescue.png`](../assets/figures/fig1_sparsity_rescue.png)
- **Figure 2 — Surface-to-Center Offset Ablation**: [`../assets/figures/fig2_surface_offset_ablation.png`](../assets/figures/fig2_surface_offset_ablation.png)
- **Figure 3 — Qualitative Front Camera RGB Overlay + BEV Velocity Lifting**: [`../assets/figures/fig3_bev_and_projection.png`](../assets/figures/fig3_bev_and_projection.png)
- **Figure 4 — 2×2 Paired RGB + Local BEV Failure Mode Analysis Gallery**: [`../assets/figures/fig4_failure_gallery.png`](../assets/figures/fig4_failure_gallery.png)
- **Figure 5 — Semantic Prior Latency vs. Accuracy Pareto Frontier**: [`../assets/figures/fig5_vlm_pareto.png`](../assets/figures/fig5_vlm_pareto.png)
