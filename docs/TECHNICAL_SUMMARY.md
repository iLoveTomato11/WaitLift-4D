# WaitLift-4D: Technical Summary

[English](TECHNICAL_SUMMARY.md) | [中文](TECHNICAL_SUMMARY_zh.md)

**Short-Horizon Causal Tracklet Densification and Surface-Aware Semantic-Guided 2D-to-3D 4D Imaging Radar Lifting**  
*Training-Free, Zero-3D-Label Camera + 4D Imaging Radar Lifting Architecture*

---

## 1. Problem Formulation & Physical Bottlenecks

2D-to-3D lifting pipelines designed for dense LiDAR degrade severely when applied directly to automotive 4D imaging radar because of three coupled physical bottlenecks:

- **Extreme Sparsity & Zero-Point Frustums**: On `TJ4DRadSet`, single-frame `Pedestrian` and `Cyclist` ground-truth boxes contain only `4.32` and `4.98` radar points on average (`43.02%` and `26.53%` zero-point dropout rates), making single-frame clustering and bounding-box fitting unreliable.
- **Tangential Doppler Blindness**: Radar Doppler measures only the radial velocity projection along the line of sight. Crossing targets exhibit $V_r \approx 0$, yielding no reliable motion direction and introducing $\pm\pi$ heading ambiguity.
- **View-Angle-Dependent Front-Surface Bias**: Millimeter-wave reflections concentrate on the nearest illuminated bumper or side panel rather than the object center. A fixed $l/2$ offset aligns rear-facing cars but overshoots broadside vehicles along the radial ray.

Rather than relying on single-frame lifting—or paying the training and non-causal lookahead cost of offline global optimization—`WaitLift-4D` investigates what a strictly causal short horizon ($k = 3\text{–}5$ frames, 200–400 ms) combined with radar reflection geometry and pluggable factorized VLM priors can recover with zero 3D supervision on ego-pose-free 4D automotive radar.

---

## 2. Physics-First Mathematical Formulation

### 2.1 RANSAC Ego-Velocity Compensation & Causal Point Accumulation

Because the public `TJ4DRadSet` release package contains `0` external `SE(3)` ego-pose files (`has_ego_pose = false`), ego velocity is estimated per frame from stationary background returns via **3D pure-translation RANSAC** under $V_r \approx -\mathbf{v}_{\text{ego}}\cdot\hat{\mathbf{r}}$ (with automatic rank-check fallback to planar `vz = 0` when vertical ray spread is narrow, mitigating $v_z$ under-determination). Absolute radial velocity is then computed as:

$$\tilde{V}_{r,i} = V_{r,i} + \hat{\mathbf{v}}_{\text{ego}}^{(t)} \cdot \hat{\mathbf{r}}_i$$

Historical frustum points along each 2D `IoUByteTracker` tracklet are warped from frame $\tau \in [t-k+1, t]$ into current radar frame $t$ using exact relative poses when available, or integrated translational ego-velocity otherwise:

$$\mathbf{p}_{\tau \to t} = \mathbf{R}_{t}^{-1}\mathbf{R}_{\tau}\mathbf{p}_{\tau} + \mathbf{t}_{\tau \to t} \quad\text{(when }SE(3)\text{ available)}, \qquad \mathbf{p}_{\tau \to t} = \mathbf{p}_{\tau} - \sum_{s=\tau}^{t-1}\hat{\mathbf{v}}_{\text{ego}}^{(s)}\Delta t_s \quad\text{(pose-free)}$$

When turning residuals exceed the calibrated threshold (`turn_residual_threshold = 0.50`), the effective horizon shrinks adaptively to $k_{\text{eff}} \le 3$ to limit rotational smear. Each accumulated return receives an exponential time-SNR weight:

$$w_i = \exp(-\lambda_t |\Delta\tau|) \cdot \sigma\!\left(\frac{P_i - \mu_P}{\sigma_P}\right)$$

To guard against 2D tracker ID-switch contamination, accumulated points are filtered by a radial-velocity consistency gate:

$$|\tilde{V}_{r,i} - \operatorname{median}(\tilde{V}_r)| \le 2.5\,\text{m/s}$$

### 2.2 Closed-Form MAP Orthogonal Velocity & Heading Fusion

Per-frame ego-compensated cluster XY centroids $\{\mathbf{c}_\tau\}$ over the causal window yield the weighted least-squares tracklet velocity:

$$\mathbf{v}_{\text{trk}} = \frac{\sum_{\tau} w_\tau (\mathbf{c}_\tau - \bar{\mathbf{c}})(t_\tau - \bar{t})}{\sum_{\tau} w_\tau (t_\tau - \bar{t})^2}$$

Omnidirectional tracklet displacement $\mathbf{v}_{\text{trk}}$ and median cluster Doppler $\tilde{V}_{r,m}$ admit an exact closed-form maximum a posteriori (MAP) orthogonal update:

$$\hat{\mathbf{v}}_m = \mathbf{v}_{\text{trk}} + \frac{\sigma_{\text{trk}}^2}{\sigma_{\text{trk}}^2 + \sigma_D^2}\left(\tilde{V}_{r,m} - \mathbf{v}_{\text{trk}}\cdot\hat{\mathbf{r}}_m\right)\hat{\mathbf{r}}_m$$

Object heading switches deterministically across three regimes:
- **`map_fusion`**: Uses $\operatorname{atan2}(\hat{v}_{m,y}, \hat{v}_{m,x})$ when $\|\hat{\mathbf{v}}_m\|_2 > 0.8\,\text{m/s}$.
- **`l_shape`**: Uses the PCA principal axis of the accumulated point cluster when $n_{\text{accum}} \ge 20$.
- **`prior_fallback`**: Falls back to the visual `facing_hint` / prior orientation otherwise.

### 2.3 View-Angle-Aware Surface-to-Center Offset, Robust `Z`, & Kish-$n_{\text{eff}}$ Shrinkage

Given the weighted 25%-quantile front-surface point $\mathbf{p}_{\text{front}}$ and relative viewing angle $\psi = \hat{\theta}_m - \phi_r$, the geometric center offset interpolates smoothly between $l_m/2$ (rear/front) and $w_m/2$ (broadside):

$$d_{\text{off}}(\psi; l_m, w_m) = \frac{1}{2}\!\left(l_m|\cos\psi| + w_m|\sin\psi|\right)\gamma_{\text{surf}}$$

Vertical center $z_c$ is estimated by `estimate_robust_z_center` (`src/waitlift4d/lifting/surface_offset.py`): it uses the weighted median $z_{\text{med}}$ of radar cluster elevations to suppress ground/overhead multipath; when $n \ge 4$ and the trimmed elevation span $z_{q90} - z_{q10}$ lies within $[0.35 h_m, 1.35 h_m]$, it blends gently with the trimmed midpoint:

$$z_c = 0.6\,z_{\text{med}} + 0.4\,\frac{z_{q10} + z_{q90}}{2}$$

Observed cluster dimensions $\mathbf{s}_{\text{obs}}$ are shrunk toward canonical class anchors $\bar{\mathbf{s}}_c$ using the Kish effective sample size $n_{\text{eff}}$:

$$n_{\text{eff}} = \frac{\left(\sum_i w_i\right)^2}{\sum_i w_i^2}$$

$$\alpha_m = \frac{n_{\text{eff}}}{n_{\text{eff}} + n_0}$$

$$\hat{\mathbf{s}}_m = (1-\alpha_m)\bar{\mathbf{s}}_c + \alpha_m\operatorname{clip}(\mathbf{s}_{\text{obs}},\,0.7\bar{\mathbf{s}}_c,\,1.35\bar{\mathbf{s}}_c)$$

A fixed-height diagnostic variant (`kish_shrinkage_lw` / `W5_fixed_h`) applies the shrinkage update strictly to $(l_m, w_m)$ while locking height $\hat{h}_m = \bar{h}_c$ to isolate vertical pitch-noise sensitivity in strict 3D IoU.

---

## 3. Complete Hyperparameter Disclosure (`configs/ablations.yaml`)

| Parameter | Locked Value | Role | Selection Source |
| :--- | :---: | :--- | :--- |
| `fps` | `10.0` | Nominal sensor frame rate (Hz) | Dataset spec |
| `window_k` / `adaptive_turn_k` | `5` / `3` | Causal window & turning fallback | Fixed design |
| `turn_residual_threshold` | `0.50` | RANSAC turning residual gate | Calibrated on `train_cal` |
| `ransac_inlier_threshold` | `0.50` | Static-return Doppler inlier gate (m/s) | Fixed design |
| `ego_min_inlier_ratio` | `0.25` | Minimum static-inlier ratio for planar RANSAC fallback | Fixed design |
| `vel_consistency_gate_mps` | `2.5` | Anti-ID-switch radial Doppler gate (m/s) | Fixed design |
| `spatial_gate_m` | `3.5` | Spatial accumulation gate (m) | Fixed design |
| `lambda_t` | `1.5` | Exponential temporal decay rate | Fixed design |
| `mu_p` / `sigma_p` | `15.0` / `5.0` | Radar SNR sigmoid center / scale | Fixed design |
| `sigma_trk` / `sigma_d` | `1.2`* / `0.25` | Tracklet vs. Doppler uncertainty (m/s) | Fixed design |
| `anisotropic_tang_shrink` | `0.02` | Far-range tangential shrinkage coefficient ($c_t$) | Fixed design |
| `v_min_heading_mps` | `0.8` | Minimum speed for `map_fusion` (m/s) | Fixed design |
| `l_shape_min_pts` | `20` | Minimum points for PCA `l_shape` heading | Fixed design |
| `front_quantile` | `0.25` | Front-surface weighted range quantile | Fixed design |
| `gamma_surf` | `0.85` | Surface-to-center offset calibration factor | Calibrated on `train_cal` |
| `n0_shrink` | `25.0` | Kish-$n_{\text{eff}}$ shrinkage half-weight | Calibrated on `train_cal` |
| `shrinkage_voxel_size_m` | `0.4` | Spatial voxel size for `decorr_kish_lw` (m) | Fixed design |
| `shrink_clip_min` / `max` | `0.70` / `1.35` | Relative observed-dimension clip bounds | Fixed design |

*\*Scalar `sigma_trk = 1.2` applies to `W4`/`W5`; `W4_plus` uses polar anisotropic uncertainty `(0.8, 0.4, 0.05)`.*

---

## 4. Factorized VLM Prior Integration (`DecoupledVLMProvider`)

`WaitLift-4D` exposes a pluggable `BaseVLMProvider` interface (`DeterministicFallbackProvider`, OpenAI-compatible API, Gemini, and local 4-bit vision-language models). Naive end-to-end substitution of `Qwen2.5-VL-7B-Instruct` (4-bit NF4) improves semantic classification and visual facing accuracy—resolving frequent `Pedestrian -> Cyclist` confusions—but degrades 3D/BEV AP because uncalibrated zero-shot continuous metric dimension regression introduces substantially higher variance across all classes.

`DecoupledVLMProvider` (`src/waitlift4d/vlm/base.py`) factorizes VLM outputs into four independently selectable modes without fine-tuning:

- **`Full`**: Applies VLM predictions to class label, visual `facing_hint`, and metric 3D dimensions.
- **`Decoupled-Dims`**: Retains VLM class correction and visual `facing_hint`, while routing metric 3D dimensions back to statistical canonical anchors (matching the VLM-predicted class).
- **`Decoupled-Facing`**: Keeps baseline class and canonical anchor dimensions while replacing only `facing_hint`, isolating the effect of visual orientation cues.
- **`Decoupled-Class`**: Retains VLM class correction (with its corresponding canonical anchor dimensions) and keeps baseline `facing_hint`, isolating semantic class correction alone.

---

## 5. Geometric & Velocity-Fusion Refinements (`W4_plus`)

Five univariate physics refinements are integrated into the core lifting engine (accessible via `--modes W4_plus` and opt-in YAML/config flags):

1. **Planar 2D RANSAC with Dynamic-Scene Fallback (`planar_2d_ransac`)**: Solves the 2D ground-plane ego-velocity constraint ($v_z = 0$) with an explicit minimum static-inlier guard (`ego_min_inlier_ratio = 0.25`) that falls back safely when dynamic foreground clutter dominates.
2. **Exact Ray-OBB Intersection (`ray_obb`)**: Replaces the projected support-function half-width with the exact ray-oriented-bounding-box intersection distance:
   $$d_{\text{ray}}(\psi) = \min\!\left(\frac{l_m/2}{|\cos\psi|},\; \frac{w_m/2}{|\sin\psi|}\right)$$
   raising `W4` `Car BEV@0.5` from `11.78` to `16.82` (`+5.04`).
3. **Polar Anisotropic MAP Velocity Fusion (`anisotropic_map`)**: Replaces scalar $\sigma_{\text{trk}}^2$ with polar-basis uncertainty ($\sigma_{\text{trk},r} = 0.8\,\text{m/s}$, $\sigma_{\text{trk},t}(r) = 0.4 + 0.05 r\,\text{m/s}$) and applies mild far-range tangential regularization:
   $$\text{tang\_shrink} = \operatorname{clip}\!\left(\frac{1}{1 + c_t\,\sigma_{\text{trk},t}^2},\; 0.5,\; 1.0\right), \quad c_t = 0.02$$
   exposed via `anisotropic_tang_shrink`.
4. **Tracklet Displacement Sign Disambiguation (`vtrk_sign`)**: Aligns undirected `l_shape` and `prior_fallback` principal axes with the causal tracklet displacement vector $\mathbf{v}_{\text{trk}}$ ($\mathbf{u}\cdot\mathbf{v}_{\text{trk}} \ge 0$), cutting `Tangential MOE` by `2.7°–3.2°` with zero AP loss.
5. **Spatial Voxel-Decorrelated Kish $n_{\text{eff}}$ (`decorr_kish_lw`)**: Aggregates duplicate specular returns inside `shrinkage_voxel_size_m = 0.4 m` 3D voxels before computing Kish effective sample size, lifting `W5_fixed_h` `Car BEV@0.5` from `11.71` to `13.70` (`+1.99`).

---

## 6. Pure-4D-Radar `RadarPointPillars` Distillation

To benchmark camera-free/VLM-free deployment, `src/waitlift4d/student/pointpillars.py` implements a self-contained pure-PyTorch `RadarPointPillars` detector using 5-channel radar input `[X, Y, Z, V_r_comp, Power]`:
- **Ignore-Zone Soft Focal Loss**: Dense unlabeled radar clusters (above `ignore_points_thresh` outside positive box footprints) are masked from hard-negative penalties during pseudo-label training.
- **BEV Decoding & NMS**: `decode_predictions()` performs `3×3` heatmap peak extraction followed by optional class-aware greedy BEV NMS (`nms_iou_thresh = 0.3`) to suppress multi-peak duplicate boxes on long vehicles.
- **Zero-Leakage Evaluation**: Checkpoints are selected strictly on 5 held-out `train` sequences (`val_sub`), never touching `test`.

---

## 7. Remaining Assumptions & Future Work (`v1.1`)

1. **Yaw-Rate & Lever-Arm Ego Compensation**: On sharp turning sequences (`seq_17`, `seq_24`), solving explicitly for $\omega_z$ and $\boldsymbol{\omega}\times\mathbf{p}$ remains planned for `v1.1`.
2. **Temporal Frame-Decay Decorrelation**: `decorr_kish_lw` currently decorrelates spatial voxels only; temporal frame-to-frame autocorrelation decay is left for `v1.1`.
3. **Closed-Set Anchor Boundary & Open-Vocab `Other` Recall**: Replacing the frozen `yolov8s-worldv2` 2D detector is required to unlock `Cyclist` and long-tail `Other` recall.
4. **Cross-Dataset Generalization**: Validation on `View-of-Delft` (3+1D radar) and `K-Radar` is planned for `v1.1`.

For all quantitative results (`Table 1`, extended `Table 2`, `W4_plus` refinements, `CLIP` comparisons, and pure-radar distillation), see [**`EXPERIMENT_RESULTS.md`**](./EXPERIMENT_RESULTS.md).
