# WaitLift-4D：实验结果与诊断报告

[English](EXPERIMENT_RESULTS.md) | [中文](EXPERIMENT_RESULTS_zh.md)

> **评测数据集**：官方 `TJ4DRadSet`（`test` 集：全部 `11` 条序列、`2,040` 帧、50 m 内 `7,163` 个 GT 目标；`train_cal`：`3` 条无重叠序列 `seq_08/14/24`、`426` 帧，零序列泄漏）。  
> **统一协议**：本文全部表格均显式使用 `DeterministicFallbackProvider()` 作为基准先验——**跨表零漂移**。  
> **验证状态**：本地 `58/58 pytest` 通过（`56` 项核心 CPU 测试 + `2` 项可选 PyTorch 学生测试；无 PyTorch 的 CI 环境显示 `56 passed, 1 skipped` 模块）；VLM 缓存回放 `0` misses；无外部 `SE(3)` 自车位姿文件（`has_ego_pose = false`）。

---

## 1. 实验设置与运行环境

### 1.1 硬件与软件环境

| 节点 | 硬件 | OS / Python | 核心依赖版本 | 验证状态 |
| :--- | :--- | :--- | :--- | :--- |
| **本地工作站** | CPU + RTX 3050 Laptop (4 GB VRAM) | Windows / `Python 3.11.15` | `torch 2.5.0+cu118`, `ultralytics 8.4.39`, `numpy`, `scipy`, `matplotlib`, `cv2`, `pytest 9.2.0` | 本地 `58/58 pytest` 通过（`56` CPU + `2` PyTorch）；2D 缓存峰值 `660.29 MB` |
| **云端 GPU 实例** | RTX 2080 Ti (22 GB VRAM) | Linux / `Python 3.12.3` | `torch 2.16.0+cu132`, `torchvision 0.29.2+cu132`, `transformers 5.27.1`, `accelerate 1.16.0`, `bitsandbytes 0.51.0`, `jinja2>=3.1.6` | `3,632/3,632` 目标推理完成；峰值显存 `6.11 GiB`（`49.2 min`） |

### 1.2 校准与评测协议
- **零泄漏校准（`train_cal`，`seq_08/14/24`，`426` 帧）**：27 点网格搜索锁定 `gamma_surf = 0.85`、`n0_shrink = 25.0`、`turn_residual_threshold = 0.50`（`Car BEV@0.5: 1.56 -> 4.86`、`mAP BEV-Off: 0.39 -> 1.21`、`Broadside |Δd|: 0.54 m -> 0.32 m`）。
- **统一先验协议**：本文全部定量表格均采用 `DeterministicFallbackProvider()` 作为基准先验（清单直评 `Facing Acc / Cov = 34.59% / 74.25%`）。转弯残差统计均统一采用 `estimate_ego_velocity(..., max_iters=64, turn_residual_thresh=0.50)`。

---

## 2. `Table 1`：统一口径物理模块消融（`TJ4DRadSet` 官方 `test` 集 2,040 帧）

| Mode | Car BEV@0.5 | Car 3D@0.5 | mAP BEV-Off (50m) | mAP 3D-Off (50m) | Oblique $\|\Delta d\|$ (m) | Broadside $\|\Delta d\|$ (m) | Tangential MOE (°) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`W0`**（`k=1`, `none`, `zero`） | 2.35 | 0.00 | 5.84 | 3.32 | 0.608 | 0.491 | 3.63* |
| **`W1`**（`k=1`, `fixed`, `zero`） | 13.43 | 1.63 | 8.08 | 2.97 | 0.530 | 1.347 | 3.73* |
| **`W2`**（`k=1`, `view_aware`, `prior_or_doppler`） | 9.45 | 0.79 | 6.61 | 2.39 | 0.551 | 1.407 | 17.63 |
| **`W3_k3`**（`k=3`, `view_aware`, `doppler_only`） | 11.56 | 0.78 | 7.80 | 3.17 | 0.481 | 0.881 | 36.27 |
| **`W3`**（`k=5`, `view_aware`, `doppler_only`） | **13.53** | 1.15 | **8.62** | **3.42** | **0.434** | 0.605 | 48.11 |
| **`W4`**（`k=5`, `view_aware`, `map_fusion`） | 11.78 | 1.31 | 7.89 | 3.27 | 0.495 | 0.361 | 23.75 |
| **`W5`**（`k=5`, `kish_shrinkage l,w,h`） | 11.71 | 0.54 | 7.84 | 2.80 | 0.453 | **0.355** | **23.23** |
| **`W5_fixed_h`**（`k=5`, `kish_shrinkage_lw`） | 11.71 | 0.54 | 7.84 | 2.85 | 0.453 | **0.355** | **23.23** |

*\*硬编码 `yaw=0`（`W0/W1`）得分 `3.63°/3.73°`，源于切向桶 `71.9%` 为静止目标且 `95.04%` 满足 `|gt_yaw| < 10°`。*  
*监督基线量级参照（已发表 `TJ4DRadSet` PointPillars，非免训练对比目标）：`Car BEV-50m@0.5 = 23.06`、`Car 3D-50m@0.5 = 12.63`、`Pedestrian BEV-50m@0.25 = 35.24`、`Cyclist BEV-50m@0.5 = 21.62`。*

---

## 3. 几何与速度融合精炼（`W4_plus`）

五项底层几何与速度融合精炼（下表四项单变量消融外加集成于 `W4_plus` 的轨迹符号消歧 `vtrk_sign`）在官方 2,040 帧 `test` 集上**全部独立取得正收益**（零重训，统一 `DeterministicFallbackProvider()`）：

| 单变量消融 | Car BEV@0.5 | Car 3D@0.5 | mAP BEV-Off | mAP 3D-Off | Oblique $\|\Delta d\|$ (m) | Broadside $\|\Delta d\|$ (m) | Tangential MOE (°) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `W4`（基线 `view_aware`、各向同性、3D RANSAC） | 11.78 | 1.31 | 7.89 | 3.27 | 0.495 | 0.361 | 23.75 |
| **`W4 + ray_obb`**（精确射线-OBB 交距） | **16.82**（`+5.04`） | **1.51** | **10.19**（`+2.30`） | **3.50** | 0.528 | 0.476 | 23.92 |
| **`W4 + anisotropic_map`**（极坐标 $\Sigma_{\text{trk}}$） | **11.85** | 1.31 | **7.92** | **3.28** | **0.494** | 0.361 | **21.08**（`-2.67°`） |
| **`W4 + planar_2d_ransac`**（$v_z=0$ + 动态回退） | **11.80** | 1.31 | **7.90** | **3.28** | **0.494** | **0.357** | 23.78 |
| `W5_fixed_h`（原始 Kish） | 11.71 | 0.54 | 7.84 | 2.85 | 0.453 | **0.355** | 23.23 |
| **`W5_fixed_h + decorr_kish_lw`**（体素去相关） | **13.70**（`+1.99`） | **1.28**（`+0.74`） | **8.44**（`+0.60`） | **3.06** | 0.463 | 0.377 | 23.23 |

### 综合冠军（`W4_plus` = `ray_obb` + `anisotropic_map` + `planar_2d_ransac` + `vtrk_sign`）

| 变体 | Car BEV@0.5 | Car 3D@0.5 | Truck BEV@0.5 | Ped BEV@0.25 | mAP BEV-Off (50m) | mAP 3D-Off (50m) | Radar-Sup mAP BEV-Off | Oblique $\|\Delta d\|$ | Broadside $\|\Delta d\|$ | Tangential MOE (°) | CPU (ms/f) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`W4_plus + Fallback`** | 16.86 | 1.51 | **5.94** | 18.03 | 10.21 | 3.50 | 12.06 | 0.527 | 0.478 | 21.66 | 26.45 |
| **`W4_plus + Decoupled-Dims (Qwen2.5-VL-7B)`** | **16.90** | **1.53** | 5.90 | **23.27** | **11.52** | **4.52** | **13.77** | **0.499** | **0.465** | **20.40** | **26.31** |

- **通用几何 180° 消歧（`vtrk_sign`）**：将 `l_shape` / `prior_fallback` 无向主轴与轨迹位移向量 `v_trk` 做内积符号对齐后，在 **AP 零损失**前提下将 `W4 + Decoupled-Dims` 的 `Tangential MOE` 从 `25.19°` 降至 **`22.02°`（`-3.17°`）**，`W5 + Decoupled-Dims` 从 `24.69°` 降至 **`22.01°`（`-2.68°`）**。

---

## 4. `Table 2`：因子解耦 VLM 与轻量 `CLIP` 帕累托对比（2,040 帧 / 3,632 目标）

| 变体 | 延迟 (ms/box) | Class Acc (%) | Dim MAE (m) | Facing Acc / Cov (%) | Car BEV@0.5 | mAP BEV-Off | mAP 3D-Off | Tangential MOE (°) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`W5 + Fallback`** | **0.020** | 85.58 | 0.3609 | 34.59 / 74.25 | 11.71 | 7.84 | 2.80 | 23.23 |
| **`W5 + Full (Qwen2.5-VL-7B)`** | 808.6 | **90.14** | 0.4944 | **56.15 / 94.29** | 9.46 | 5.02 | 0.74 | 25.42 |
| **`W5 + Decoupled-Facing`** | 808.6 | 85.58 | 0.3609 | **56.15 / 94.29** | 11.73 | 7.94 | 3.03 | 26.80 |
| **`W5 + Decoupled-Class`** | 808.6 | **90.14** | **0.3562** | 34.59 / 74.25 | 11.71 | 8.99 | 3.64 | 21.40 |
| **`W5 + Decoupled-Dims`** | 808.6 | **90.14** | **0.3562** | **56.15 / 94.29** | 11.73 | 9.09 | 3.72 | 24.69 |
| **`W3 + Decoupled-Dims`** | 808.6 | **90.14** | **0.3562** | **56.15 / 94.29** | 13.62 | 9.99 | 4.48 | 54.22 |
| **`W4 + Decoupled-Dims + vtrk_sign`** | 808.6 | **90.14** | **0.3562** | **56.15 / 94.29** | 11.81 | 9.44 | 4.03 | 22.02 |
| **`W4_plus + Decoupled-Dims`** | 808.6 | **90.14** | **0.3562** | **56.15 / 94.29** | **16.90** | **11.52** | **4.52** | **20.40** |
| **`W4 + CLIP (ViT-B/32)`** *（5 类盲测）* | 2.88 | 60.27 | — | — | 9.35 | 6.99 | 3.06 | **17.76** |
| **`W4_plus + CLIP (ViT-B/32)`** *（5 类盲测）* | 2.88 | 60.27 | — | — | 12.47 | 8.51 | 3.30 | **18.16** |
| **`W4_plus + CLIP (ViT-B/32)`** *（4 类闭集）* | 12.97* | 71.43 | — | — | 13.69 | 9.50 | 3.20 | 18.68 |
| **`W4_plus + CLIP (ViT-B/32)`** *（4 类 + `label_2d` 先验）* | 12.97* | 87.23 | — | — | 16.88 | 10.50 | 3.60 | 21.60 |

- **因子归因**：
  - **尺寸锚点止损**（`Decoupled-Dims` vs. `Full`）：**`+4.07 mAP BEV-Off / +2.98 mAP 3D-Off`**（`5.02/0.74 -> 9.09/3.72`）。
  - **语义类别纠偏**（`Decoupled-Class` vs. `Fallback`）：**`+1.15 mAP BEV-Off / +0.84 mAP 3D-Off`**（`7.84/2.80 -> 8.99/3.64`），占 `Decoupled-Dims` 相对 `Fallback` 总增益的 90% 以上。
  - **视觉朝向提示**（`Decoupled-Facing` vs. `Fallback`）：**`+0.10 mAP BEV-Off / +0.23 mAP 3D-Off`**。
- **帕累托结论（`CLIP` vs. `Qwen2.5-VL-7B`）**：原始零样本 `CLIP ViT-B/32`（`Class Acc = 60.27%`，纯前向 `2.88 ms/box`）采用的是**5 类盲测提示**（含宽泛 `"Other"` 提示且**未输入** `label_2d` 先验），而 `Qwen2.5-VL-7B` 同时接收了 `label_2d` 与 `radar_stats`。在公平对照协议下（去掉 `"Other"` → **4 类闭集**；加入软先验融合 `0.5 × CLIP + 0.5 × onehot(label_2d)`），`CLIP` 的 `Class Acc` 依次升至 **`60.27% → 71.43% → 87.23%`**，`W4_plus` 相应提升至 **`12.47 / 8.51 / 3.30 → 13.69 / 9.50 / 3.20 → 16.88 / 10.50 / 3.60`**，小幅超越 `W4_plus + Fallback`（`16.86 / 10.21 / 3.50`）且速度仍比 `Qwen2.5-VL-7B` 快约 `62×`（`12.97*` vs `808.6 ms/box`）。综合最高精度的蒸馏教师仍为 **`W4_plus + Decoupled-Dims (Qwen2.5-VL-7B)`**（`90.14%`、`16.90 / 11.52 / 4.52`、`Tangential MOE = 20.40°`）。*（`*12.97 ms/box` 含 RTX 3050 上读取本地图像与预处理耗时；2D IoU ≥ 0.30 下匹配目标数 `num_gt_matched = 3,063`。）*
- **`Other` 类开放词汇边界**：`test` 集 50 m 内 `105` 个 `Other` GT 目标在冻结 `yolov8s-worldv2` 缓存中的召回为 **`0`**，客观印证了收紧为 *Semantic-Guided* 定位的合理性。

---

## 5. 根因审计、2D Oracle 天花板、转弯扫描与 PR 校准

### 5.1 统一口径 `W2 -> W3_k3` 单变量解混
- `W2 (k=1, prior_or_doppler)` == `W2_doppler (k=1, doppler_only)`：**`9.45 / 6.61 / 2.39`**，`Tangential MOE = 17.63°`。
- `W3_k3_prior (k=3, prior_or_doppler)` == `W3_k3 (k=3, doppler_only)`：**`11.56 / 7.80 / 3.17`**，`Tangential MOE = 36.27°`。
- `W2 -> W3_k3` 的增益 100% 来自短时因果累积（`k=1 -> k=3`）。

### 5.2 关键异常根因与全量转弯扫描
1. **`Tangential MOE` 悖论**：在占 ~97% 的 `map_fusion` 子集上，`Decoupled-Dims` 实际降低了误差（`22.02° -> 20.22°`）；均值反升仅因 9 个 `l_shape`/`prior_fallback` 样本发生 180° 翻转（已由 `vtrk_sign` 修复）。
2. **`Cyclist BEV@0.5 = 0.00`**：1,965 个 50 m GT 中仅 `556`（`28.3%`）匹配到任意 2D 框，且其中 `337`（`60.6%`）误分为 `Pedestrian`。
3. **`W0 Tangential MOE = 3.63°` 偏置**：`71.9%`（`174/242`）为静止目标，`95.04%` 满足 `|gt_yaw| < 10°`。
4. **33 条非测试序列转弯扫描（`max_iters=64`）**：全集仅 **2 条序列**含 `turn_res > 0.50` 的帧：`seq_24`（`52/140` 帧，`max=4.242`，位于 `train_cal`）与 `seq_17`（`22/143` 帧，`max=0.963`，可作为独立 `val_turn`）；其余 31 条 `train` 与全部 11 条 `test` 序列（`max=0.217`）均为 `0` 帧。

### 5.3 2D Oracle 天花板探针（`test` 2,040 帧）

| 配置 | Car BEV@0.5 | Car 3D@0.5 | Cyclist BEV@0.5 | mAP BEV-Off (50m) | mAP 3D-Off (50m) | Tangential MOE (°) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`2D-Oracle + W3`** | 25.91 | 3.83 | 4.14 | 14.80 | 5.14 | 18.86 |
| **`2D-Oracle + W4_plus`** | **25.99** | **4.27** | **4.18** | **15.25** | **5.60** | **7.90** |

*接入 Oracle 2D 框后，`W4_plus` 达到 **`Car BEV@0.5 = 25.99`**（超越已发表监督基线 PointPillars 参照刻度 `23.06`）且 **`Tangential MOE = 7.90°`**，证明当前主要瓶颈在于 2D 检测/追踪召回，而非 4D 雷达物理提升引擎。*

### 5.4 `train_cal` 伪标签置信度 PR 校准曲线（`W4_plus`）

| 得分阈值 | 保留框数 | Prec@0.25 (%) | Rec@0.25 (%) | Prec@0.50 (%) | Rec@0.50 (%) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.05` | 761 | 65.70 | 31.19 | 30.49 | 14.47 |
| `0.15` | 706 | 69.12 | 30.44 | 32.58 | 14.35 |
| **`0.25`（平衡点）** | **599** | **74.46** | **27.82** | **37.40** | **13.97** |
| `0.30` | 517 | 76.02 | 24.52 | 39.85 | 12.85 |
| `0.40` | 286 | 77.62 | 13.85 | 44.41 | 7.92 |

---

## 6. 同代码栈纯 4D 雷达 `PointPillars` 蒸馏阶梯对照（`test` 2,040 帧）

所有模型共享完全相同的纯 PyTorch `RadarPointPillars` 代码栈（`src/waitlift4d/student/pointpillars.py`，输入 5 通道 `[X, Y, Z, V_r_comp, Power]`，`epochs=40`、`batch_size=16`、`lr=1.5e-3`、`seed=42`，最佳权重仅在 `train` 内留出的 5 条 `val_sub` 序列上选取——**`test` 集零泄漏**）：

- **`train` 集 Qwen2.5-VL-7B 缓存**：RTX 3090 完成全部 `10,910 / 10,910` 个目标裁剪图推理（`56.5 min`、`3.22 obj/s`、峰值显存 `6.55 GiB`）。
- **伪标签导出**（33 条 `train` 序列：`28 train_sub`、`5 val_sub`）：`naive` `W1` 保留 `10,186 / 10,186` 框；`waitlift4d_filtered`（`W4_plus + Decoupled-Dims`、`comb_score >= 0.25`、`n_accum >= 2`）保留 `7,674 / 10,564` 框（`vlm_hits = 10,564 / 0 misses`）。

| 训练方案（测试期模态） | Car BEV@0.5 | Car 3D@0.5 | Truck BEV@0.5 | Cyclist BEV@0.5 *(0.25)* | Ped BEV@0.25 | mAP BEV@0.25 | mAP BEV-Off | mAP 3D-Off | 相对 Oracle 恢复率 (BEV / 3D) | 峰值显存 | 训练耗时 | 推理 FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Teacher Zero-Shot`**（`W4_plus + Decoupled-Dims`, 相机+雷达+VLM） | **16.90** | 1.53 | 5.90 | 0.00 *(—)* | **23.27** | 22.40 | **11.52** | **4.52** | 107.9% / 123.8% | — | — | CPU 38.0 |
| **`Naive Pseudo Student`**（`W1` 原始伪框, 纯 4D 雷达） | 8.21 | 0.59 | 0.18 | 0.57 *(5.11)* | 1.69 | 7.86 | 2.66 | 0.35 | 24.9% / 9.6% | 0.435 GiB | 673.9 s | **582.1** |
| **`WaitLift-4D Filtered Student`**（`W4_plus + Decoupled-Dims + Ignore Zone`, 纯 4D 雷达） | 2.85 | 0.00 | **0.55** | 0.36 *(5.27)* | **4.64** | 7.68 | 2.10 | **0.65** | 19.7% / **17.8%** | **0.433 GiB** | **652.6 s** | 563.9 |
| **`Same-Codebase Supervised Oracle`**（33 序列 3D 真值, 纯 4D 雷达） | 13.24 | **4.91** | **11.08** | **17.43** *(49.21)* | 0.97 | **23.39** | 10.68 | 3.65 | 100.0% / 100.0% | 0.439 GiB | 807.7 s | 580.1 |

### 实验分析与局限性
- **推理效率**：纯 4D 雷达 `PointPillars` 学生网络推理达 **`563.9–582.1 FPS`**（比纯 CPU 教师管线快约 `15×`，推理期零相机、零 VLM），训练峰值显存仅 `0.43–0.44 GiB`。*（计时口径注：`FPS` 仅含预体素化后的模型前向与热力图解码耗时，不含 `_radar_5ch` 自车估速与 CPU 体素化。）*
- **复现细节**：`_radar_5ch` 自车估速采用 `planar_2d=True, max_iters=64`，训练期对包含 `Cyclist` 或 `Pedestrian` 的帧施加 **`2×` 过采样**。
- **`WaitLift-4D Filtered Student` 相对 `Naive Pseudo` 的优势**：`Truck BEV@0.5` **`0.55` vs `0.18`（`3.06×`）**、`Pedestrian BEV@0.25` **`4.64` vs `1.69`（`2.75×`，达同栈 Oracle `0.97` 的 `4.78×`）**、`Cyclist BEV@0.25` **`5.27` vs `5.11`**，以及 **`mAP 3D-Off` `0.65` vs `0.35`（`1.86×`，恢复率 `17.8%` vs `9.6%`）**。两组学生网络均从教师 `0.00` 中恢复出非零 `Cyclist BEV@0.5`（`0.36–0.57`）。
- **`Car` 类别性能退化与过拟合分析**：`Naive Pseudo` 在 `Car BEV@0.5` 上更高（`8.21` vs `2.85`，达 Oracle `13.24` 的 `62.0%`），两组伪标签学生均在第 10 epoch 达到 `val_sub` 峰值后迅速过拟合（`loss -> 0.006–0.017`）。机理分析将 `Filtered Student` 在 `Car` 上的退化归因于三项因素：（1）`ignore_mask` 抑制了杂波困难负样本，且 `3×3` 正样本保护圈小于 `~4.35 m` 整车尺寸；（2）已归档 `s42` 评测仅做 `3×3` max-pool 而无 BEV NMS（`decode_predictions()` 支持 `nms_iou_thresh=0.3`）；（3）严格过滤丢弃了 `27.4%` 伪框（`7,674 / 10,564`）且无数据增强。后续可通过更密早停（`eval_every=2`）、温和阈值过滤及强数据增强加以改进。

---

## 7. 图表索引

- **图 1 — 稀疏目标与零点率救回（`k=1` vs. `k=3` vs. `k=5`）**：[`../assets/figures/fig1_sparsity_rescue.png`](../assets/figures/fig1_sparsity_rescue.png)
- **图 2 — 表面到中心偏置消融**：[`../assets/figures/fig2_surface_offset_ablation.png`](../assets/figures/fig2_surface_offset_ablation.png)
- **图 3 — 前视 RGB 3D 框投影与 BEV 速度提升定性结果**：[`../assets/figures/fig3_bev_and_projection.png`](../assets/figures/fig3_bev_and_projection.png)
- **图 4 — 2×2 配对 RGB + 局部 BEV 失效模式分析图库**：[`../assets/figures/fig4_failure_gallery.png`](../assets/figures/fig4_failure_gallery.png)
- **图 5 — 语义先验延迟与精度帕累托前沿**：[`../assets/figures/fig5_vlm_pareto.png`](../assets/figures/fig5_vlm_pareto.png)
