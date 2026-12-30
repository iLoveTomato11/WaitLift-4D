# WaitLift-4D

**短时因果轨迹稠密化与视角表面感知的语义引导 2D→3D 4D 成像雷达提升基线**

[English](README.md) | [中文](README_zh.md)

[![CI](https://github.com/iLoveTomato11/WaitLift-4D/actions/workflows/ci.yml/badge.svg)](https://github.com/iLoveTomato11/WaitLift-4D/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](#6-环境与安装)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Training-Free](https://img.shields.io/badge/Paradigm-Training--Free%20%7C%20Zero--3D--Label-009E73.svg)](#2-流程总览)
[![Pure CPU Engine](https://img.shields.io/badge/Radar%20Engine-Pure%20CPU%2026.3ms%2Fframe-E69F00.svg)](#3-核心亮点)
[![Dataset](https://img.shields.io/badge/Evaluated%20On-TJ4DRadSet%20(2%2C040%20test%20frames)-0072B2.svg)](#4-文档导航)

> **定位与边界说明**：`WaitLift-4D` 是一个面向标定单目相机 + 4D 成像雷达感知的**免训练、零 3D 标签、语义引导 2D→3D 提升与诊断基线**。它在不使用 LiDAR 监督、不重训 3D 网络、不使用非因果未来帧的前提下，隔离并缓解了将 LiDAR 中心式 2D→3D 提升迁移至稀疏 4D 车载雷达时面临的三大物理失效模式。  
> **已知范围边界**：主评测覆盖 4 个标准闭集类别（`Car`、`Truck`、`Cyclist`、`Pedestrian`）。综合最优的因子解耦先验（`Decoupled-Dims`）在尺寸回归稳定性上依赖闭集统计类别锚点；长尾 `Other` 类分析与跨数据集验证列入后续路线图。

---

## 1. 研究动机

将原本面向稠密 LiDAR 设计的单帧 2D→3D 提升管线直接迁移至 4D 车载成像雷达时，会因以下三个物理原因而严重失效：

- **极端稀疏与零点视锥**：在真实 `TJ4DRadSet` 上，单帧 `Pedestrian` 与 `Cyclist` 真值框平均仅包含 `4.32` 与 `4.98` 个雷达点（零点丢弃率分别高达 `43.02%` 与 `26.53%`），使单帧聚类与包围盒拟合极不可靠。
- **切向多普勒盲区**：瞬时雷达多普勒仅测量沿视线的径向速度分量，横穿目标的径向速度接近零，无法提供可靠运动方向并伴随 `180°` 朝向歧义。
- **前表面深度偏置**：毫米波雷达反射集中在最近被照亮的车身表面而非几何中心。固定半车长偏置可修正后视车辆，但在侧视目标上会产生严重径向过冲。

---

## 2. 流程总览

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

*WaitLift-4D 流程总览：同步单目相机与 4D 雷达输入经冻结 2D 轨迹与平面 2D RANSAC 自车速度补偿进入短时因果累积器（k = 3 至 5），随后执行极坐标各向异性 MAP 速度融合与轨迹符号消歧、因子解耦 VLM 先验、精确射线-OBB 表面到中心偏置（可选 Kish 收缩）、R40 BEV/3D 评测，并支持可选纯雷达 PointPillars 蒸馏部署。*

---

## 3. 核心亮点

在 **官方 `TJ4DRadSet` `test` 集全部 2,040 帧** 上评测（无外部自车位姿文件、测试集零校准泄漏）：

- **稀疏目标救回**：短时因果累积（`k=1` 至 `k=5`）将 `Pedestrian`/`Cyclist` 零点率从 `19.3%` 降至 `10.0%`（整体匹配目标子集；原始单帧 3D GT 零点率为 `43.02% / 26.53%`，见 §1），并将 `mAP BEV-Off (50m)` 从 `6.61` 提升至 `8.62`（`W3`）。
- **物理精炼配置（`W4_plus`）**：结合精确射线-OBB 交距、极坐标各向异性 MAP 融合、2D 平面 RANSAC 与轨迹符号消歧后，将 `W4` 从 `11.78 / 7.89 / 3.27` 推升至 **`16.86 / 10.21 / 3.50`**（`Car BEV@0.5 / mAP BEV-Off / mAP 3D-Off`），在 2D Oracle 框下达 **`25.99 / 15.25 / 5.60`**（`Tangential MOE = 7.90°`）。
- **因子解耦 VLM 先验**：将 `Qwen2.5-VL-7B-Instruct`（4-bit NF4）的连续尺寸回归与语义/朝向解耦后，消除了零样本尺度回归方差，在 `W4_plus + Decoupled-Dims` 上达到 **`16.90 / 11.52 / 4.52`**（`Tangential MOE = 20.40°`，全部 `3,632` 个追踪目标）。
- **轻量实时开销与纯雷达蒸馏闭环**：核心雷达提升引擎在纯 CPU 上耗时约 `26.3 ms/frame`（`~38.0 FPS`）。将 `W4_plus + Decoupled-Dims` 蒸馏至自包含纯 PyTorch 4D 雷达 `PointPillars` 学生网络后，推理期零相机、零 VLM 即可达 **`563.9–582.1 FPS`**（显存 `0.43 GiB`），在 `Truck BEV@0.5`（`3.06×`）、`Pedestrian BEV@0.25`（`2.75×`）与 `mAP 3D-Off`（`1.86×`）上显著领先 `Naive Pseudo`（`W1`），完整 `Car` 过拟合分析详见 `EXPERIMENT_RESULTS_zh.md`。

![TJ4DRadSet 表面到中心偏置消融实验](assets/figures/fig2_surface_offset_ablation.png)

*图 2：表面到中心偏置消融实验，对比无偏置（`W0`）、固定半车长偏置（`W1`）、视角感知偏置（`W2`、`W5`）以及射线-OBB 与各向异性 MAP 组合配置（`W4_plus`）。*

![前视 RGB 3D 框投影与 BEV 速度提升定性结果](assets/figures/fig3_bev_and_projection.png)

*图 3：`WaitLift-4D`（`W4_plus`）在 `TJ4DRadSet` 上的前视相机 3D 框投影与鸟瞰图（BEV）速度提升定性示例，雷达点按自车补偿绝对径向速度 `V_r,abs` 着色。*

![语义先验延迟与精度帕累托前沿](assets/figures/fig5_vlm_pareto.png)

*图 5：`TJ4DRadSet`（`W4_plus`）上语义先验的延迟-精度帕累托前沿，对比 `DeterministicFallback`、`CLIP ViT-B/32` 各配置与 `Qwen2.5-VL-7B-Instruct (Decoupled-Dims)`。*

---

## 4. 文档导航

所有文档均提供内容严格一致的**英文**与**中文**双语镜像：

- **方法与数学公式**：[`docs/TECHNICAL_SUMMARY.md`](docs/TECHNICAL_SUMMARY.md) | [`docs/TECHNICAL_SUMMARY_zh.md`](docs/TECHNICAL_SUMMARY_zh.md)
- **完整实验结果、诊断与归因分析**：[`docs/EXPERIMENT_RESULTS.md`](docs/EXPERIMENT_RESULTS.md) | [`docs/EXPERIMENT_RESULTS_zh.md`](docs/EXPERIMENT_RESULTS_zh.md)

---

## 5. 仓库结构

```text
├── .github/workflows/ci.yml       # 自动化 pytest CI 工作流
├── assets/figures/                # 论文与文档主图（fig1–fig5）
├── configs/
│   ├── dataset.yaml               # 数据集路径与序列级 train_cal / test 划分
│   ├── ablations.yaml             # 冻结的 W0–W5 & W4_plus 参数（仅在 train_cal 校准）
│   └── vlm.yaml                   # BaseVLMProvider 配置（默认：fallback）
├── docs/
│   ├── TECHNICAL_SUMMARY.md       # 英文数学建模与假设说明
│   ├── TECHNICAL_SUMMARY_zh.md    # 中文镜像
│   ├── EXPERIMENT_RESULTS.md      # 英文完整数据表、诊断与表注
│   └── EXPERIMENT_RESULTS_zh.md   # 中文镜像
├── src/waitlift4d/                # 核心可安装 Python 包（纯 NumPy/SciPy 提升引擎）
├── scripts/                       # EDA、缓存、校准、VLM 与诊断脚本
├── tests/                         # 自动化单元与集成测试套件（pytest）
├── CITATION.cff                   # 引用元数据
├── environment.yml                # Conda 环境说明
├── LICENSE                        # MIT 许可证
├── README.md                      # 英文首页
└── README_zh.md                   # 中文首页
```

---

## 6. 环境与安装

核心雷达提升、评测与缓存回放仅依赖纯 CPU 包（`numpy`、`scipy`、`pyyaml`、`pillow`、`matplotlib`、`pytest`）。旋转 IoU 采用纯 NumPy Sutherland-Hodgman 多边形裁剪实现，无需安装 `shapely` 或 `pydantic`。

```bash
# 方式 A：使用 Conda 创建环境
conda env create -f environment.yml
conda activate waitlift4d

# 方式 B：在现有 Python 3.11 环境中可编辑安装
python -m pip install -e ".[dev]"

# 运行完整单元与集成测试套件
python -m pytest -v
```

---

## 7. 快速复现命令

将 `$DATA_ROOT` 指向本地 `TJ4DRadSet` 目录（包含 `training/` 或 `image_2/`、`calib/`、`velodyne/`、`label_2/` 与 `radar_track_labels/`）。

```bash
# 0) 5 秒合成数据烟雾测试（无需下载数据集）
python -m waitlift4d.cli ablate --synthetic --modes W0,W1,W2,W3,W4,W4_plus,W5 --output-dir outputs/synthetic_demo

export DATA_ROOT="/path/to/TJ4DRadSet"
export PYTHONPATH="src"

# 1) 数据集完整性校验、ego_pose 探测与 k=1 vs k=5 稀疏度 EDA
python scripts/run_eda.py --dataset-root "$DATA_ROOT" --output-dir outputs/tj4d/eda

# 2) 离线 2D 检测缓存（yolov8s-worldv2 FP16 + 序列内 CPU IoUByteTracker）
python scripts/cache_yolo_world.py --dataset-root "$DATA_ROOT" --split train_cal --track --output outputs/tj4d/cache/detections_train_cal.json
python scripts/cache_yolo_world.py --dataset-root "$DATA_ROOT" --split test --track --output outputs/tj4d/cache/detections_test.json
# 可选（仅学生网络伪标签导出时需要 train 集缓存）：
python scripts/cache_yolo_world.py --dataset-root "$DATA_ROOT" --split train --track --output outputs/tj4d/cache/detections_train.json

# 3) 仅在 train_cal 上执行物理网格校准（锁定 configs/ablations.yaml）
python scripts/calibrate_on_train_cal.py --dataset-root "$DATA_ROOT" --det-cache outputs/tj4d/cache/detections_train_cal.json --ablations-config configs/ablations.yaml --output-dir outputs/tj4d/calibration

# 4) 官方 test 集全量 2,040 帧消融评测（纯 CPU）与 KITTI 格式导出
python -m waitlift4d.cli ablate --dataset-root "$DATA_ROOT" --split test --det-cache outputs/tj4d/cache/detections_test.json --ablations-config configs/ablations.yaml --modes W0,W1,W2,W3,W4,W4_plus,W5 --output-dir outputs/tj4d/ablations --export-kitti-mode W4_plus

# 5) 渲染主图（fig1-fig4）
python -m waitlift4d.cli viz --dataset-root "$DATA_ROOT" --split test --det-cache outputs/tj4d/cache/detections_test.json --ablations-config configs/ablations.yaml --output-dir outputs/tj4d/figures

# 6) 可选：因子解耦 VLM 消融与纯雷达 PointPillars 蒸馏
python scripts/eval_vlm_ablation.py --dataset-root "$DATA_ROOT" --det-cache outputs/tj4d/cache/detections_test.json --vlm-cache outputs/tj4d/vlm_full_test/vlm_cache_qwen25vl_7b_4bit.json --manifest outputs/tj4d/vlm_full_test/subset_manifest.json
# 说明：不传 --vlm-cache 时自动使用 DeterministicFallbackProvider 导出伪标签
python scripts/export_pseudolabels.py --dataset-root "$DATA_ROOT" --det-cache outputs/tj4d/cache/detections_train.json --vlm-cache outputs/tj4d/vlm_full_train/vlm_cache_qwen25vl_7b_4bit.json --output-json outputs/tj4d/student/pseudo_labels_train.json
python scripts/train_student_pointpillars.py --dataset-root "$DATA_ROOT" --regime waitlift4d_filtered --pseudo-json outputs/tj4d/student/pseudo_labels_train.json --output-dir outputs/tj4d/student/run_filtered
```

> **无 GPU 复现 `Table 2`**：冻结的 `4.66 MB` `Qwen2.5-VL-7B-Instruct`（4-bit NF4）推理缓存（`vlm_cache_qwen25vl_7b_4bit.json`）及测试目标清单（`subset_manifest.json`）已随 [`v1.0.0` GitHub Release](https://github.com/iLoveTomato11/WaitLift-4D/releases/tag/v1.0.0) 一并发布，读者可直接在纯 CPU 上复现全部因子解耦消融，无需重跑云端 GPU 推理。

---

## 8. 更多图表

- **图 1 — 稀疏目标与零点率救回（`k=1` vs. `k=3` vs. `k=5`）**：[`assets/figures/fig1_sparsity_rescue.png`](assets/figures/fig1_sparsity_rescue.png)
- **图 4 — 2×2 配对 RGB + 局部 BEV 失效模式分析图库**：[`assets/figures/fig4_failure_gallery.png`](assets/figures/fig4_failure_gallery.png)

---

## 9. 参考文献

### 核心数据集与基准
- Zheng, L., Ma, Z., Zhu, X., Tan, B., Li, S., Long, K., Sun, W., Chen, S., Zhang, L., Wan, M., Huang, L., & Bai, J. (2022). *TJ4DRadSet: A 4D Radar Dataset for Autonomous Driving*. IEEE ITSC 2022. ([arXiv:2204.13483](https://arxiv.org/abs/2204.13483))
- Palffy, A., Pool, E., Baratam, S., Kooij, J. F. P., & Gavrila, D. M. (2022). *Multi-Class Road User Detection with 3+1D Radar in the View-of-Delft Dataset*. IEEE RA-L 2022.
- Paek, D.-H., Kong, S.-H., & Wijaya, K. T. (2022). *K-Radar: 4D Radar Object Detection for Autonomous Driving in Various Weather Conditions*. NeurIPS 2022.

### 雷达自车估速与 4D 雷达 3D 感知
- Kellner, D., Barjenbruch, M., Klappstein, J., Dickmann, J., & Dietmayer, K. (2013). *Instantaneous Ego-Motion Estimation Using Doppler Radar*. IEEE ITSC 2013.
- Liu, J., Zhao, Q., Xiong, W., Huang, T., Han, Q.-L., & Zhu, B. (2023). *SMURF: Spatial Multi-Representation Fusion for 3D Object Detection with 4D Imaging Radar*. IEEE T-IV 2023.
- Xiong, W., Liu, J., Huang, T., Han, Q.-L., Xia, Y., & Zhu, B. (2023). *LXL: LiDAR Excluded Lean 3D Object Detection with 4D Imaging Radar and Camera Fusion*. IEEE T-IV 2023.
- Xia, Z., Tang, Y., Wang, Y., Wang, Z., & Qin, W. (2026). *R4Det: 4D Radar-Camera Fusion for High-Performance 3D Object Detection*. CVPR 2026. ([arXiv:2603.11566](https://arxiv.org/abs/2603.11566))
- Peng, X., et al. (2025). *MoRAL: Motion-aware Multi-Frame 4D Radar and LiDAR Fusion for Robust 3D Object Detection*. ([arXiv:2505.09422](https://arxiv.org/abs/2505.09422))
- Han, J., et al. (2026). *Radar4D-VLM: Proposal-Grounded Temporal 4D Radar Reasoning Across Frozen Language Models*. ([arXiv:2608.04130](https://arxiv.org/abs/2608.04130)) *（注：该工作为纯雷达时序推理，不同于本项目的相机 + 4D 雷达 2D→3D 提升定位。）*

### 标签高效 / 开放词汇 3D 检测与基础模型
- You, Y., Diaz-Ruiz, C. A., Wang, Y., Chao, W.-L., Hariharan, B., Campbell, M., & Weinberger, K. Q. (2022). *Unleashing the Power of Repeated Traversals for Unsupervised 3D Object Detection (MODEST)*. CVPR 2022.
- Zhang, L., Yang, A. J., Xiong, Y., Casas, S., Yang, B., Ren, M., & Urtasun, R. (2023). *Towards Unsupervised Object Detection from LiDAR Point Clouds (OYSTER)*. CVPR 2023.
- Lu, Y., Xu, C., Wei, X., Xie, X., Tomizuka, M., Keutzer, K., & Zhang, S. (2023). *Open-Vocabulary Point-Cloud Object Detection without 3D Annotation (OV-3DET)*. CVPR 2023.
- Cao, Y., Zeng, Y., Xu, H., & Xu, D. (2023). *CoDA: Collaborative Novel Box Discovery and Cross-Modal Alignment for Open-Vocabulary 3D Object Detection*. NeurIPS 2023.
- Zhang, H., et al. (2024). *OpenSight: A Simple Open-Vocabulary Framework for LiDAR-Based Object Detection*. ECCV 2024.
- Goel, A., & Khurana, M. (2025). *Just Add Geometry: Gradient-Free Open-Vocabulary 3D Detection Without Human-in-the-Loop*. ([arXiv:2507.13363](https://arxiv.org/abs/2507.13363))
- Cheng, T., Song, L., Ge, Y., Liu, W., Wang, X., & Shan, Y. (2024). *YOLO-World: Real-Time Open-Vocabulary Object Detection*. CVPR 2024.
- Bai, S., et al. (2025). *Qwen2.5-VL Technical Report*. arXiv 2025.

---

## 10. 引用方式

详见 [`CITATION.cff`](CITATION.cff)，或使用以下 BibTeX：

```bibtex
@software{waitlift4d2026,
  title   = {WaitLift-4D: Short-Horizon Causal Tracklet Densification and Surface-Aware Semantic-Guided 2D-to-3D 4D Imaging Radar Lifting},
  author  = {Yang, Yuheng},
  year    = {2026},
  license = {MIT}
}
```
