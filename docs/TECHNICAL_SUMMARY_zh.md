# WaitLift-4D：技术摘要

[English](TECHNICAL_SUMMARY.md) | [中文](TECHNICAL_SUMMARY_zh.md)

**短时因果轨迹稠密化与视角表面感知的语义引导 2D→3D 4D 成像雷达提升架构**  
*免训练、零 3D 标签的相机 + 4D 成像雷达提升框架*

---

## 1. 问题定义与物理瓶颈

面向稠密 LiDAR 设计的 2D→3D 提升管线在直接迁移至车载 4D 成像雷达时会严重退化，根源在于三个相互耦合的物理瓶颈：

- **极端稀疏与零点视锥**：在 `TJ4DRadSet` 上，单帧 `Pedestrian` 与 `Cyclist` 真值框平均仅含 `4.32` 与 `4.98` 个雷达点（零点丢弃率分别为 `43.02%` 与 `26.53%`），单帧聚类与框拟合极不可靠。
- **切向多普勒盲区**：雷达多普勒仅测量沿视线方向的径向速度投影。横穿目标满足 $V_r \approx 0$，缺乏可靠运动方向并引入 $\pm\pi$ 航向歧义。
- **视角相关的前表面深度偏置**：毫米波反射集中在最近被照亮的保险杠或侧板而非目标几何中心。固定 $l/2$ 偏置可对齐后视车辆，但会在侧视车辆上沿径向产生严重过冲。

`WaitLift-4D` 不依赖单帧提升，也不付出离线全局优化的训练与非因果未来帧代价，而是探究在无外部自车位姿的 4D 车载雷达上，严格因果短时窗口（$k = 3\text{–}5$ 帧，200–400 ms）结合雷达反射几何与可插拔因子解耦 VLM 先验能够在零 3D 监督下恢复什么能力。

---

## 2. 物理优先数学建模

### 2.1 RANSAC 自车速度补偿与因果点云累积

由于公开 `TJ4DRadSet` 子包内不含外部 `SE(3)` 自车位姿文件（`has_ego_pose = false`），系统基于静止背景点在 $V_r \approx -\mathbf{v}_{\text{ego}}\cdot\hat{\mathbf{r}}$ 假设下通过 **3D 纯平移 RANSAC** 逐帧估计自车速度（当垂直射线张角过窄时通过秩检验自动回退至 `vz = 0` 平面解，以缓解 $v_z$ 欠定风险），并计算绝对径向速度：

$$\tilde{V}_{r,i} = V_{r,i} + \hat{\mathbf{v}}_{\text{ego}}^{(t)} \cdot \hat{\mathbf{r}}_i$$

沿每条 2D `IoUByteTracker` 轨迹的历史视锥点从帧 $\tau \in [t-k+1, t]$ 变换至当前帧 $t$（有外部位姿时用精确相对刚体变换，无位姿时积分平移自车速度）：

$$\mathbf{p}_{\tau \to t} = \mathbf{R}_{t}^{-1}\mathbf{R}_{\tau}\mathbf{p}_{\tau} + \mathbf{t}_{\tau \to t} \quad\text{(有 }SE(3)\text{ 位姿)}, \qquad \mathbf{p}_{\tau \to t} = \mathbf{p}_{\tau} - \sum_{s=\tau}^{t-1}\hat{\mathbf{v}}_{\text{ego}}^{(s)}\Delta t_s \quad\text{(无外部位姿)}$$

当转弯残差超过校准阈值（`turn_residual_threshold = 0.50`）时，有效窗口自适应收缩至 $k_{\text{eff}} \le 3$ 以限制旋转拖影。每个累积点赋予指数时间-信噪比权重：

$$w_i = \exp(-\lambda_t |\Delta\tau|) \cdot \sigma\!\left(\frac{P_i - \mu_P}{\sigma_P}\right)$$

为防止 2D 追踪器 ID-Switch 污染，累积点经径向速度一致性门控过滤：

$$|\tilde{V}_{r,i} - \operatorname{median}(\tilde{V}_r)| \le 2.5\,\text{m/s}$$

### 2.2 闭式 MAP 正交速度与航向融合

基于因果窗口内经自车补偿的逐帧点簇 XY 质心 $\{\mathbf{c}_\tau\}$，通过加权最小二乘计算轨迹速度：

$$\mathbf{v}_{\text{trk}} = \frac{\sum_{\tau} w_\tau (\mathbf{c}_\tau - \bar{\mathbf{c}})(t_\tau - \bar{t})}{\sum_{\tau} w_\tau (t_\tau - \bar{t})^2}$$

全向轨迹位移速度 $\mathbf{v}_{\text{trk}}$ 与聚类中位多普勒 $\tilde{V}_{r,m}$ 具有精确的闭式最大后验（MAP）正交更新：

$$\hat{\mathbf{v}}_m = \mathbf{v}_{\text{trk}} + \frac{\sigma_{\text{trk}}^2}{\sigma_{\text{trk}}^2 + \sigma_D^2}\left(\tilde{V}_{r,m} - \mathbf{v}_{\text{trk}}\cdot\hat{\mathbf{r}}_m\right)\hat{\mathbf{r}}_m$$

目标航向在三种模式间确定性切换：
- **`map_fusion`**：当 $\|\hat{\mathbf{v}}_m\|_2 > 0.8\,\text{m/s}$ 时采用 $\operatorname{atan2}(\hat{v}_{m,y}, \hat{v}_{m,x})$。
- **`l_shape`**：当 $n_{\text{accum}} \ge 20$ 时采用累积点簇的 PCA 主轴。
- **`prior_fallback`**：其余情况回退至视觉 `facing_hint` / 先验朝向。

### 2.3 视角感知表面到中心偏置、鲁棒 `Z` 与 Kish-$n_{\text{eff}}$ 收缩

给定加权 25% 分位前表面点 $\mathbf{p}_{\text{front}}$ 与相对视角 $\psi = \hat{\theta}_m - \phi_r$，几何中心偏置在 $l_m/2$（后/前视）与 $w_m/2$（侧视）间平滑插值：

$$d_{\text{off}}(\psi; l_m, w_m) = \frac{1}{2}\!\left(l_m|\cos\psi| + w_m|\sin\psi|\right)\gamma_{\text{surf}}$$

垂直中心 $z_c$ 由 `estimate_robust_z_center`（`src/waitlift4d/lifting/surface_offset.py`）估计：默认采用雷达点高程的加权中位数 $z_{\text{med}}$ 以抑制地面/高空多径；当 $n \ge 4$ 且截尾高程跨度 $z_{q90} - z_{q10}$ 落在 $[0.35 h_m, 1.35 h_m]$ 内时，与截尾中点平滑融合：

$$z_c = 0.6\,z_{\text{med}} + 0.4\,\frac{z_{q10} + z_{q90}}{2}$$

观测点簇尺寸 $\mathbf{s}_{\text{obs}}$ 借助 Kish 有效样本量 $n_{\text{eff}}$ 向统计类别锚点 $\bar{\mathbf{s}}_c$ 收缩：

$$n_{\text{eff}} = \frac{\left(\sum_i w_i\right)^2}{\sum_i w_i^2}$$

$$\alpha_m = \frac{n_{\text{eff}}}{n_{\text{eff}} + n_0}$$

$$\hat{\mathbf{s}}_m = (1-\alpha_m)\bar{\mathbf{s}}_c + \alpha_m\operatorname{clip}(\mathbf{s}_{\text{obs}},\,0.7\bar{\mathbf{s}}_c,\,1.35\bar{\mathbf{s}}_c)$$

固定高度诊断变体（`kish_shrinkage_lw` / `W5_fixed_h`）仅对 $(l_m, w_m)$ 执行收缩并锁定高度 $\hat{h}_m = \bar{h}_c$，用于隔离垂直俯仰角噪声对严格 3D IoU 的敏感性。

---

## 3. 完整超参数披露（`configs/ablations.yaml`）

| 参数 | 锁定取值 | 作用 | 来源 |
| :--- | :---: | :--- | :--- |
| `fps` | `10.0` | 标称传感器帧率（Hz） | 数据集规格 |
| `window_k` / `adaptive_turn_k` | `5` / `3` | 因果累积窗口与转弯收缩窗口 | 固定设计 |
| `turn_residual_threshold` | `0.50` | RANSAC 转弯残差阈值 | `train_cal` 校准 |
| `ransac_inlier_threshold` | `0.50` | 静止点多普勒内点阈值（m/s） | 固定设计 |
| `ego_min_inlier_ratio` | `0.25` | 平面 RANSAC 最小静态内点比例回退阈值 | 固定设计 |
| `vel_consistency_gate_mps` | `2.5` | 反 ID-Switch 径向速度门控（m/s） | 固定设计 |
| `spatial_gate_m` | `3.5` | 空间累积门控（m） | 固定设计 |
| `lambda_t` | `1.5` | 指数时间衰减系数 | 固定设计 |
| `mu_p` / `sigma_p` | `15.0` / `5.0` | 雷达信噪比 Sigmoid 中心 / 尺度 | 固定设计 |
| `sigma_trk` / `sigma_d` | `1.2`* / `0.25` | 轨迹速度与多普勒不确定度（m/s） | 固定设计 |
| `anisotropic_tang_shrink` | `0.02` | 远距切向收缩系数（$c_t$） | 固定设计 |
| `v_min_heading_mps` | `0.8` | 启用 `map_fusion` 的最低速度（m/s） | 固定设计 |
| `l_shape_min_pts` | `20` | 启用 PCA `l_shape` 航向的最低点数 | 固定设计 |
| `front_quantile` | `0.25` | 前表面加权距离分位 | 固定设计 |
| `gamma_surf` | `0.85` | 表面到中心偏置校准系数 | `train_cal` 校准 |
| `n0_shrink` | `25.0` | Kish-$n_{\text{eff}}$ 收缩半权重常数 | `train_cal` 校准 |
| `shrinkage_voxel_size_m` | `0.4` | `decorr_kish_lw` 空间体素尺寸（m） | 固定设计 |
| `shrink_clip_min` / `max` | `0.70` / `1.35` | 观测尺寸相对裁剪上下界 | 固定设计 |

*\*标量 `sigma_trk = 1.2` 仅用于 `W4`/`W5`；`W4_plus` 采用极坐标各向异性参数 `(0.8, 0.4, 0.05)`。*

---

## 4. 因子解耦 VLM 先验集成（`DecoupledVLMProvider`）

`WaitLift-4D` 提供可插拔的 `BaseVLMProvider` 接口（`DeterministicFallbackProvider`、OpenAI 兼容 API、Gemini 与本地 4-bit 视觉语言模型）。直接端到端替换 `Qwen2.5-VL-7B-Instruct`（4-bit NF4）虽显著提升分类与视觉朝向准确率（修正大量 `Pedestrian -> Cyclist` 混淆），但未校准的零样本连续尺寸回归在所有类别上引入了显著更大的方差，从而拉低 3D/BEV AP。

`DecoupledVLMProvider`（`src/waitlift4d/vlm/base.py`）在免微调前提下将 VLM 输出解耦为四种独立可选模式：

- **`Full`**：类别、视觉 `facing_hint` 与连续 3D 尺寸全部采用 VLM 输出。
- **`Decoupled-Dims`**：保留 VLM 语义类别纠偏与视觉 `facing_hint`，仅将 3D 尺寸回落至对应类别的统计锚点。
- **`Decoupled-Facing`**：保持基准类别与统计锚点尺寸，仅替换使用 VLM 的 `facing_hint`，单独隔离视觉朝向贡献。
- **`Decoupled-Class`**：保留 VLM 语义类别纠偏（并采用该类别对应的统计锚点尺寸）与基准 `facing_hint`，单独隔离语义纠偏贡献。

---

## 5. 几何与速度融合精炼（`W4_plus`）

五项单变量物理精炼已完整集成至核心提升引擎（可通过 `--modes W4_plus` 及配置开关直接调用）：

1. **带动态场景回退的 2D 平面 RANSAC（`planar_2d_ransac`）**：求解地面平面自车速度约束（$v_z = 0$），并配备显式最小静态内点比例保护（`ego_min_inlier_ratio = 0.25`），在动态前景杂波占优时安全回退。
2. **精确射线-OBB 交距（`ray_obb`）**：将矩形投影半宽升级为精确射线-定向包围盒交距：
   $$d_{\text{ray}}(\psi) = \min\!\left(\frac{l_m/2}{|\cos\psi|},\; \frac{w_m/2}{|\sin\psi|}\right)$$
   使 `W4` 的 `Car BEV@0.5` 从 `11.78` 跃升至 `16.82`（`+5.04`）。
3. **极坐标各向异性 MAP 速度融合（`anisotropic_map`）**：将标量 $\sigma_{\text{trk}}^2$ 替换为极坐标不确定度（$\sigma_{\text{trk},r} = 0.8\,\text{m/s}$，$\sigma_{\text{trk},t}(r) = 0.4 + 0.05 r\,\text{m/s}$），并对远距切向分量施加温和正则收缩：
   $$\text{tang\_shrink} = \operatorname{clip}\!\left(\frac{1}{1 + c_t\,\sigma_{\text{trk},t}^2},\; 0.5,\; 1.0\right), \quad c_t = 0.02$$
   已暴露为 `anisotropic_tang_shrink` 配置项。
4. **轨迹位移符号消歧（`vtrk_sign`）**：将 `l_shape` 与 `prior_fallback` 无向主轴与因果轨迹位移向量 $\mathbf{v}_{\text{trk}}$ 对齐符号（$\mathbf{u}\cdot\mathbf{v}_{\text{trk}} \ge 0$），在 AP 零损失下将 `Tangential MOE` 降低 `2.7°–3.2°`。
5. **空间体素去相关 Kish $n_{\text{eff}}$（`decorr_kish_lw`）**：在计算 Kish 有效样本量前对 `shrinkage_voxel_size_m = 0.4 m` 的 3D 体素内镜面重复点聚合去相关，将 `W5_fixed_h` 的 `Car BEV@0.5` 从 `11.71` 提升至 `13.70`（`+1.99`）。

---

## 6. 纯 4D 雷达 `RadarPointPillars` 蒸馏

为验证零相机、零 VLM 部署能力，`src/waitlift4d/student/pointpillars.py` 实现了自包含纯 PyTorch `RadarPointPillars` 检测器，输入为 5 通道雷达点特征 `[X, Y, Z, V_r_comp, Power]`：
- **Ignore-Zone 软焦距损失**：在伪标签训练期，对位于正样本框之外的稠密未标注雷达簇（点数达到 `ignore_points_thresh`）屏蔽困难负样本惩罚。
- **BEV 解码与 NMS**：`decode_predictions()` 先执行 `3×3` 热力图峰值提取，再支持按类别贪心 BEV NMS（`nms_iou_thresh = 0.3`）以抑制长车多峰重复框。
- **零泄漏选模**：所有权重均仅在 `train` 集留出的 5 条 `val_sub` 序列上筛选，全程不接触 `test`。

---

## 7. 保留假设与后续规划（`v1.1`）

1. **偏航角速度与杆臂效应补偿**：在急转弯序列（`seq_17`、`seq_24`）上显式求解 $\omega_z$ 与 $\boldsymbol{\omega}\times\mathbf{p}$ 留待 `v1.1`。
2. **时间帧衰减去相关**：当前 `decorr_kish_lw` 仅完成空间体素去相关；跨帧时序自相关衰减留作 `v1.1`。
3. **闭集锚点边界与开放词汇 `Other` 召回**：需替换冻结的 `yolov8s-worldv2` 2D 检测器以释放 `Cyclist` 与长尾 `Other` 类召回上限。
4. **跨数据集泛化**：`View-of-Delft`（3+1D 雷达）与 `K-Radar` 验证计划纳入 `v1.1`。

完整定量结果（`Table 1`、扩展 `Table 2`、`W4_plus` 物理精炼、`CLIP` 对照及纯雷达蒸馏），请查阅 [**`EXPERIMENT_RESULTS_zh.md`**](./EXPERIMENT_RESULTS_zh.md)。
