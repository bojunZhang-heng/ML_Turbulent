# DrivAerNet++ 大规模多模态汽车数据集指南

本文档依据论文 **DrivAerNet++: A Large-Scale Multimodal Car Dataset with Computational Fluid Dynamics Simulations and Deep Learning Benchmarks**（Elrefaie et al., NeurIPS 2024 Datasets and Benchmarks Track）整理，重点说明 DrivAerNet++ 相对 DrivAerNet 的扩展、车型和部件配置、CFD 设置、多模态数据、实验验证及机器学习基准。

> 说明：标注为“论文事实”的内容来自论文正文及附录；“本项目使用建议”结合本仓库的预处理与训练流程给出，不属于论文原始实验设置。本文档可作为毕业论文写作底稿，但正式引用时仍应引用原论文。

## 1. 一页速览

| 项目 | DrivAerNet++ |
|---|---|
| 数据集规模 | 总计 8,000 个汽车设计和全域 CFD 案例 |
| 与 DrivAerNet 的关系 | 在原始 4,000 个案例基础上新增约 4,000 个多构型案例 |
| 车身类别 | Estateback、Fastback、Notchback |
| 底盘 | detailed 与 smooth，分别覆盖传统 ICE 和 EV 风格 |
| 车轮 | open detailed、open smooth、closed smooth |
| 后视镜 | with mirrors |
| 统一参数模型 | 26 个参数；原始 DrivAerNet Fastback 模型有 50 个参数 |
| 参数采样 | Optimal Latin Hypercube + ESE |
| CFD 软件 | OpenFOAM v11 |
| 仿真类型 | 三维、稳态、不可压缩 RANS |
| 求解器/模型 | `simpleFoam`，SIMPLE，SST `k-omega` |
| 网格规模 | 对称半域约 1,200 万 cells，等效全域约 2,400 万 cells |
| 表面分辨率 | 约 50 万至 75 万 cells/faces，全集约覆盖 35 万至 75 万范围 |
| 来流速度 | 30 m/s（108 km/h） |
| Reynolds 数 | `8.366e6` 至 `10.06e6` |
| 总计算成本 | 约 `3e6` CPU-hours |
| 数据规模 | 超过 39 TB、约 834,332 个文件 |
| 组件标注 | 29 个汽车部件标签 |
| 点云分辨率 | 5k、10k、100k、250k、500k |
| 官方 ML 划分 | 5,600 train / 1,200 validation / 1,200 test |
| 许可协议 | CC BY-NC 4.0 |

## 2. 数据集的研究定位

DrivAerNet++ 旨在构建面向汽车空气动力学、工程设计与三维深度学习的大规模多模态基准。其关键扩展不是单纯增加案例数量，而是同时提高：

- **几何多样性**：由单一 Fastback 参数域扩展到三种主流车尾类型；
- **配置多样性**：覆盖 smooth/detailed underbody 及多种车轮；
- **空间分辨率**：由原 DrivAerNet 的 8M-16M 提高到等效全域 24M cells；
- **数据模态**：同时提供参数表、网格、点云、CFD、性能系数和部件标注；
- **机器学习任务**：支持阻力回归、表面场预测、分类、分割、生成式设计和自动网格处理。

论文把 SST `k-omega` 稳态 RANS 定位为数据规模与单案例保真度之间的折中。hybrid RANS-LES 可提供更细致的湍流描述，但约 `O(100M)` 单元的成本不利于生成数千案例。DrivAerNet++ 主要服务概念设计和初始设计阶段，并建议未来采用多保真学习，以高保真瞬态数据进行微调。

## 3. 与 DrivAerNet 的继承关系

DrivAerNet++ 的 8,000 个案例包括 DrivAerNet 原有的 4,000 个 Fastback 设计，以及新增的约 4,000 个多车型、多底盘和多车轮配置。因此：

- 不能把 DrivAerNet 与 DrivAerNet++ 简单相加并声称有 12,000 个独立案例；
- 原 DrivAerNet 的 Fastback 采用 50 参数模型；
- DrivAerNet++ 为跨类别参数回归统一选择 26 个参数；
- 两部分的几何配置和 CFD 网格保真度并非完全相同；
- 做严格的联合训练或跨域测试时，应保留数据来源和配置标签。

## 4. 车型、底盘和车轮配置

### 4.1 三类车身

| 前缀 | 车型 | 主要流动特征 |
|---|---|---|
| `E` | Estateback | 长车顶和较直立尾部，基底压力与大尺度尾迹突出 |
| `F` | Fastback | 车顶向尾部连续倾斜，后窗附着/分离行为敏感 |
| `N` | Notchback | 后窗与行李厢形成阶梯，C 柱涡和尾部相互作用复杂 |

### 4.2 目录/配置命名

论文 Figure 8 对配置缩写的解释为：

- 第一部分：`F`、`E`、`N` 表示车身类型；
- 第二部分：`S` 表示 smooth underbody，`D` 表示 detailed underbody；
- 第三部分：`WWC` 表示 closed wheels，`WWS` 表示 open smooth wheels，`WW` 表示 open detailed wheels；
- 第四部分：`WM` 表示 with mirrors。

本项目常见目录包括：

```text
E_S_WWC_WM
E_S_WW_WM
F_S_WWC_WM
F_S_WWS_WM
N_S_WWC_WM
N_S_WWS_WM
N_S_WW_WM
F_D_WW_WM
```

实际发布版本中的配置数量可能不均衡。进行随机划分时必须检查每种配置在训练、验证和测试集中的数量。

## 5. 26 个统一设计参数

论文 Table 5 将参数分为连续边界参数、步进参数和离散配置参数：

| # | 参数 | 最小值 | 最大值 | 类型/单位 |
|---:|---|---:|---:|---|
| 1 | Car Width | -60 | 150 | mm |
| 2 | Car Length | -60 | 130 | mm |
| 3 | Car Roof Height | -60 | 90 | mm |
| 4 | Car Green House Angle | -200 | 150 | degree，论文表中原始量纲 |
| 5 | Diffusor Angle | -8 | 15 | degree |
| 6 | Ramp Angle | -8 | 15 | degree |
| 7 | Trunklid Angle | -8 | 20 | degree |
| 8 | Side Mirrors Rotation | -20 | 20 | degree |
| 9 | Side Mirrors Translate X | -10 | 20 | mm |
| 10 | Side Mirrors Translate Z | -5 | 10 | mm |
| 11 | Rear Window Inclination | -1.8 | 2.5 | degree |
| 12 | Rear Window Length | -95 | 150 | mm |
| 13 | Windscreen Inclination | -1.8 | 2.5 | degree |
| 14 | Windscreen Length | -50 | 50 | mm |
| 15 | A/B/C Pillar Thickness | -15 | 5 | %, step 0.1 |
| 16 | Fenders Arch Offset | -25 | 55 | mm |
| 17 | Door Handles Thickness | -20 | 30 | mm |
| 18 | Door Handles X Position | -50 | 50 | mm |
| 19 | Door Handles Z Position | -30 | 30 | mm |
| 20 | Trunklid Curvature | -0.4 | 0.8 | %, step 0.1 |
| 21 | Trunklid Length | -40 | 40 | mm |
| 22 | Front Bumper Curvature | -0.4 | 1 | % |
| 23 | Front Bumper Length | -25 | 60 | mm |
| 24 | Underbody | 0 | 1 | binary |
| 25 | Car Rear | 0 | 2 | Fastback/Estateback/Notchback |
| 26 | Wheels | 0 | 2 | open detailed/open smooth/closed smooth |

表中部分角度和百分比参数采用 ANSA morphing 的内部参数定义。二次使用时应以官方参数文件为准，不要仅依据显示名称推断为绝对实车几何量。

## 6. 网格生成

### 6.1 自动网格流程

- 使用 `snappyHexMesh`；
- 网格主要由 hexahedra 构成，同时包含 prisms、tetrahedral wedges、tetrahedra 和 polyhedra；
- 根据车身类别、尺寸和尾部形状动态调整 refinement boxes；
- 车身、车轮和地面附近添加 5 层 prism layers；
- 尾迹区域使用额外加密；
- 使用 `checkMesh` 检查体积、开度、非正交性、skewness、aspect ratio 等质量指标。

论文正文通常称每个全域网格约 24M cells，汽车表面约 500k-750k cells；数据统计图显示实际表面规模约覆盖 350k-750k。论文利用汽车和计算域的对称性只计算半域约 12M cells，从而在近似计算时间下获得等效全域 24M 的分辨率。

### 6.2 网格敏感性

Fastback 网格敏感性结果为：

| 网格 | 单元数 | 相对计算时间 | 相对参考 CFD 的 `C_D` 误差 |
|---|---:|---:|---:|
| Coarse | 6M | 1.00 | 8.21% |
| Medium | 12M | 1.25 | 6.55% |
| Fine | 24M | 1.88 | 2.17% |

这张表说明提高分辨率可改善阻力预测，但显著增加计算成本。它是基准 Fastback 的敏感性分析，不代表所有 8,000 个案例均具有独立网格收敛曲线。

## 7. CFD 方法与数值设置

### 7.1 流动条件

| 物理量 | 数值 |
|---|---:|
| 空气密度 | `1.184 kg/m^3` |
| 运动黏度 | `1.56e-5 m^2/s` |
| 环境条件 | 海平面、298.15 K |
| 入口速度 | 30 m/s |
| Reynolds 数 | `8.366e6` 至 `10.06e6` |
| 车型长度范围 | 约 4.344 m 至 5.210 m |

### 7.2 求解器与离散

- OpenFOAM v11；
- 稳态、不可压缩 RANS；
- SST `k-omega`；
- 使用 `potentialFoam` 初始化；
- 使用 `simpleFoam`/OpenFOAM v11 对应的 `incompressibleFluid` 模块求解；
- `nutUSpaldingWallFunction` 处理近壁黏性；
- 速度对流项采用 bounded Gauss linearUpwindV；
- 梯度采用 Gauss linear 与 multidimensional limiter；
- 每个案例运行 7,000 iterations；
- 气动力对最后 1,000 iterations 求均值，并提供标准差；
- 所有主要物理量 RMS residual 低于 `1e-5` 作为收敛检查之一。

### 7.3 线性求解容差

论文附录给出的绝对容差为：压力 `1e-6`，速度、`k` 和 `omega` 为 `1e-8`，potential solver 为 `1e-7`；相对容差分别约为 `1e-2`、`1e-3` 和 `1e-2`。

### 7.4 边界条件

- uniform velocity inlet；
- pressure outlet，速度采用 `inletOutlet` 处理回流；
- 车身 no-slip；
- 车轮 `rotatingWallVelocity`；
- lateral/top boundaries 为 slip/freestream；
- 使用 symmetry plane，只计算汽车半域；
- 根据 wheelbase 检查车轮对齐，并计算每个几何的投影迎风面积。

## 8. CFD 验证

### 8.1 基准构型阻力

论文使用 TUM 风洞和参考 CFD 对四类基准配置进行验证：

| 配置 | 实验 `C_D` | TUM 参考 CFD | DrivAerNet++ | 相对实验差异 | 相对参考 CFD 差异 |
|---|---:|---:|---:|---:|---:|
| Fastback smooth | 0.243 | 0.241 | 0.236 | 2.88% | 2.07% |
| Fastback detailed | 0.275 | 0.278 | 0.269 | 2.18% | 3.24% |
| Notchback | 0.246 | n/a | 0.234 | 4.88% | n/a |
| Estateback | 0.292 | n/a | 0.280 | 4.11% | n/a |

论文强调预测趋势和配置间差值同样重要。例如：

| 配置差 | 实验 `Delta C_D` | TUM 参考 CFD | DrivAerNet++ |
|---|---:|---:|---:|
| FD - FS | 0.032 | 0.037 | 0.033 |
| FD - N | 0.029 | n/a | 0.035 |
| E - FD | 0.017 | n/a | 0.011 |
| N - FS | 0.003 | n/a | -0.002 |
| E - FS | 0.049 | n/a | 0.039 |
| E - N | 0.046 | n/a | 0.046 |

验证表明基准配置的阻力通常在实验 5% 以内，但不能由此声称所有 8,000 个形变案例均经过风洞验证。

### 8.2 自动质量与收敛检查

- ANSA/Blender 清理非流形、相交或不现实几何；
- 检查坐标对齐、wheelbase 和迎风面积；
- `checkMesh` 检查网格；
- 监测 residuals；
- 对阻力末段求均值和标准差；
- 识别并剔除通过初步检查但对学习造成异常影响的 outlier designs。

## 9. 多模态数据内容

每个设计可包含以下模态：

1. **STL 几何**：用于工程分析、网格和生成式设计；
2. **ANSA 参数模型**：允许生成定制参数数据；
3. **26 维参数表**：用于回归、分类和参数重要性分析；
4. **气动力系数**：`C_D`、总/前/后 `C_L`、`C_m` 的均值和标准差；
5. **原始与后处理 CFD**：三维速度/压力、表面压力、WSS、流线和切片；
6. **点云**：5k、10k、100k、250k 和 500k 表面点；
7. **29 类部件标注**：支持分类、语义分割、检测和自动网格；
8. **类别标签和 Croissant metadata**：支持数据检索和标准化使用。

完整数据超过 39 TB，共约 834,332 个文件。Harvard Dataverse 按任务发布子集；大型原始 OpenFOAM 数据的具体可用性还应以当前数据页面为准。

## 10. 官方机器学习基准

### 10.1 三维几何到阻力

官方划分为：

| 子集 | 样本数 |
|---|---:|
| Train | 5,600 |
| Validation | 1,200 |
| Test | 1,200 |

测试集结果：

| 模型 | MSE (`x10^-5`) | MAE (`x10^-3`) | Max AE (`x10^-3`) | `R²` | 训练时间 | 推理时间 |
|---|---:|---:|---:|---:|---:|---:|
| PointNet | 14.9 | 9.60 | 12.45 | 0.643 | 2.06 h | 0.84 s |
| GCNN | 17.1 | 10.43 | 15.03 | 0.596 | 49 h | 50.8 s |
| RegDGCNN | 14.2 | 9.31 | 12.79 | 0.641 | 12.6 h | 0.85 s |

与单一 Fastback 的 DrivAerNet 相比，三种模型的 `R²` 从约 0.82-0.90 降到约 0.60-0.64，说明跨车身、底盘和车轮配置的泛化显著更难。论文没有报告多随机种子的误差条，细小差异应谨慎解读。

### 10.2 参数表到阻力

论文比较 AutoGluon、Gradient Boosting、XGBoost、LightGBM 和 Random Forest：

- 数据按 80% train / 20% test；
- 训练部分再取 20%、40%、60%、80% 和 100%；
- 单 Fastback 中 AutoGluon 表现更好，混合车型中 LightGBM 更好；
- XGBoost 在训练样本从约 640 增至 3,200 时，`R²` 约由 0.35 提升至 0.55；
- 论文以中位数与 95% confidence interval 展示不同训练规模的表现。

该 80/20 协议服务于参数回归规模实验，不应与 5,600/1,200/1,200 的三维几何基准混为一个划分。

### 10.3 表面压力场

论文还给出不同点数预测及插值回原表面网格的 relative L2：

| 模型 | 直接预测 | 插值到原网格 |
|---|---:|---:|
| PointNet | 18.97%（100k nodes） | 24.84%（350k nodes） |
| RegDGCNN | 24.66%（10k nodes） | 26.44%（350k nodes） |

插值误差高于直接点云预测，说明空间采样和回写方法本身会影响最终误差。比较本项目模型时必须统一点数、采样索引、插值方法和误差计算空间。

## 11. 计算资源与发布

- CFD 在 MIT SuperCloud 上运行；
- 并行使用 60 个节点，总计 2,880 CPU cores；
- 单个 CFD 案例使用 256 cores 和约 1,000 GB memory；
- 总计算成本约 `3e6` CPU-hours；
- 总存储超过 39 TB；
- 数据将/已按子集托管于 Harvard Dataverse；
- 数据及衍生内容采用 CC BY-NC 4.0，仅允许署名条件下的非商业使用和修改。

上述资源描述是整个数据生成平台和单案例配置，不能理解为每个案例同时独占全部 2,880 cores。

## 12. 本项目中的使用方式

本节描述 `RETO++/DrivAerNet` 的工程约定，不是论文官方 benchmark。

### 12.1 任务字段

| PKL 字段 | 含义 | 典型形状 |
|---|---|---:|
| `x_surface` | 表面坐标 | `(1, N_surface, 3)` |
| `y_spressure` | 表面压力 | `(1, N_surface, 1)` |
| `y_wss` | 壁面剪应力 | `(1, N_surface, 3)` |
| `x_volume` | 体场坐标 | `(1, N_volume, 3)` |
| `y_velocity` | 体场速度 | `(1, N_volume, 3)` |

坐标通常采用 min-max 归一化，物理量采用 mean-std 标准化。实际协议必须由前处理脚本和 `normalization_scalars.pkl` 共同确认，不能混用不同版本统计量。

### 12.2 多车型选择

- 每个目录中的数字 ID 可能从 1 重新开始，唯一标识应为 `(configuration, case_id)`；
- 配置级样本数量应在 YAML 中明确记录；
- 随机划分应按配置分层，避免小配置只出现在某一子集；
- 测试集必须在所有模型之间完全一致；
- normalization scalars 仅用训练集计算；
- 研究跨车型泛化时应增加 leave-one-body-type-out 或 leave-one-configuration-out 实验。

### 12.3 指标与可比性

建议同时报告 physical relative L2、physical `R²`、MAE、RMSE、单案例分布、参数量、推理时间和峰值显存。需要明确：

- 指标是在标准化域还是反归一化物理域计算；
- 矢量场是整体计算还是逐分量计算；
- 点云是否使用相同采样索引；
- 插值回原网格时使用何种算法；
- 是否按每个案例平均后再对数据集求均值。

## 13. 与其他汽车 CFD 数据集的区别

| 对比项 | DrivAerNet++ | DrivAerML | DrivAerStar |
|---|---:|---:|---:|
| 样本数 | 8,000 | 500 | 12,000 |
| 车型 | E/F/N，多底盘与车轮 | 单一 Notchback | E/F/N，完整工业部件 |
| CFD | 稳态 RANS | 瞬态 hybrid RANS-LES | 稳态 RANS |
| 单案例体网格 | 24M 全域等效 | 约 160M | 约 12M |
| 总数据量 | 39 TB | 约 30 TB | 约 20 TB |
| 风洞 `C_D` 差异 | 基准配置不超过约 5% | 基准约 6.5% 量级 | 三车型平均约 1.04% |
| 核心优势 | 多模态和配置多样性 | 单案例高保真及湍流统计 | 样本最多且包含更完整部件 |

三者代表不同的数据策略：DrivAerNet++ 强调规模、几何配置和模态；DrivAerML 强调尺度解析 CFD；DrivAerStar 强调工业几何完整性与实验一致性。不能只根据样本数或网格单元数给出绝对优劣。

## 14. 毕业论文可用的简要介绍

下面一段可作为数据集介绍初稿，正式使用时应结合上下文调整并添加原论文引用：

> DrivAerNet++ 是面向汽车空气动力学与三维深度学习构建的大规模多模态 CFD 数据集。该数据集在 DrivAerNet 原有 4,000 个 Fastback 案例基础上扩展到总计 8,000 个设计，覆盖 Estateback、Fastback 和 Notchback 三类车身，以及光滑/详细底盘和多种车轮配置。数据集采用 26 个统一设计参数描述跨类别几何，并通过 OpenFOAM 的 SST `k-omega` 稳态 RANS 方法生成三维流场；其对称半域网格约含 1,200 万个单元，对应约 2,400 万单元的全域分辨率。公开数据超过 39 TB，包括 STL 与参数化几何、气动力系数、完整速度和压力体场、表面压力、壁面剪应力、多分辨率点云以及 29 类汽车部件标注。相较单一车型数据，DrivAerNet++ 更适合评价模型在多车身、多底盘和多车轮构型之间的泛化能力，但其稳态 RANS 数据仍不能完整描述非定常湍流结构。

## 15. 局限性

- 稳态 RANS 不能解析完整非定常湍流尺度；
- 风洞验证集中于少数基准构型，而非全部形变案例；
- 统一入口速度且未系统覆盖偏航角和多工况；
- 多配置分布不完全均衡，随机划分可能产生类别偏差；
- 原始 DrivAerNet 与新增案例在参数模型和网格策略上有继承但不完全同质；
- 官方几何模型基于 DrivAer 产品家族，不能代表 SUV、赛车或商用车的全部设计域；
- 39 TB 数据使完整下载和复现实验成本很高；
- 官方深度学习基准未报告多随机种子 error bars；
- 论文场预测中的点云插值会引入额外误差。

## 16. 推荐实验记录

使用 DrivAerNet++ 撰写论文时，至少记录：

- 数据版本、配置目录和 case ID；
- 各配置的 train/validation/test 数量；
- 输入输出字段、单位和网格位置；
- 原始分辨率、下采样点数、采样和插值方法；
- 坐标与物理量归一化及统计量来源；
- 模型、训练协议、随机种子和硬件；
- normalized/physical relative L2、physical `R²`、MAE/RMSE；
- 参数量、峰值显存和推理时间；
- 是否使用配置标签、部件标签、法向量或拓扑；
- 是否包含原 DrivAerNet 的 4,000 个案例，避免数据重叠或泄漏。

## 17. 论文与数据地址

- 论文：Elrefaie et al., *DrivAerNet++: A Large-Scale Multimodal Car Dataset with Computational Fluid Dynamics Simulations and Deep Learning Benchmarks*, NeurIPS 2024 Datasets and Benchmarks Track。
- 代码与数据入口：`https://github.com/Mohamedelrefaie/DrivAerNet`
- 长期数据托管：Harvard Dataverse 的 DrivAerNet 数据集合。
- 元数据：Croissant metadata。
- 许可：Creative Commons Attribution-NonCommercial 4.0 International (`CC BY-NC 4.0`)。
