# DrivAerML 高保真汽车空气动力学数据集指南

本文档依据论文 **DrivAerML: High-Fidelity Computational Fluid Dynamics Dataset for Road-Car External Aerodynamics**（Ashton et al., arXiv:2408.11969v2, 2025）整理，重点说明数据集的研究定位、几何参数化、高保真 CFD 方法、统计平均、公开数据内容、实验验证与机器学习使用方式。

> 说明：标注为“论文事实”的内容来自论文正文及补充材料；“本项目使用建议”结合本仓库的点云预处理与模型训练流程给出，不属于论文原始实验设置。本文档可作为毕业论文写作底稿，但正式引用时仍应引用原论文。

## 1. 一页速览

| 项目 | DrivAerML |
|---|---|
| 基准车型 | Ford OCDA DrivAer Notchback，封闭冷却入口 |
| 样本数 | 500 个参数化几何变体 |
| 几何变量 | 16 个形变参数 |
| 参数采样 | Modified Extensible Lattice Sequence |
| 几何与网格软件 | ANSA 24.1.0，HeXtreme |
| CFD 软件 | OpenFOAM v2212，自定义瞬态求解器 |
| 仿真类型 | 三维、不可压缩、瞬态 scale-resolving simulation |
| 湍流方法 | SA-sigma-DDES 混合 RANS-LES，附加 enhanced-protection shielding |
| 单案例体网格 | 约 1.6 亿个 hexa-dominant/polyhedral cells |
| 单案例表面数据 | 约 880 万个 cells，`boundary_i.vtp` 约 612 MB |
| 单案例全体场 | `volume_i.vtu` 约 44 GB |
| 数据集总规模 | 约 30 TB |
| 典型计算成本 | 1536 CPU cores 上约 40 小时/案例 |
| 来流速度 | 38.889 m/s |
| 基准 Reynolds 数 | `7.19e6`，基于 2.786 m 轴距 |
| 数据输出 | 去除初始瞬态后的时间平均表面场、体场、一阶/二阶统计量、切片和气动力系数 |
| 公开格式 | VTK (`.vtp`, `.vtu`)、STL、CSV、PNG |
| 许可协议 | CC BY-SA 4.0，允许商业使用但要求署名和相同方式共享 |

## 2. 数据集的研究定位

传统汽车空气动力学机器学习数据常采用 RANS 和相对粗糙的网格。RANS 成本较低，但对于大尺度分离、车轮尾迹和复杂汽车尾流，其预测与实验的相关性可能不足。DrivAerML 的核心目标是提供更接近工业高保真流程的数据：

- 采用复杂的全尺度 Notchback 汽车几何，而不是简单钝体；
- 使用约 1.6 亿单元的工业级网格；
- 使用混合 RANS-LES 尺度解析方法，而不是稳态 RANS；
- 通过自动化流程保证 500 个案例具有一致的网格、求解和统计收敛标准；
- 同时发布表面场、完整体场、切片、几何参数、积分气动力和可视化结果。

因此，DrivAerML 适用于几何到流场的神经代理模型、气动力预测、复杂流动物理研究，以及大规模 CFD 与机器学习效率对比。

## 3. 基准车型与流动条件

### 3.1 基准几何

论文选择 Ford OCDA DrivAer 的 **Notchback** 构型作为唯一基准车型。它具有：

- 静止车轮；
- 封闭的冷却入口；
- 详细的汽车底盘；
- 与第 2 至第 4 届 Automotive CFD Prediction Workshop 一致的基准背景。

DrivAer 原始研究模型还定义了 Fastback 和 Estateback，但 **DrivAerML 的 500 个样本全部是 Notchback 基准上的连续形变，不包含三个车身类别**。这与 DrivAerStar 同时包含 Estateback、Fastback 和 Notchback 的设计不同。

### 3.2 来流与参考量

| 物理量 | 论文设置 |
|---|---:|
| 来流速度 `U_inf` | 38.889 m/s |
| 环境温度 | 293.15 K |
| 运动黏度 | `1.507e-5 m²/s` |
| 基准轴距 | 2.786 m |
| Reynolds 数 | `7.19e6` |
| 基准迎风面积 | 2.17 m² |
| 数据文件采用的参考密度 | 1 kg/m³ |
| 计算域堵塞率 | 约 0.25% |

CFD 使用大尺寸 open-road 计算域。为近似风洞地面边界层，汽车上游地面先采用 slip 条件，再从汽车前方约 2.346 m 处切换为 no-slip 地面；侧面和顶部设置为无黏壁面/对称类边界。公开数据中的压力参考点位于远端出口，因此压力及压力系数与使用不同计算域或参考压力的结果不一定能直接比较。

## 4. 几何参数化

论文使用 ANSA morphing boxes 对基准 Notchback 进行连续形变。500 组参数通过 Modified Extensible Lattice Sequence 生成，使完整设计空间及其子集都能较均匀地覆盖。

16 个参数均表示相对基准几何的变化：

| 参数 | 最小值 | 最大值 |
|---|---:|---:|
| Vehicle Length | -150 mm | +200 mm |
| Vehicle Width | -100 mm | +100 mm |
| Vehicle Height | -100 mm | +100 mm |
| Front Overhang | -150 mm | +100 mm |
| Front Planview | -75 mm | +75 mm |
| Hood Angle | -50 mm | +50 mm |
| Approach Angle | -40 mm | +30 mm |
| Windscreen Angle | -150 mm | +150 mm |
| Greenhouse Tapering | -100 mm | +100 mm |
| Backlight Angle | -100 mm | +200 mm |
| Decklid Height | -50 mm | +50 mm |
| Rear-end Tapering | -90 mm | +70 mm |
| Rear Overhang | -150 mm | +100 mm |
| Rear Diffuser Angle | -50 mm | +50 mm |
| Vehicle Ride Height | -50 mm | +50 mm |
| Vehicle Pitch，车头向上为正 | -1 deg | +1 deg |

这些参数面向汽车工业中常见的局部、小幅设计变化，而不是生成完全不同类别的汽车。数据集的难点是识别细微几何变化引起的非线性流场和气动力差异。

## 5. 网格设置

### 5.1 网格生成

- 使用 ANSA 24.1.0 的 HeXtreme 算法；
- 生成 hexa-dominant 和 polyhedral 混合体网格；
- 每个案例约包含 1.6 亿体单元；
- 单个网格可在约一小时内生成，并满足 OpenFOAM 网格质量要求；
- 尾流、底盘、后视镜等敏感区域通过随几何变化并向下游延伸的 size fields 加密；
- 全流程由 Python 自动化，保证不同几何的处理一致性。

### 5.2 边界层网格

| 设置 | 数值 |
|---|---:|
| 棱柱层数 | 7 |
| 第一层高度 | 0.75 mm |
| 总边界层厚度 | 12 mm |
| 增长率 | 1.2 至 1.4 |

论文选择适配壁面函数的 high-`y+` 网格，而不是 wall-resolved LES。该选择来自 AutoCFD workshop 的对比经验，目标是在工业可承受成本下维持高保真尺度解析能力。

## 6. CFD 方法与数值求解

### 6.1 混合 RANS-LES

DrivAerML 使用 SA-sigma-DDES：

- 附着边界层主要由 Spalart-Allmaras RANS 模型处理；
- 分离流区域切换到等价于 sigma 模型的 LES 形式，解析较大的湍流结构；
- enhanced-protection shielding 防止附着边界层中过早进入 LES 模式，降低 modeled-stress depletion 和非物理提前分离风险。

这使其保真度和计算成本都显著高于普通稳态 RANS。

### 6.2 求解器与离散格式

- 基于 OpenFOAM v2212 的定制求解器，源自 `pimpleFoam`；
- 使用带每时间步多次子迭代的瞬态 SIMPLE 类压力-速度耦合；
- 使用增强 Rhie-Chow 插值降低 LES 区域数值耗散；
- 动量对流项在解析湍流区域使用二阶中心格式，在其他区域使用二阶迎风偏置格式；
- 湍流输运方程使用二阶迎风偏置格式；
- 时间推进使用二阶隐式 Euler 格式；
- 固壁湍流边界条件基于 Spalding 壁面律。

## 7. 瞬态求解与时间平均数据

DrivAerML 的 CFD 求解本身是瞬态的，但公开的主要流场是**时间平均结果**，不能将 `volume_i.vtu` 和 `boundary_i.vtp` 描述为某个瞬时时刻的流场。

每个案例的停止条件由 Meancalc 自动控制：

1. 根据阻力、升力和侧向力时间序列识别并去除初始瞬态；
2. 用无初始瞬态部分评估统计误差；
3. 当阻力系数 95% 置信区间达到正负 1.5 drag counts 时停止；
4. 初始瞬态检测至少使用 25 个 convective time units；
5. 总仿真长度限制在约 40 至 60 convective time units，少于 5% 的案例达到上限。

一个 drag count 对应 `Delta C_D = 0.001`。论文验证案例的物理仿真时间约为 3.0 至 3.6 s。统计控制使不同几何的平均场具有相近的阻力统计不确定度，但有限时长平均仍然包含统计噪声。

## 8. 数据目录与字段

### 8.1 原始目录结构

```text
run_i/
├── boundary_i.vtp
├── drivaer_i.stl
├── force_mom_i.csv
├── force_mom_constref_i.csv
├── geo_parameters_i.csv
├── geo_ref_i.csv
├── volume_i.vtu
├── images/
└── slices/
```

其中 `i` 从 1 到 500。论文报告的典型文件规模为：

| 数据 | 单案例规模 | 主要内容 |
|---|---:|---|
| `drivaer_i.stl` | 约 135 MB | 约 75 万三角形的汽车表面几何 |
| `boundary_i.vtp` | 约 612 MB | 约 880 万表面单元的时间平均场 |
| `volume_i.vtu` | 约 44 GB | 约 1.6 亿体单元的完整时间平均场 |
| `slices/` | 约 907 MB | 65 个二维体场切片 |
| `images/` | 约 87 MB | 流场、表面场、收敛和统计图像 |

### 8.2 体场变量

`volume_i.vtu` 主要包含：

- 相对运动学压力 `pMeanTrim`；
- 压力脉动二阶统计量 `pPrime2MeanTrim`；
- 三分量速度 `UMeanTrim`；
- 已解析 Reynolds stress tensor `UPrime2MeanTrim`；
- 模型化 Reynolds stress tensor；
- 湍流涡黏度 `nutMeanTrim`；
- 静压系数 `CpMeanTrim`；
- 总压系数 `CptMeanTrim`；
- 归一化速度模；
- micro-drag coefficient。

### 8.3 表面变量

`boundary_i.vtp` 主要包含：

- 相对运动学压力；
- 压力脉动二阶统计量；
- 壁面剪应力矢量 `wallShearStressMeanTrim`；
- 静压系数。

### 8.4 二维切片与积分量

- 公开 65 个沿 `x/y/z` 方向的二维切片；
- 切片位置固定在 CFD 坐标系中，不随汽车长度或高度形变，因此同一绝对位置在不同汽车上可能对应不同相对区域；
- CSV 提供阻力、升力、前轴升力、后轴升力、侧向力和力矩系数，以及 95% 置信区间；
- `force_mom_i.csv` 使用每个几何自身的迎风面积、轴距和参考点；
- `force_mom_constref_i.csv` 使用基准车固定参考量。

使用气动力系数时必须注明采用哪一套参考量。几何相关参考量更适合比较形状的气动效率；固定参考量则更接近比较不同尺寸设计产生的实际力变化。

## 9. CFD 验证与可信度

论文使用 Ford 风洞实验中的两个构型验证 CFD：

- case 2a：基准 OCDA DrivAer；
- case 2b：增加前轮空气导流板。

验证内容包括：

- 上车身和底盘中心线压力系数；
- 车轮尾迹和车后尾流速度剖面；
- 车身侧面及轮罩压力；
- 阻力、总升力、前轴升力和后轴升力；
- 前轮导流板造成的气动力与局部流场变化。

论文认为局部压力、底盘流动和导流板引起的趋势总体与实验吻合良好；车后尾流和积分升力仍存在明显偏差。验证表中的基准构型 `C_D` 为实验 0.255、CFD 0.274，不能把 DrivAerML 描述为所有积分量均与实验高度一致。

论文还指出，更细的时间步在敏感底盘区域改善了实验一致性，而数据集采用的较粗时间步是计算成本与精度之间的折中。因此，DrivAerML 是高保真工业级数据，但并非无误差的数值真值。

## 10. 数据集中的气动变化

500 个形变案例覆盖了对汽车工程有意义的阻力和升力范围：

- 论文展示的低阻案例 run 289，`C_D = 0.237`；
- 论文展示的高阻案例 run 115，`C_D = 0.340`；
- 较短、较宽的车身通常产生更大的尾迹和阻力；
- 正向 nose-up pitch 通常增加阻力；
- 增大车宽与升力增加相关；
- 降低 approach angle 可增加前轴下压力；
- 抬高 decklid 与后轴下压力增加相关。

这些是数据集中的相关趋势，不应直接解释为严格的单变量因果关系，因为 16 个参数由多维 DoE 联合变化。

## 11. 机器学习使用口径

### 11.1 适合的任务

DrivAerML 可用于：

1. 汽车几何到表面压力场；
2. 汽车几何到壁面剪应力场；
3. 汽车几何到三维速度场；
4. 阻力、升力及力矩系数回归；
5. 表面场积分得到气动力；
6. 多分辨率、超分辨率和高保真代理建模；
7. 时间平均湍流统计量预测。

### 11.2 官方未规定的内容

原论文主要介绍数据生成和 CFD 验证，而不是模型 benchmark 论文。需要特别注意：

- 没有规定唯一的 train/validation/test 划分；
- 没有发布一套可直接作为统一基线的模型误差表；
- 作者只说明进行过有限的 ML 可用性测试；
- 不应把本项目的 Transolver、CANO、RETO 或其他模型结果写成论文官方结果。

比较模型时必须固定样本划分、点云下采样、归一化统计量、训练协议和评价尺度。

## 12. 与 DrivAerStar 的关键区别

| 对比项 | DrivAerML | DrivAerStar |
|---|---|---|
| 样本数 | 500 | 12,000 |
| 车型范围 | 单一 Notchback 基准的连续形变 | Estateback、Fastback、Notchback |
| 几何参数 | 16 | 20 |
| CFD 类型 | 瞬态混合 RANS-LES，输出时间平均场 | 稳态 RANS |
| 单案例体网格 | 约 1.6 亿 cells | 约 1,200 万 cells |
| 数据总量 | 约 30 TB | 约 20 TB |
| 核心优势 | 单案例高保真、丰富湍流统计量 | 样本规模大、车型域更丰富 |
| 主要局限 | 样本少、仅 Notchback、静止车轮 | 单案例保真度低于尺度解析 CFD |

两者不是简单的“更大”和“更小”关系。DrivAerML 更适合研究高保真流场学习，DrivAerStar 更适合研究大样本和跨车型泛化。

## 13. 本项目中的数据表达

本节描述 `RETO++/DrivAerML` 的工程约定，不是论文原始格式。

原始 VTK 数据经过预处理后，主要映射为：

| PKL 字段 | 含义 | 典型形状 |
|---|---|---:|
| `x_surface` | 表面点坐标 | `(N_surface, 3)` |
| `y_spressure` | 表面压力 | `(N_surface, 1)` |
| `y_wss` | 壁面剪应力 | `(N_surface, 3)` |
| `x_volume` | 体场单元中心坐标 | `(N_volume, 3)` |
| `y_velocity` | 体场速度 | `(N_volume, 3)` |
| `volume_cell_totalpcoeff` | 体场总压系数 | `(N_volume, 1)` |

当前项目存在不同版本的坐标预处理脚本：

- `process_DrivAerML.py` 的 v2 协议分别统计表面与体场坐标尺度；
- `process_DrivAerML_surface_scale.py` 的 v3 协议让表面和体场统一使用汽车表面尺度。

训练或比较实验时必须记录所用 schema 与 `normalization_scalars.pkl`，不能混用两种坐标尺度。物理量采用逐分量 mean-std 标准化；点云下采样后的 10k/100k 点数只是神经网络输入规模，不能称为论文原始网格分辨率。

## 14. 本项目使用建议

### 14.1 数据划分

500 组数据可采用固定随机种子的 `70%/15%/15%` 或 `80%/10%/10%` 划分，但这属于项目协议而非官方标准。建议额外保存具体 case ID，以保证不同模型严格使用同一测试集。

若研究参数空间外推，应按一个或多个几何参数的边界区域构造测试集，而不是只使用随机划分。

### 14.2 归一化与数据泄漏

- 坐标 min-max 和物理量 mean-std 统计量应只由训练集计算；
- 验证集和测试集必须复用训练集统计量；
- 相对 L2 应注明是在标准化空间还是反归一化后的物理空间计算；
- 压力、速度和壁面剪应力应分别报告，矢量场还应报告逐分量误差和方向误差；
- 建议同时报告 physical relative L2 与 physical `R²`。

### 14.3 空间下采样

- 随机下采样速度快，但可能漏掉尾迹剪切层和局部高梯度区域；
- 体素或分层采样更利于空间覆盖；
- 表面压力任务应保证前缘、车轮、底盘和尾部区域具有足够采样密度；
- 体场速度任务应覆盖近壁区、车轮尾迹和车后尾流；
- 比较模型时必须使用相同点集或相同采样种子。

### 14.4 气动力计算

从预测场重建阻力系数需要：

- 表面压力；
- 壁面剪应力；
- 面元法向量和面积；
- 空气密度与来流速度；
- 明确选择固定或几何相关的参考面积；
- 一致的坐标方向、单位和压力参考。

只预测点压力但没有表面拓扑、面积权重和法向量，不能可靠积分得到 `C_D`。

## 15. 毕业论文可用的简要介绍

下面这段可作为数据集介绍的初稿，正式使用时应根据论文上下文调整并添加原论文引用：

> DrivAerML 是面向汽车外流场机器学习研究构建的高保真计算流体力学数据集。该数据集以 Ford OCDA DrivAer Notchback 为基准，通过 16 个几何参数生成 500 个连续形变车型，并采用约 1.6 亿单元的工业级网格开展瞬态混合 RANS-LES 计算。数值模拟基于 OpenFOAM 实现，通过自动化流程完成网格生成、并行求解、初始瞬态识别和统计收敛控制。公开数据包括汽车表面场、完整三维体场、二维切片、几何参数及气动力系数，其中流场数据为去除初始瞬态后的时间平均结果。与采用稳态 RANS 的大样本汽车数据集相比，DrivAerML 的样本数量较少，但单案例空间分辨率更高，并包含速度、压力、壁面剪应力及湍流二阶统计量，适合用于高保真汽车气动代理模型的训练与评价。

## 16. 局限性

论文指出以及由数据范围直接带来的限制包括：

- 只有 Notchback，一般化到 Fastback、Estateback 或 SUV 仍需验证；
- 来流速度和偏航角固定；
- 车轮静止，地面设置也没有完整覆盖真实移动道路条件；
- 冷却通道封闭，没有发动机舱冷却流；
- 只提供一个主要网格分辨率；
- 数据集样本数仅为 500；在本项目中训练大型模型时需要特别控制过拟合；
- 时间平均结果仍存在有限采样带来的统计噪声；
- 较粗时间步在局部敏感区域和积分升力上带来可见偏差。

因此，DrivAerML 适合用作高保真公开基准，但不能代表所有车型、工况和真实道路条件。

## 17. 推荐实验记录

使用 DrivAerML 发表或撰写毕业论文时，至少记录：

- train/validation/test 的 case ID 和随机种子；
- 输入与输出字段；
- 表面或体场任务；
- 原始点数、下采样点数和采样方法；
- 坐标归一化协议及统计量来源；
- 物理量标准化协议；
- 模型参数量、优化器、调度器、训练轮数和硬件；
- normalized/physical relative L2 与 physical `R²`；
- 单案例推理时间和峰值显存；
- 若计算气动力，注明法向量、面元面积、参考面积及压力/摩擦贡献；
- 明确模型输出对应时间平均场，而非逐时间步瞬态场。

## 18. 论文与数据地址

- 论文：Ashton et al., *DrivAerML: High-Fidelity Computational Fluid Dynamics Dataset for Road-Car External Aerodynamics*, arXiv:2408.11969v2, 2025.
- 数据集：`https://huggingface.co/datasets/neashton/drivaerml`
- 项目网站：`https://caemldatasets.org`
- 许可：Creative Commons Attribution-ShareAlike 4.0 International (`CC BY-SA 4.0`)。

