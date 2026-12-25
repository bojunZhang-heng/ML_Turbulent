# DrivAerNet 数据集与基准指南

本文档依据论文 **DrivAerNet: A Parametric Car Dataset for Data-Driven Aerodynamic Design and Prediction**（Elrefaie et al., arXiv:2403.08055v2, 2025）整理，重点说明数据集的研究定位、参数化几何、CFD 设置、数据内容、数值验证和机器学习基准。

> 说明：标注为“论文事实”的内容来自论文正文及附录；“本项目使用建议”结合本仓库的点云预处理与模型训练流程给出，不属于论文原始实验设置。本文档可作为毕业论文写作底稿，但正式引用时仍应引用原论文。

## 1. 一页速览

| 项目 | DrivAerNet |
|---|---|
| 基准车型 | DrivAer Fastback，详细底盘、开放式详细车轮和后视镜（`F_D_WW_WM`/论文中的 `FDwWwM`） |
| 样本数 | 4,000 个参数化汽车设计 |
| 车型范围 | 单一 Fastback 构型上的连续几何变化 |
| 几何变量 | 50 个几何参数，32 个可变形实体 |
| 参数采样 | Optimal Latin Hypercube Sampling + Enhanced Stochastic Evolutionary Algorithm（ESE） |
| 参数化软件 | ANSA morphing |
| CFD 软件 | OpenFOAM v11 |
| 仿真类型 | 三维、稳态、不可压缩 RANS |
| 压力-速度耦合 | `simpleFoam`，SIMPLE |
| 湍流模型 | SST `k-omega` |
| 单案例体网格 | 约 800 万或 1,600 万 cells |
| 汽车表面网格 | 约 54 万 faces |
| 来流速度 | 30 m/s |
| Reynolds 数 | 约 `9.39e6`，以车长为特征尺度 |
| 总计算成本 | 约 352,000 CPU-hours |
| 完整体场规模 | 约 5.6 TB |
| 主要数据 | STL、参数表、气动力系数、三维速度/压力、表面压力和壁面剪应力 |
| 官方 ML 划分 | 70%/15%/15%，即 2,800/600/600 |
| 许可协议 | CC BY-NC 4.0，仅限非商业研究和教育用途 |

## 2. 数据集的研究定位

DrivAerNet 面向汽车空气动力学的机器学习代理建模和数据驱动设计。论文认为，既有公开数据通常存在二维问题占比高、汽车几何过度简化、缺少车轮与底盘，或三维网格分辨率不一致等问题。DrivAerNet 的主要贡献是：

- 基于工业标准 DrivAer 几何生成 4,000 个可行设计；
- 保留车轮、后视镜和详细底盘等显著影响阻力的部件；
- 对每个设计执行自动化网格生成、稳态 RANS 求解和质量检查；
- 同时公开几何、参数、积分气动力、表面场和完整三维流场；
- 提供直接处理三维点云/网格的 RegDGCNN 阻力预测基准。

论文将该数据集称为相对既有公开汽车数据更高保真的 CFD 数据集，但也明确指出其仍是稳态 RANS。工业后期设计常使用瞬态 hybrid RANS-LES、WMLES 和约 `O(100M)` 单元的网格。因此，DrivAerNet 更适合大规模初始设计空间探索，不能笼统描述为最高保真数值真值。

## 3. 基准车型与几何范围

### 3.1 基准构型

DrivAerNet 选择 1:1 尺度的 DrivAer Fastback 作为基准，包含：

- detailed underbody；
- open detailed wheels；
- side mirrors。

论文将该配置记为 `FDwWwM`；DrivAerNet++ 的目录命名体系中通常写作 `F_D_WW_WM`。选择完整构型的原因是部件简化会明显低估阻力：论文引用的研究表明，详细底盘约增加 32-34 drag counts，后视镜约增加 14-16 counts，车轮约增加 102 counts。这里一个 drag count 表示 `Delta C_D = 0.0001`。

### 3.2 单一车型参数域

DrivAerNet 的 4,000 个案例均来自同一 Fastback 基准的连续形变。它不是 Fastback、Notchback 和 Estateback 三类车型的混合数据集。三类车身、多底盘及多车轮构型是 DrivAerNet++ 的主要扩展。

因此，DrivAerNet 更适合研究同一汽车产品家族内的细微设计变化；若研究跨车型泛化，仅使用该数据集是不充分的。

## 4. 几何参数化与设计采样

论文使用 ANSA 建立参数化模型：

- 50 个几何参数控制车身整体尺寸、局部曲面和空气动力学特征；
- 32 个 morphable entities 由 morphing boxes 等工具变形；
- Optimal Latin Hypercube Sampling 用于覆盖多维设计空间；
- Enhanced Stochastic Evolutionary Algorithm 改善空间填充性质；
- 自动检查并修复非流形边、表面相交、内部孔洞和其他不可计算几何；
- 仅将通过几何与 CFD 可行性检查的设计纳入数据集。

参数变化针对实际汽车设计中的渐进式调整，而不是生成任意类别的汽车。论文使用平均成对 Chamfer distance 描述几何多样性：DrivAerNet 得分为 0.171，ShapeNet 汽车得分为 0.433。较低得分并不表示 DrivAerNet 没有工程价值，而是说明它聚焦高质量工业几何上的细微变化；ShapeNet 类别更加分散，但存在单体几何、缺少底盘/车轮和网格质量不一致等问题。

## 5. 网格生成与分辨率

### 5.1 网格方法

- 使用 OpenFOAM `snappyHexMesh` 自动生成体网格；
- 根据每个汽车的尺寸调整计算域、包围盒和加密区域；
- 设置四个 refinement zones；
- 在汽车表面附近添加层状网格，以描述边界层发展；
- 对车后尾迹等关键区域进行局部加密；
- 汽车表面约含 54 万 faces。

### 5.2 网格敏感性

论文对基准 Fastback 比较两种网格：

| 网格 | 单元数 | CPU-hours | 相对实验差异 | 相对参考 CFD 差异 |
|---|---:|---:|---:|---:|
| RANS coarse | 800 万 | 88 | 2.81% | 1.70% |
| RANS fine | 1,600 万 | 205 | 0.81% | 1.88% |

最终数据集使用约 800 万和 1,600 万单元的网格，在大规模样本数量、计算成本和数值精度之间折中。不能把本项目下采样后的 10k、100k 点云称为论文原始网格分辨率。

## 6. CFD 方法与边界条件

### 6.1 求解设置

| 设置 | 论文配置 |
|---|---|
| 软件 | OpenFOAM v11 |
| 求解器 | `simpleFoam` |
| 流动 | 稳态、不可压缩 RANS |
| 湍流模型 | SST `k-omega` |
| 压力-速度耦合 | SIMPLE |
| 入口速度 | 30 m/s |
| Reynolds 数 | 约 `9.39e6` |
| 近壁处理 | `nutUSpaldingWallFunction` |
| 速度对流项 | bounded Gauss linearUpwindV，二阶 |
| 梯度 | Gauss linear + multidimensional limiter |

### 6.2 边界条件

- 入口采用均匀速度；
- 出口采用压力条件，速度使用可处理回流的 outflow/inlet 类条件；
- 汽车表面为 no-slip；
- 车轮采用 rotating wall；
- 计算域顶部和侧面采用 slip；
- 网格随汽车尺寸和尾流区域调整，而不是将所有汽车缩放到固定长度。

主要输出包括三维速度场、压力场、表面压力、壁面剪应力和气动力系数。

## 7. 数据内容与规模

论文按任务拆分数据，以降低完整数据下载门槛：

| 数据内容 | 格式 | 论文报告规模或信息 |
|---|---|---|
| 汽车几何 | STL | 4,000 个几何合计约 84 GB |
| 几何参数 | tabular/CSV | 50 个参数及设计信息 |
| 气动力系数 | CSV | `C_m`、`C_D`、`C_L`、`C_L,f`、`C_L,r` |
| 完整三维体场 | VTK | 速度、压力等，合计约 5.6 TB |
| 表面压力 | VTK | 合计约 102 GB |
| 壁面剪应力 | VTK | 合计约 200 GB |
| 派生结果 | VTK/图像等 | `y+`、流线、横截面等任务子集 |

完整发布内容可能分布在不同 Harvard Dataverse 子集中。实际使用时应根据下载页面核对字段、单位、网格位置和案例 ID，不应假设每个轻量子集都包含完整体场。

## 8. 数值可信度与局限

### 8.1 可信度依据

- 基准 DrivAer 具有公开的实验和参考 CFD 数据；
- 论文执行网格敏感性分析；
- coarse/fine 网格的阻力相对实验差异分别为 2.81% 和 0.81%；
- 自动检查几何完整性、网格质量和求解收敛；
- 每个几何使用统一的自动化求解流程。

### 8.2 不能忽略的限制

- 稳态 RANS 无法解析全部非定常湍流尺度；
- 只有单一 Fastback 参数域；
- 来流速度和主要工况固定；
- 参数空间主要描述工程上的局部变化，不代表任意汽车类别；
- 800 万到 1,600 万单元低于部分工业瞬态尺度解析计算；
- CFD 与实验一致性只对基准配置进行了验证，不能直接等同于每个形变案例都有独立风洞验证。

## 9. 官方机器学习基准

### 9.1 数据划分

论文使用固定的 70%/15%/15% 比例：

| 子集 | 样本数 |
|---|---:|
| Train | 2,800 |
| Validation | 600 |
| Test | 600 |

训练规模实验进一步使用训练集的 20%、40%、60%、80% 和 100%，用于分析样本数量对泛化误差的影响。

### 9.2 RegDGCNN 设置

- 输入为每辆汽车随机/采样得到的 5,000 个三维点；
- batch size 为 32；
- Adam，初始学习率 `1e-3`；
- ReduceLROnPlateau，patience 10、factor 0.1；
- 训练 100 epochs；
- 使用 4 张 NVIDIA A100 80GB GPU；
- 训练约 3.2 小时；
- 原论文报告测试集 `R²` 约 0.90。

DrivAerNet++ 论文使用统一协议重新给出三种模型在 DrivAerNet 600 个测试案例上的结果：

| 模型 | MSE (`x10^-5`) | MAE (`x10^-3`) | Max AE (`x10^-3`) | `R²` |
|---|---:|---:|---:|---:|
| PointNet | 12.0 | 8.85 | 10.18 | 0.826 |
| GCNN | 10.7 | 7.17 | 10.97 | 0.874 |
| RegDGCNN | 8.01 | 6.91 | 8.80 | 0.901 |

这些指标针对由三维几何回归阻力系数 `C_D`，不是表面压力或体场速度的 relative L2。不能将本项目场预测误差直接与该表比较。

## 10. 与 DrivAerNet++、DrivAerML 和 DrivAerStar 的区别

| 对比项 | DrivAerNet | DrivAerNet++ | DrivAerML | DrivAerStar |
|---|---:|---:|---:|---:|
| 样本数 | 4,000 | 8,000 | 500 | 12,000 |
| 车型 | 单一 Fastback | Estateback/Fastback/Notchback | 单一 Notchback | Estateback/Fastback/Notchback |
| 几何参数 | 50 | 统一模型 26；原始 Fastback 50 | 16 | 20 |
| CFD | 稳态 RANS | 稳态 RANS | 瞬态 hybrid RANS-LES | 稳态 RANS |
| 单案例体网格 | 8M-16M | 24M 全域等效 | 约 160M | 约 12M |
| 核心优势 | 高质量单车型参数域 | 多构型、多模态、大规模 | 单案例高保真 | 样本最多、工业细节丰富 |

DrivAerNet 与 DrivAerNet++ 有继承关系：后者在原有 4,000 个 Fastback 案例基础上新增约 4,000 个多构型案例，使总规模达到 8,000。写作时不宜将两者当作完全互不重叠的数据集简单相加。

## 11. 本项目中的数据表达

本节描述 `RETO++/DrivAerNet` 的工程约定，不是论文原始格式。

预处理后的 PKL 主要使用：

| PKL 字段 | 含义 | 典型形状 |
|---|---|---:|
| `x_surface` | 归一化表面点坐标 | `(1, N_surface, 3)` |
| `y_spressure` | 标准化表面压力 | `(1, N_surface, 1)` |
| `y_wss` | 标准化壁面剪应力 | `(1, N_surface, 3)` |
| `x_volume` | 归一化体场坐标 | `(1, N_volume, 3)` |
| `y_velocity` | 标准化体场速度 | `(1, N_volume, 3)` |

项目代码通常对坐标采用 min-max 归一化，对物理量采用 mean-std 标准化，并由 `normalization_scalars.pkl` 保存统计量。具体 schema 应以生成该 PKL 的前处理脚本为准，不同版本的数据不能仅凭字段名判断归一化协议一致。

## 12. 本项目使用建议

### 12.1 数据划分

- 若复现官方阻力基准，使用官方 2,800/600/600 case ID；
- 场预测模型也应让所有模型共享同一组 case ID；
- normalization scalars 只由训练集计算，验证集和测试集不得参与；
- 同一基准中固定点云下采样方法、点数和随机种子；
- 若使用 DrivAerNet++ 的多车型目录，应将 `(configuration, case_id)` 作为唯一标识。

### 12.2 场预测指标

建议同时报告：

- 反归一化物理场上的 relative L2；
- 反归一化物理场上的 `R²`；
- MAE/RMSE；
- 速度各分量误差和速度模误差；
- 单案例误差分布，而不只报告总体平均值；
- 参数量、峰值显存和单案例推理时间。

必须注明 relative L2 在标准化空间还是物理空间计算，两者数值不可直接比较。

### 12.3 从表面场计算阻力

除了表面压力或壁面剪应力，还需要：

- 表面面元拓扑和面积；
- 单位外法向量；
- 空气密度和来流速度；
- 一致的压力参考；
- 参考迎风面积；
- 压力阻力和摩擦阻力的方向约定。

只有无拓扑的点压力不能可靠积分得到 `C_D`。

## 13. 毕业论文可用的简要介绍

下面一段可作为数据集介绍初稿，正式使用时应结合上下文调整并添加原论文引用：

> DrivAerNet 是面向数据驱动汽车空气动力学研究构建的大规模参数化 CFD 数据集。该数据集以包含详细底盘、开放式车轮和后视镜的 DrivAer Fastback 为基准，利用 ANSA 对 32 个可变形实体进行参数化，并通过 50 个几何参数和优化拉丁超立方采样生成 4,000 个设计。每个案例采用 OpenFOAM 开展稳态不可压缩 RANS 计算，使用 SST `k-omega` 湍流模型和约 800 万至 1,600 万个体网格单元。公开数据包括高分辨率 STL 几何、设计参数、气动力系数、汽车表面压力与壁面剪应力，以及三维速度和压力体场。该数据集兼顾了工程几何细节、数据规模和计算成本，适合用于同一 Fastback 参数域内的气动力回归、流场预测和代理模型研究，但其稳态 RANS 保真度和单一车型范围仍限制了对复杂非定常流动及跨车型场景的直接推广。

## 14. 推荐实验记录

使用 DrivAerNet 撰写论文时，至少记录：

- 数据发布版本和下载子集；
- train/validation/test 的 case ID；
- 输入、输出字段及单位；
- 原始网格规模、下采样点数和采样方法；
- 坐标与物理量归一化统计量的来源；
- 模型、优化器、调度器、epoch、随机种子和硬件；
- normalized/physical relative L2 与 physical `R²`；
- 参数量、推理速度和峰值显存；
- 是否使用表面拓扑、法向量或分割信息；
- 若计算气动力，记录参考面积和压力/摩擦贡献。

## 15. 论文与数据地址

- 论文：Elrefaie, Dai and Ahmed, *DrivAerNet: A Parametric Car Dataset for Data-Driven Aerodynamic Design and Prediction*, arXiv:2403.08055v2, 2025。
- 代码与数据入口：`https://github.com/Mohamedelrefaie/DrivAerNet`
- 长期数据托管：Harvard Dataverse 的 DrivAerNet 数据集合。
- 许可：Creative Commons Attribution-NonCommercial 4.0 International (`CC BY-NC 4.0`)。
