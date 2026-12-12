# ShapeNet 汽车子集与本项目 ShapeNetCar/MLCFD 数据指南

本文档依据论文 **ShapeNet: An Information-Rich 3D Model Repository**（Chang et al., arXiv:1512.03012v1, 2015）整理，但只讨论与汽车类别直接相关的内容。同时结合本仓库 `RETO++/ShapeNet`、原始 Transolver ShapeNetCar 数据读取代码以及 `preprocess/mlcfd_data`，说明本项目实际使用的汽车 CFD 训练数据。

> 重要说明：原始 ShapeNet 论文发布的是带语义分类和几何标注的三维 CAD 模型库，不包含汽车压力场、速度场或 CFD 求解设置。本项目中的 889 个 ShapeNetCar/MLCFD 流场样本是基于 ShapeNet 汽车几何进一步筛选和计算得到的下游数据。论文事实与本项目工程事实必须分开引用。

## 1. 一页速览

| 项目 | 内容 |
|---|---|
| 原始数据集 | ShapeNet |
| 论文 | *ShapeNet: An Information-Rich 3D Model Repository* |
| 论文版本 | arXiv:1512.03012v1，2015 年 12 月 |
| 数据性质 | 互联网收集并整理的三维 CAD/多边形模型 |
| 分类体系 | WordNet synset taxonomy |
| 汽车 synset ID | `02958343` |
| 论文统计的汽车模型数 | 7,497 |
| ShapeNetCore | 约 51,300 个唯一模型、55 个常见类别 |
| 汽车细分类 | sedan、SUV、coupe、racer、sports car、convertible、limousine、minivan 等 |
| 原始几何标注 | 类别、统一朝向、对称面、尺度以及规划/部分发布的部件和关键点标注 |
| 原论文是否包含 CFD | 否 |
| 原论文是否包含压力/速度 | 否 |
| 本项目 CFD 样本数 | 889，分为 `param0` 至 `param8` 九个 fold |
| 本项目联合输入 | 坐标 3 维 + SDF 1 维 + 法向/最近表面方向 3 维，共 7 维 |
| 本项目联合输出 | 速度 3 维 + 压力 1 维，共 4 维 |
| 本项目任务 | 7推4、表面坐标推压力、体场坐标推速度 |

## 2. ShapeNet 汽车子集是什么

ShapeNet 是一个按 WordNet 语义层次组织的大规模三维模型库。论文发布时，ShapeNet 已索引约 300 万个模型，其中约 22 万个模型被分入 3,135 个 WordNet synsets。ShapeNetCore 是其中经过进一步清理、类别验证和朝向对齐的核心子集。

汽车属于 ShapeNetCore 中的 `car` synset：

```text
WordNet synset offset: 02958343
Category name: car
Models reported in the paper: 7,497
```

论文 Table 2 中，汽车是 ShapeNetCore 数量第二多的类别，仅次于 table。论文同时称 ShapeNetCore 约有 51,300 个唯一三维模型，而 Table 2 的类别计数总和为 57,386。两者并不必然矛盾，因为一个模型可被赋予一个或多个 WordNet synsets，类别成员数量相加不等于唯一模型数量。

ShapeNet 是持续更新的数据仓库，因此 7,497 是 2015 年技术报告快照中的汽车数量。当前网站、ShapeNetCore v1/v2 或经过其他论文筛选的数据子集可能具有不同数量，使用时应记录具体版本和模型 ID。

## 3. 汽车类别的语义层次

论文 Figure 4 将汽车放在如下 WordNet 层次中：

```text
artifact
└── wheeled vehicle
    └── motor vehicle
        └── car
```

汽车类别下展示的细分类包括：

- sedan；
- sport utility vehicle；
- coupe；
- racer；
- sports car；
- convertible；
- limousine；
- minivan；
- ambulance；
- roadster；
- station wagon；
- touring car；
- cruiser；
- jeep；
- hot rod；
- hatchback；
- cab。

这些标签是语义类别，不等同于统一的工程参数化车型。不同来源模型的车长、车宽、轮胎、底盘、拓扑和网格密度可能不一致。ShapeNet 汽车子集的多样性高于只围绕同一基准车形变的数据集，但几何一致性和 CFD 可用性也更难保证。

## 4. 汽车模型的来源与清理

### 4.1 原始来源

ShapeNet 的原始三维模型主要来自公开在线模型库：

- Trimble 3D Warehouse；
- Yobi3D 汇集的多个在线三维模型来源；
- 已有研究数据集。

模型主要由互联网用户设计，而不是由统一 CAD 参数模型生成。ShapeNet 使用文本查询获取候选模型，再由人工验证类别标注。

### 4.2 ShapeNetCore 清理

论文将候选内容区分为：

- single 3D models；
- 3D scenes；
- billboards；
- 带大地面或背景平面的模型。

ShapeNetCore 主要保留干净的单对象模型。场景、二维广告牌和大背景平面不适合作为几何学习对象，因此会被识别、标记或排除。

这种清理面向计算机视觉和几何分析，并不等于 CFD 前处理。一个模型即使属于 ShapeNetCore，仍可能存在：

- 非封闭表面；
- 自相交或重叠部件；
- 法向不一致；
- 极小三角形或异常长宽比；
- 车轮、底盘和后视镜缺失；
- 只有外观壳体而没有适合体网格生成的水密几何。

因此，从 7,497 个汽车模型中构造 CFD 数据时必须再次筛选和修复。

## 5. 原论文提供的几何与语义标注

### 5.1 WordNet 类别

每个模型被映射到一个或多个 WordNet synsets。该设计使 ShapeNet 能够与 ImageNet、ConceptNet、Freebase 和 Wikipedia 等外部语义资源建立联系。

### 5.2 统一刚性朝向

ShapeNet 通过算法与人工检查相结合的方式建立类别内一致的 upright/front orientation：

1. 对模型点云执行 PCA，生成候选轴；
2. 由人工选择正确的竖直方向；
3. 在细分类中联合对齐模型；
4. 沿 WordNet 层次逐级对齐；
5. 对自动结果进行人工检查与修正。

统一朝向对汽车 CFD 很重要，因为入口流向、车头方向和升力方向必须一致。但本项目仍应在前处理阶段检查每个样本的坐标轴，不能仅凭 ShapeNet 标签假定所有文件完全一致。

### 5.3 对称性

论文为 ShapeNetCore 模型计算 bilateral symmetry plane。方法通过顶点对对候选平面投票，并验证顶点是否具有对应对称点。

汽车通常近似左右对称，该信息可用于：

- 统一姿态；
- 镜像数据增强；
- 半域 CFD；
- 对称性约束；
- 检测异常几何。

但带方向盘、排气、细节底盘或非对称附件的汽车未必严格对称，使用前仍需验证。

### 5.4 尺度与部件

ShapeNet 计划/提供真实尺寸估计、部件层次、关键点、材料、重量和功能标注。论文中的不同标注处于不同完成阶段，不能默认每个汽车模型都拥有全部字段。

对于 CFD，论文中的尺度估计只能作为辅助信息。正式仿真还需要确定统一长度单位、实车尺度、参考面积、离地高度和计算域尺度。

## 6. 原始 ShapeNet 不包含什么

原始 ShapeNet 论文没有给出汽车 CFD 的：

- 计算域；
- 入口速度和 Reynolds 数；
- 网格数量和边界层设置；
- 湍流模型；
- 稳态或瞬态求解器；
- 压力、速度和壁面剪应力；
- train/validation/test 的汽车流场划分；
- 7维输入或4维输出；
- 场预测基准结果。

因此，毕业论文中应采用如下表述：

> 汽车几何来源于 ShapeNet 汽车类别，随后由下游研究执行几何筛选、CFD 网格生成和数值模拟，形成用于流场学习的 ShapeNetCar/MLCFD 数据。

不应写成：

> ShapeNet 论文发布了 7,497 个汽车 CFD 速度和压力场。

后一句是不正确的。

## 7. 本项目使用的 ShapeNetCar/MLCFD 子集

本节是对仓库代码和本地数据格式的说明，不属于 2015 年 ShapeNet 原论文。

### 7.1 样本数量与 fold

原始 Transolver ShapeNetCar 数据读取代码将 CFD 子集分成九个 fold：

| Fold | 样本数 |
|---|---:|
| `param0` | 100 |
| `param1` | 99 |
| `param2` | 97 |
| `param3` | 100 |
| `param4` | 100 |
| `param5` | 96 |
| `param6` | 100 |
| `param7` | 98 |
| `param8` | 99 |
| 合计 | 889 |

默认 fold 交叉验证协议以一个 fold 作为验证集，其余八个 fold 作为训练集。例如 `fold_id=0` 时：

```text
validation: param0
training:   param1-param8
```

该协议没有独立 test fold。若论文需要严格的 train/validation/test 三部分，应额外固定一个测试 fold，或使用外层交叉验证，并确保测试集不参与归一化和模型选择。

### 7.2 原始 CFD 文件

每个样本的旧版读取逻辑主要使用：

```text
quadpress_smpl.vtk   # 汽车表面压力网格
hexvelo_smpl.vtk     # 外部体场速度网格
```

两个 VTK 文件的点被组合为一个非结构点/图样本。表面节点通过压力网格确定，体场节点从速度网格中排除与表面坐标重合的节点后得到。

### 7.3 七维输入

联合任务的每个节点输入为：

| 通道 | 含义 |
|---|---|
| 1-3 | 三维坐标 `x, y, z` |
| 4 | 到汽车表面的最近距离/SDF |
| 5-7 | 三维法向或指向最近表面点的单位方向 |

即：

```text
input = [x, y, z, sdf, normal_x, normal_y, normal_z]
shape = (N, 7)
```

对表面节点，SDF 为零，方向特征来自表面法向；对外部体场节点，距离和方向由最近表面点计算。旧代码称其为 SDF，但实现主要计算最近表面的非负欧氏距离，并未显式判断物体内外符号，因此更准确的名称是 unsigned distance/nearest-surface distance。

### 7.4 四维输出

联合监督目标为：

```text
output = [velocity_x, velocity_y, velocity_z, pressure]
shape = (N, 4)
```

实际物理任务具有掩码：

- 在体场节点评价三分量速度；
- 在表面节点评价压力；
- 不应把填充到体场节点的零压力当成真实体压力监督；
- 不应把表面节点的速度填充值与真正的近壁速度标签混淆。

因此，“7推4”表示网络以统一张量输出四个通道，但有效损失应根据 `surface_mask` 分别计算速度与压力。

## 8. 本项目的三种训练任务

`RETO++/ShapeNet` 当前支持：

| 任务 | 配置中的名称 | 输入 | 输出 |
|---|---|---|---|
| 联合场预测 | `p_and_v` | `(N, 7)` 坐标/SDF/方向 | `(N, 4)` 速度+压力 |
| 表面压力 | `surface_pressure` | `(N_surface, 3)` 表面坐标 | `(N_surface, 1)` 压力 |
| 体场速度 | `volume_velocity` | `(N_volume, 3)` 体场坐标 | `(N_volume, 3)` 速度 |

对应示例配置为：

```text
config_mlcfd_combined.yml
config_mlcfd_surface_pressure.yml
config_mlcfd_volume_velocity.yml
```

当前仓库还为不同模型准备了各自的 pressure/velocity YAML。模型的 `space_dim` 和 `out_dim` 必须与任务一致：

```text
7推4:          space_dim=7, out_dim=4
表面坐标推压力: space_dim=3, out_dim=1
体场坐标推速度: space_dim=3, out_dim=3
```

## 9. 本项目 PKL 数据结构

新版 `mlcfd-split-fields-v3` PKL 同时保留联合字段和拆分字段：

| 字段 | 含义 | 典型形状 |
|---|---|---:|
| `input`/`x` | 联合七维输入 | `(N, 7)` |
| `output`/`y` | 联合四维输出 | `(N, 4)` |
| `pos` | 联合节点坐标 | `(N, 3)` |
| `surface_mask`/`surf` | 表面节点布尔掩码 | `(N,)` |
| `x_surface` | 表面坐标 | `(N_surface, 3)` |
| `y_spressure` | 表面压力 | `(N_surface, 1)` |
| `x_volume` | 体场坐标 | `(N_volume, 3)` |
| `y_velocity` | 体场速度 | `(N_volume, 3)` |

本地测试样本通常有约 3 万个联合节点，但每个案例的点数可能不同。因此当前 DataLoader 要求 `batch_size=1`，除非增加 padding、packing 或固定点数采样。

## 10. 归一化协议

### 10.1 原始 Transolver/ShapeNetCar 协议

旧版实现使用训练集计算全部七维输入和四维输出的 mean-std：

```text
x_norm = (x - mean_in) / std_in
y_norm = (y - mean_out) / std_out
```

验证集复用训练集统计量。

### 10.2 当前拆分字段协议

`preprocess/process_mlcfd_split.py` 生成的 v3 数据使用：

- `x_surface`：表面点全局 min-max；
- `x_volume`：体场点全局 min-max；
- `y_spressure`：表面压力逐分量 mean-std；
- `y_velocity`：体场速度逐分量 mean-std；
- SDF：保留源数据已有归一化；
- 法向/方向：保持单位向量。

联合任务中的坐标部分也按 surface/volume mask 使用对应尺度。比较模型时必须使用同一份 `normalization_scalars.pkl`，并注明指标是在标准化空间还是反归一化后的物理空间计算。

## 11. 数据集的优势

### 11.1 几何多样性

与围绕单一 DrivAer 基准车连续形变的数据不同，ShapeNet 汽车来自不同设计者和多个细分类，包含更大的拓扑、比例和风格变化，适合检验模型对任意汽车几何的泛化。

### 11.2 多任务学习

同一数据结构可支持：

- 表面压力预测；
- 三维速度预测；
- 联合速度-压力预测；
- SDF/距离场条件建模；
- 几何分类、检索和生成；
- 表面与体场之间的信息传递。

### 11.3 与 WordNet 的语义联系

汽车具有统一 synset ID 和细分类层次，可用于研究按汽车类型进行分层评价或跨类别泛化。

## 12. 局限性与风险

### 12.1 原始几何不是统一工程 CAD

互联网 CAD 模型的拓扑、尺度、部件完整性和网格密度差异很大。一些汽车缺少车轮、底盘、后视镜或内部细节，不能把所有 ShapeNet 汽车称为工业级完整车型。

### 12.2 CFD 子集远小于汽车 synset

原论文报告 7,497 个汽车模型，本项目 CFD 子集只有 889 个样本，约为原始汽车类别的一小部分。模型在这 889 个案例上的性能不能自动代表对全部 ShapeNet 汽车的泛化能力。

### 12.3 原论文无法提供 CFD 保真度依据

ShapeNet 论文没有描述 MLCFD 的求解器、湍流模型、来流速度、Reynolds 数、网格收敛性和风洞验证。因此这些信息必须从生成该 CFD 子集的下游论文或数据说明中单独引用。

### 12.4 距离特征的命名

本项目旧代码中的 `sdf` 主要是非负最近表面距离，不是严格带正负号的 signed distance。毕业论文应根据实际实现写作“到表面的距离”，或明确说明符号约定。

### 12.5 Fold 不等于独立测试集

九折协议默认只区分训练与验证。若反复根据同一 fold 调参，该 fold 已经成为模型选择集，不能再作为无偏测试集报告最终性能。

### 12.6 许可与来源

ShapeNet 汇集多个在线来源，论文强调保存模型和标注的 provenance，但没有在本文中给出一个可替代所有源模型条款的统一开放许可。实际下载和再发布时应遵守当前 ShapeNet Terms of Use 以及相关源模型限制，不应直接套用 DrivAerNet 的 CC BY-NC 许可。

## 13. 推荐评价方法

对于本项目的 ShapeNetCar CFD 任务，建议报告：

- 表面压力 physical relative L2、`R²`、MAE 和 RMSE；
- 体场速度整体及三个分量的 physical relative L2、`R²` 和 RMSE；
- 联合任务分别报告压力与速度，不使用单一混合误差掩盖差异；
- 每个 case 的误差分布和最差案例；
- 各 fold 的均值和标准差；
- 不同汽车细分类或几何复杂度下的误差；
- 参数量、峰值显存和单案例推理时间；
- 若回写原 VTK，报告插值前后误差。

所有模型必须共享 fold、PKL 文件、归一化统计量、采样点和指标实现。

## 14. 毕业论文可用的简要介绍

下面一段可作为数据集介绍初稿。正式使用时，应分别引用 ShapeNet 原论文和生成汽车 CFD 子集的下游数据来源：

> ShapeNet 是一个按 WordNet 语义层次组织的大规模三维 CAD 模型库。其 ShapeNetCore 子集包含约 5.13 万个经过类别验证和朝向对齐的唯一模型，其中汽车类别对应 WordNet synset `02958343`，论文发布时共包含 7,497 个模型，覆盖轿车、运动型多用途车、跑车、敞篷车和旅行车等多种细分类。原始 ShapeNet 仅提供汽车几何及语义、朝向和对称性等标注，不包含计算流体力学结果。本文使用的 ShapeNetCar/MLCFD 数据是在 ShapeNet 汽车几何基础上进一步筛选并生成的流场子集，共含 889 个案例。每个节点采用三维坐标、到汽车表面的距离和三维方向特征构成七维输入，并以三分量速度和压力构成四维输出，从而支持汽车表面压力、外部体场速度以及速度-压力联合预测任务。

## 15. 推荐实验记录

使用该数据撰写毕业论文时，至少记录：

- ShapeNet/ShapeNetCore 版本及汽车模型 ID；
- CFD 子集的来源、案例数量和缺失样本；
- 九个 fold 的具体划分及独立测试协议；
- 表面与体场节点数量；
- 输入特征定义，尤其是 SDF/非负距离的区别；
- 输出通道顺序和 `surface_mask` 的使用方式；
- 坐标和物理量归一化统计量的来源；
- 训练超参数、随机种子和硬件；
- normalized 与 physical 指标；
- 原始网格、下采样和插值方法；
- 模型参数量、显存和推理时间。

## 16. 论文与数据地址

- 原始论文：Chang et al., *ShapeNet: An Information-Rich 3D Model Repository*, arXiv:1512.03012v1, 2015。
- ShapeNet 网站：`https://www.shapenet.org`
- 汽车 WordNet synset：`02958343`
- 本项目训练目录：`RETO++/ShapeNet`
- 本项目预处理数据目录：`preprocess/mlcfd_data`
- 本项目旧版 CFD 文件：`quadpress_smpl.vtk` 与 `hexvelo_smpl.vtk`

> 若需要在毕业论文中完整介绍 CFD 求解条件，还必须补充 ShapeNetCar/MLCFD 流场生成所依据的下游论文或官方数据说明；仅引用 ShapeNet 2015 论文是不充分的。
