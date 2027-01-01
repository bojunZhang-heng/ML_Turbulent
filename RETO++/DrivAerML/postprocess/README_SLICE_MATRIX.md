# `plots/plot_slice_matrix.py` 使用说明

## 作用

用于提取并可视化 **Transolver 的 Slice Matrix A（切片分配矩阵）**，输出类似
参考图 (c) 的「每个 slice 一幅空间分配图」网格（`slice_num=64` 时为 8×8 小图）。

## 原理

Transolver 每个 block 的 `Physics_Attention_Irregular_Mesh.forward` 里：

```python
slice_weights = softmax(in_project_slice(x_mid) / temperature)   # (B, heads, N, G)
```

脚本注册 forward hook 到 `model.blocks[block].Attn.in_project_slice`，拿到其输出后
按 `Attn.temperature` 复算 softmax，得到 `(B, heads, N, G)` 的 slice 权重；再按
`--head` 取单个 head，或（省略 `--head` 时）对全部 heads 求平均，最后调用
`plots/slice_matrix.py::plot_slice_matrix()` 画出网格图。

> 不改动任何训练/模型代码；所有计算都在 postprocess 里用 hook 完成。

## 运行方式

从 `DrivAerML/` 目录：

```bash
python postprocess/plots/plot_slice_matrix.py \
  --config config_Transolver_surface_pressure.yml \
  --checkpoint /path/to/best_model_Transolver_*.pth \
  --data-path /data/zhangbojun/DrivAerML/drivaerML_N10k_surface_scale \
  --device cuda \
  --block -1 \
  --head 0 \
  --output-dir postprocess_results/slice_matrix
```

从 `postprocess/` 目录（`submit_slice.sh` 就是这样调的）：

```bash
python ./plots/plot_slice_matrix.py \
  --config ../config_Transolver_surface_pressure.yml \
  --checkpoint ../experiment_DrivAerML_Transolver_surface_pressure/best_model_Transolver_*.pth \
  --data-path /data/zhangbojun/DrivAerML/drivaerML_N10k_surface_scale \
  --device cuda \
  --block -1 \
  --head 0 \
  --output-dir postprocess_results/slice_matrix
```

## 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--config` | 必填 | 训练 yml（如 `config_Transolver_surface_pressure.yml`） |
| `--checkpoint` | 必填 | Transolver 训练好的 `.pth` |
| `--data-path` | 用 yml 的 `data_path` | 覆盖数据路径（本地调试时指定本地数据） |
| `--device` | `auto` | `auto/cpu/cuda/mps` |
| `--case-id` | 测试集第一个 | 指定要画的测试样本 ID，例如 `406` |
| `--block` | `0` | 看第几个 Transolver block；`-1` = **最后一个 block**，`3` = 第 4 个 |
| `--head` | `None`（平均） | 指定 attention head；**不写 `--head` = 对全部 heads 求平均** |
| `--output-dir` | `postprocess_results/slice_matrix` | 输出目录（npz + png） |
| `--cmap` | `coolwarm` | 配色：可选 `seismic` / `bwr` / `jet` / `turbo` 等 |
| `--vmax-percentile` | 空（用全局 max） | 用某百分位作为色标上限，避免个别极大值拉低对比度 |

## 布局/外观参数（`plots/slice_matrix.py` 顶部）

下面这些是**模块级常量**，在 `postprocess/plots/slice_matrix.py` 文件顶部的
`# ===== 出图参数（按需修改）=====` 区块里直接改，改完重新跑（或重跑出图函数）即可：

| 常量 | 默认 | 说明 |
|---|---|---|
| `PANEL_INCHES` | `1.1` | 每个切片小图的尺寸（英寸）；越大整张图越大 |
| `COL_GAP` | `0.02` | 列间距（`wspace`，占子图宽度的比例）；越小列越紧 |
| `ROW_GAP` | `-0.8` | 行间距（`hspace`，占子图高度的比例）；**负值让行更近**，越小行越紧（原 `0.02` 行间空白很大） |
| `COLORBAR_WIDTH` | `0.025` | 共享 colorbar 宽度（占图比例）；**调大 = 更粗**（原 `0.012`） |
| `COLORBAR_TICKS` | `5` | colorbar 刻度数量 |
| `CMAP` | `coolwarm` | 颜色映射（低=蓝，高=红）；文件顶部已用注释列出 `viridis` / `cividis` / `plasma` / `YlOrRd` / `Reds` / `Blues` / `turbo` 等备选，改用只需替换这一行 |
| `POINT_SIZE` | `1.0` | 散点大小 |
| `ELEVATION` / `AZIMUTH` | `18` / `125` | 3D 视角 |
| `OUTPUT_DPI` | `300` | 输出分辨率 |
| `SHOW_INDEX` | `False` | 是否在每幅小图右上角显示切片编号 |

> `ROW_GAP` 用负值是因为 64 个切片排成 8 行、每个小图内部上下空白较多，
> 负的 `hspace` 能只收紧空白而不让车互相重叠；实测 `-0.5`~`-0.8` 都不会重叠。
> 觉得还不够紧可以继续调小，例如 `-0.8`；变太挤就调回 `-0.5` 或 `-0.4`。

## 典型设置

- **复现参考图（CANO 论文对比图）**：用 `--block -1 --head 0`（最后一层、第一个 head）。
- **看 head 平均效果**：保留 `--block -1`，**去掉 `--head`**（默认 `None` → `weights_all.mean(dim=0)`）。
- **看不同层的分配**：可分别跑 `--block 0`、`--block 3`、`--block -1` 对比；layer 越深越接近输出、空间结构通常更抽象。
- **颜色对比不明显**：可以用 `--vmax-percentile 99`，或换 `--cmap seismic`。

## 输出文件

- `slice_matrix_<model>_block<block>_<case_id>.npz`
  - `coords`: `(N, 3)` 点云坐标
  - `weights`: `(N, G)` 每个切片对该点的分配权重（已按 `--head` 处理）
- `slice_matrix_<model>_block<block>_<case_id>.png`
  - 8×8（`ceil(sqrt(G))`）空间分配图网格 + 右侧共享 colorbar

## 批处理提交

`postprocess/submit_slice.sh` 已按 `submit_test.sh` 的模板写好：

```bash
bash postprocess/submit_slice.sh
# 或
cd postprocess && bash submit_slice.sh
```

打开脚本后修改 `CHECKPOINT`（以及如需 `CONFIG` / `DATA_PATH` / `BLOCK` / `HEAD_ARGS`）即可。
日志保存在 `postprocess/logs/slice_Transolver_DrivAerML_<timestamp>.log`。

## 注意

- 目前脚本**只支持 `model_name: Transolver`**（plain Transolver）；`Transolver_seg` /
  `Transolver_seg_v2` / `Transolver_seg_ser` 等变体尚未支持。
- `Physics_Attention_Irregular_Mesh` 里同一个 `self.softmax` 模块在前向会被调用两次
  （slice weights 和 slice attention），脚本通过 hook `in_project_slice` 再复算 softmax
  来避免抓到错误的张量。
- 随机初始化的 checkpoint 也会跑通，但 64 个切片权重几乎均匀（≈1/64），图上看起来
  几乎同色；需用训练好的 checkpoint 才会出现参考图那样「每张切片局部红、其余蓝」的结构。
- 显存不够时可加 `--device cpu`（速度较慢）。
