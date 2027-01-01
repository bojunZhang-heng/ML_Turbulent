# `plots/plot_cluster_matrix.py` 使用说明

## 作用

用于提取并可视化 **CANO 的 Clustering Matrix C（聚类分配矩阵）**，输出类似
参考图 (b) 的「每个 cluster 一幅空间分配图」网格（`cluster_num=64` 时为 8×8 小图）。

## 原理

CANO 每个 block 的 `ClusterAttention.forward` 里：

```python
q, k, v = self._project_qkv(x)                       # q: (B, heads, N, key_dim)
cluster_assignment = self._cluster_assignment(q)     # C: softmax(einsum(q, cluster_projection) / temperature)
# shape: (B, heads, N, cluster_num)
```

脚本注册 forward hook 到 `model.blocks[block].attn.to_q`，把其输出
`(B, N, heads*key_dim)` 重排成 `(B, heads, N, key_dim)`，再调用模型自己的
`_cluster_assignment(q)` 得到 `(B, heads, N, K)` 的聚类权重；然后按 `--head`
取单个 head，或（省略 `--head` 时）对全部 heads 求平均，最后调用
`plots/cluster_matrix.py::plot_cluster_matrix()` 画出网格图。

> 不改动任何训练/模型代码；所有计算都在 postprocess 里用 hook 完成。

## 运行方式

从 `DrivAerML/` 目录：

```bash
python postprocess/plots/plot_cluster_matrix.py \
  --config config_CANO_surface_pressure.yml \
  --checkpoint /path/to/best_model_CANO_*.pth \
  --data-path /data/zhangbojun/DrivAerML/DrivAerML_papaerScale_N10k \
  --device cuda \
  --block -1 \
  --output-dir postprocess_results/CANO
```

> 上面**没有 `--head`**，即对全部 heads 求平均（`--head None`）。

从 `postprocess/` 目录（`submit_cluster.sh` 就是这样调的）：

```bash
python ./plots/plot_cluster_matrix.py \
  --config ../config_CANO_surface_pressure.yml \
  --checkpoint ../experiment_DrivAerML_CANO_surface_pressure/best_model_CANO_*.pth \
  --data-path /data/zhangbojun/DrivAerML/DrivAerML_papaerScale_N10k \
  --device cuda \
  --block -1 \
  --output-dir postprocess_results/CANO
```

## 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--config` | 必填 | 训练 yml（如 `config_CANO_surface_pressure.yml`） |
| `--checkpoint` | 必填 | CANO 训练好的 `.pth` |
| `--data-path` | 用 yml 的 `data_path` | 覆盖数据路径（本地调试时指定本地数据） |
| `--device` | `auto` | `auto/cpu/cuda/mps` |
| `--case-id` | 测试集第一个 | 指定要画的测试样本 ID，例如 `406` |
| `--block` | `0` | 看第几个 CANO block；`-1` = **最后一个 block**，`3` = 第 4 个 |
| `--head` | `None`（平均） | 指定 attention head；**不写 `--head` = 对全部 heads 求平均**；`--head 0` = 第一个 head |
| `--output-dir` | `postprocess_results/cluster_matrix` | 输出目录（npz + png） |
| `--cmap` | `coolwarm` | 配色：可选 `seismic` / `bwr` / `jet` / `turbo` 等 |
| `--vmax-percentile` | 空（用全局 max） | 用某百分位作为色标上限，避免个别极大值拉低对比度 |

## 布局/外观参数（`plots/cluster_matrix.py` 顶部）

下面这些是**模块级常量**，在 `postprocess/plots/cluster_matrix.py` 文件顶部的
`# ===== 出图参数（按需修改）=====` 区块里直接改，改完重新跑即可：

| 常量 | 默认 | 说明 |
|---|---|---|
| `PANEL_INCHES` | `1.1` | 每个聚类小图的尺寸（英寸）；越大整张图越大 |
| `COL_GAP` | `0.02` | 列间距（`wspace`，占子图宽度的比例）；越小列越紧 |
| `ROW_GAP` | `-0.8` | 行间距（`hspace`，占子图高度的比例）；**负值让行更近**，越小行越紧 |
| `COLORBAR_WIDTH` | `0.025` | 共享 colorbar 宽度（占图比例）；**调大 = 更粗** |
| `COLORBAR_TICKS` | `5` | colorbar 刻度数量 |
| `CMAP` | `coolwarm` | 颜色映射（低=蓝，高=红）；文件顶部已用注释列出 `viridis` / `cividis` / `plasma` / `YlOrRd` / `Reds` / `Blues` / `turbo` 等备选，改用只需替换这一行 |
| `POINT_SIZE` | `1.0` | 散点大小 |
| `ELEVATION` / `AZIMUTH` | `18` / `125` | 3D 视角 |
| `OUTPUT_DPI` | `300` | 输出分辨率 |
| `SHOW_INDEX` | `False` | 是否在每幅小图右上角显示聚类编号 |

> 布局默认值与当前 `slice_matrix.py` 保持一致，方便两张参考图 (b)/(c) 并排对比。

## 典型设置

- **复现参考图 (b)**：用 `--block -1 --head 0`（最后一层、第一个 head）。CANO 论文
  写的是 “latent assignment matrices extracted from the final layer of the first
  attention head”。
- **看 head 平均效果**：保留 `--block -1`，**去掉 `--head`**（默认 `None` → `weights_all.mean(dim=0)`）。
- **看不同层的分配**：可分别跑 `--block 0`、`--block 3`、`--block -1` 对比。
- **颜色对比不明显**：可以用 `--vmax-percentile 99`，或换 `--cmap seismic`。

## 输出文件

- `cluster_matrix_<model>_block<block>_<case_id>.npz`
  - `coords`: `(N, 3)` 点云坐标
  - `weights`: `(N, K)` 每个聚类对该点的分配权重（已按 `--head` 处理）
- `cluster_matrix_<model>_block<block>_<case_id>.png`
  - 8×8（`ceil(sqrt(K))`）空间分配图网格 + 右侧共享 colorbar

## 批处理提交

`postprocess/submit_cluster.sh` 已按 `submit_test.sh` / `submit_slice.sh` 的模板写好：

```bash
bash postprocess/submit_cluster.sh
# 或
cd postprocess && bash submit_cluster.sh
```

**运行前先打开脚本，把 `--checkpoint` 改成服务器上实际的 CANO checkpoint 路径**
（当前是带 `XXXXXXXX_XXXX` 的占位名）；`CONFIG` / `DATA_PATH` / `BLOCK` 等如需调整也在这里改。
日志保存在 `postprocess/logs/CANO_DrivAerML_cluster_<timestamp>.log`，输出在
`postprocess/postprocess_results/CANO/`。

## 注意

- 目前脚本**只支持 `model_name: CANO`**；`RETO` / `RETO_plus` / `RETO_plus_v2` 虽然也含
  `ClusterAttention`，但脚本按其自身结构（`blocks[].attn`）写的，未对其他模型验证。
- 抓取点是 `to_q` 的输出，而不是 `attn.forward` 的返回值——因为前向只返回
  `to_out(...)` 的最终输出，聚类分配 `C` 是中间量，必须从 `q` 复算。
- 随机初始化的 checkpoint 也会跑通，但 64 个聚类权重几乎均匀（≈1/64），图上看起来
  几乎同色；需用训练好的 checkpoint 才会出现参考图那样「每张聚类局部红、其余蓝」的结构。
- 显存不够时可加 `--device cpu`（速度较慢）。
