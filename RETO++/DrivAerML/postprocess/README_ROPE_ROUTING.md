# `plots/plot_rope_routing.py` 使用说明

## 作用

用于可视化 **RETO_plus_v2 中 RoPE 的作用**。RoPE 不进入聚类分配矩阵 C，而是
作用在「簇查询 → 节点 K/V」的 cross-attention 上。本脚本输出两张图：

1. **路由图** `_routing_rope.png`：RoPE 之后的 cross-attention 权重
   `A_rope`（每个 cluster 对 N 个节点的注意力空间分布）。
2. **消融差值图** `_routing_diff.png`：`ΔA = A_rope − A_no_rope`，直接展示
   RoPE 让注意力发生了怎样的变化（正=被 RoPE 增强，负=被 RoPE 削弱）。

## 原理

RETO_plus_v2 继承 `models/RETO_plus.py` 的 `RETOPlusAttention`：

```python
q, k, v = self._project_qkv(x)
assignment = self._cluster_assignment(q)                      # C：无 RoPE
q_rope = apply_rotary_embedding(q, position_cosine, position_sine)   # RoPE 只从这里开始
k_rope = apply_rotary_embedding(k, position_cosine, position_sine)
cluster_queries = self._aggregate_cluster_queries(assignment, q_rope)
A_rope = softmax(cluster_queries @ k_rope^T * scale)          # (B, heads, G, N)
```

脚本注册 forward hook 到 `model.blocks[block].attn`，捕获其输入 `(x, position_cosine,
position_sine)`，再用模型自己的 `_project_qkv` / `_cluster_assignment` /
`_aggregate_cluster_queries` 和 `models.RETO_plus.apply_rotary_embedding` 复算：

```text
A_rope    = softmax( aggregate(assignment, q_rope) @ k_rope^T * scale )
A_no_rope = softmax( aggregate(assignment, q)      @ k^T      * scale )
ΔA        = A_rope − A_no_rope
```

> 不改动任何训练/模型代码；所有计算都在 postprocess 里用 hook 完成。

## 运行方式

从 `DrivAerML/` 目录：

```bash
python postprocess/plots/plot_rope_routing.py \
  --config config_RETO_plus_v2_surface_pressure.yml \
  --checkpoint /path/to/best_model_RETO_plus_v2_*.pth \
  --data-path /data/zhangbojun/DrivAerML/DrivAerML_papaerScale_N10k \
  --device cuda \
  --block -1 \
  --output-dir postprocess_results/rope_routing
```

> 上面**没有 `--head`**，即对全部 heads 求平均（`--head None`）。

从 `postprocess/` 目录（`submit_rope_routing.sh` 就是这样调的）：

```bash
python ./plots/plot_rope_routing.py \
  --config ../config_RETO_plus_v2_surface_pressure.yml \
  --checkpoint ../experiment_DrivAerML_RETO_plus_v2_surface_pressure/best_model_RETO_plus_v2_*.pth \
  --data-path /data/zhangbojun/DrivAerML/DrivAerML_papaerScale_N10k \
  --device cuda \
  --block -1 \
  --output-dir postprocess_results/rope_routing
```

## 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--config` | 必填 | 训练 yml（如 `config_RETO_plus_v2_surface_pressure.yml`） |
| `--checkpoint` | 必填 | RETO_plus_v2 训练好的 `.pth` |
| `--data-path` | 用 yml 的 `data_path` | 覆盖数据路径（本地调试时指定本地数据） |
| `--device` | `auto` | `auto/cpu/cuda/mps` |
| `--case-id` | 测试集第一个 | 指定要画的测试样本 ID，例如 `406` |
| `--block` | `0` | 看第几个 RETO_plus_v2 block；`-1` = **最后一个 block** |
| `--head` | `None`（平均） | 指定 attention head；**不写 `--head` = 对全部 heads 求平均**；`--head 0` = 第一个 head |
| `--output-dir` | `postprocess_results/rope_routing` | 输出目录（npz + png） |
| `--cmap` | 用 `rope_routing.py` 的 `CMAP` | 覆盖路由图配色 |
| `--diff-cmap` | 用 `rope_routing.py` 的 `DIFF_CMAP` | 覆盖差值图配色（默认发散色） |
| `--vmax` | 空（用全局 max） | **绝对** vmax；与 CANO 并排对比时传同一个值，色标才一致 |
| `--vmax-percentile` | 空（用全局 max） | 路由图色标上限用某百分位；注意力值普遍很小，`99` 常能让结构更明显 |

## 布局/外观参数（`plots/rope_routing.py` 顶部）

在 `postprocess/plots/rope_routing.py` 文件顶部的 `# ===== 出图参数 =====` 区块里改：

| 常量 | 默认 | 说明 |
|---|---|---|
| `CMAP` | `viridis` | 路由图配色（非负量，顺序色） |
| `DIFF_CMAP` | `coolwarm` | 差值图配色（有正负，发散色） |
| `PANEL_INCHES` | `1.1` | 每个聚类小图尺寸（英寸） |
| `COL_GAP` | `0.02` | 列间距（`wspace`） |
| `ROW_GAP` | `-0.8` | 行间距（`hspace`；负值让行更近） |
| `COLORBAR_WIDTH` | `0.025` | 共享 colorbar 宽度（调大=更粗） |
| `COLORBAR_TICKS` | `5` | colorbar 刻度数量 |
| `POINT_SIZE` | `1.0` | 散点大小 |
| `ELEVATION` / `AZIMUTH` | `18` / `125` | 3D 视角 |
| `OUTPUT_DPI` | `300` | 输出分辨率 |
| `SHOW_INDEX` | `False` | 是否在每幅小图右上角显示聚类编号 |

文件顶部注释里还列了 `cividis` / `plasma` / `inferno` / `YlOrRd` / `Reds` /
`coolwarm` / `seismic` / `bwr` / `RdBu_r` / `PiYG` 等备选。

## 输出文件

- `rope_routing_RETO_plus_v2_block<block>_<case_id>.npz`
  - `coords`: `(N, 3)` 点云坐标
  - `routing_rope`: `(N, G)` 有 RoPE 的 cross-attention 权重
  - `routing_no_rope`: `(N, G)` 无 RoPE 的 cross-attention 权重（消融基线）
  - `routing_diff`: `(N, G)` = `routing_rope − routing_no_rope`
- `..._routing_rope.png`：RoPE 路由图（8×8 或 6×6 网格 + 共享 colorbar）
- `..._routing_diff.png`：RoPE 消融差值图（发散色，对称色标）

## 批处理提交

`postprocess/submit_rope_routing.sh` 已按 `submit_test.sh` / `submit_cluster.sh`
的模板写好：

```bash
bash postprocess/submit_rope_routing.sh
# 或
cd postprocess && bash submit_rope_routing.sh
```

**运行前先打开脚本，把 `--checkpoint` 改成服务器上实际的 RETO_plus_v2 checkpoint
路径**（当前是带 `XXXXXXXX_XXXX` 的占位名）。日志保存在
`postprocess/logs/RETO_plus_v2_DrivAerML_rope_<timestamp>.log`，输出在
`postprocess/postprocess_results/rope_routing/`。

## 注意

- 目前脚本**只支持 `model_name: RETO_plus_v2`**。
- 抓取点是 `attn` 的 forward hook（捕获 `x` / `position_cosine` / `position_sine`），
  因为 RoPE 的正余弦因子是作为 forward 参数传入的，中间量只能复算。
- `routing_rope` / `routing_no_rope` 每一列（每个 cluster）在节点维度求和≈1，
  这是 cross-attention 的 softmax 归一化保证，可作为正确性自检。
- 随机初始化的 checkpoint 也会产生非零 `ΔA`（因为 RoPE 相位依赖坐标，与权重是否
  训练无关），但只有训练好的 checkpoint 才体现「学到的」几何路由。
- 显存不够时可加 `--device cpu`（速度较慢）。
