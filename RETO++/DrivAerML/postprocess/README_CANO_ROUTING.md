# `plots/plot_cano_routing.py` 使用说明

## 作用

用于提取并可视化 **CANO 的 cross-attention 路由**（簇查询 → 节点），作为
**CANO vs RETO++ 整体模型对比**里的「CANO 面板」。CANO 没有 RoPE，所以它天然是
「无 RoPE」的参照。

对比关系：

```text
CANO    : A_cano = softmax( clustered_q       @ k^T      * scale )   # 无 RoPE
RETO++  : A_rope = softmax( aggregate(C,q_rope) @ k_rope^T * scale ) # 有 RoPE
```

两张图都用 `plots/rope_routing.py::plot_routing_map()` 画出，配色/布局一致，可并排。

> 注意：这是**整体模型对比**（CANO 的 MLP 编码 vs RETO++ 的 sin/cos 编码 + RoPE）。
> 它不能单独归因 RoPE——单独的 RoPE 消融在 `plot_rope_routing.py` 里（`_routing_diff`）。

## 原理

CANO 的 `ClusterAttention.forward`：

```python
q, k, v = self._project_qkv(x)
cluster_assignment, clustered_q = self._cluster_queries(q)      # C 与内容质心
cluster_features = self._cross_attention(clustered_q, k, v)     # A = softmax(clustered_q @ k^T * scale)
```

脚本注册 forward hook 到 `model.blocks[block].attn`，捕获输入 `x`，再用模型自己的
`_project_qkv` / `_cluster_assignment` / `_aggregate_cluster_queries` 复算
`clustered_q`，最后算 `A_cano = softmax(clustered_q @ k^T * scale)`，形状
`(B, heads, K, N)`（K=cluster 数，N=节点数）。

> 不改动任何训练/模型代码；所有计算都在 postprocess 里用 hook 完成。

## 运行方式

从 `DrivAerML/` 目录：

```bash
python postprocess/plots/plot_cano_routing.py \
  --config config_CANO_surface_pressure.yml \
  --checkpoint /path/to/best_model_CANO_*.pth \
  --data-path /data/zhangbojun/DrivAerML/DrivAerML_papaerScale_N10k \
  --device cuda \
  --block -1 \
  --output-dir postprocess_results/cano_routing
```

从 `postprocess/` 目录（`submit_cano_routing.sh` 就是这样调的）：

```bash
python ./plots/plot_cano_routing.py \
  --config ../config_CANO_surface_pressure.yml \
  --checkpoint ../experiment_DrivAerML_CANO_surface_pressure/best_model_CANO_*.pth \
  --data-path /data/zhangbojun/DrivAerML/DrivAerML_papaerScale_N10k \
  --device cuda \
  --block -1 \
  --output-dir postprocess_results/cano_routing
```

## 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--config` | 必填 | 训练 yml（如 `config_CANO_surface_pressure.yml`） |
| `--checkpoint` | 必填 | CANO 训练好的 `.pth` |
| `--data-path` | 用 yml 的 `data_path` | 覆盖数据路径（本地调试时指定本地数据） |
| `--device` | `auto` | `auto/cpu/cuda/mps` |
| `--case-id` | 测试集第一个 | 指定要画的测试样本 ID，例如 `406` |
| `--block` | `0` | 看第几个 CANO block；`-1` = **最后一个 block** |
| `--head` | `None`（平均） | 指定 attention head；**不写 `--head` = 对全部 heads 求平均**；`--head 0` = 第一个 head |
| `--output-dir` | `postprocess_results/cano_routing` | 输出目录（npz + png） |
| `--cmap` | 用 `rope_routing.py` 的 `CMAP` | 覆盖路由图配色 |
| `--vmax` | 空（用全局 max） | **绝对** vmax；跨模型对比时给 CANO 和 RETO++ 传同一个值，色标才一致 |
| `--vmax-percentile` | 空 | 用本矩阵某百分位作为 vmax（各自归一化，跨模型不可直接比） |

## 与 RETO++ 的并排对比

RETO++ 那边用 `plot_rope_routing.py`，同样支持 `--vmax` / `--cmap`。**公平对比时，
两个脚本用相同的 `--block`、`--head`、`--case-id`，并传相同的 `--vmax`**：

```bash
# RETO++ 路由图（有 RoPE）
python ./plots/plot_rope_routing.py \
  --config ../config_RETO_plus_v2_surface_pressure.yml \
  --checkpoint ../experiment_DrivAerML_RETO_plus_v2_surface_pressure/best_model_*.pth \
  --data-path /data/zhangbojun/DrivAerML/DrivAerML_papaerScale_N10k \
  --block -1 --vmax 0.0005 --output-dir postprocess_results/rope_routing

# CANO 路由图（无 RoPE）
python ./plots/plot_cano_routing.py \
  --config ../config_CANO_surface_pressure.yml \
  --checkpoint ../experiment_DrivAerML_CANO_surface_pressure/best_model_*.pth \
  --data-path /data/zhangbojun/DrivAerML/DrivAerML_papaerScale_N10k \
  --block -1 --vmax 0.0005 --output-dir postprocess_results/cano_routing
```

> 一个经验值：cross-attention 权重是 softmax 归一化的（每簇在节点上求和=1，N≈1e4），
> 所以典型值在 1e-4 量级。可以先让 `--vmax` 留空各自跑一次，看各自 `max` 打印值，
> 再取两者较大者作为共享 `--vmax`。

### 一键对比脚本

`postprocess/submit_routing_compare.sh` 一条命令同时跑上面两个脚本，并把
`--block` / `--head` / `--case-id` / `--vmax` 集中成顶部变量，输出到
`postprocess_results/routing_compare/{cano,reto}`：

```bash
cd postprocess && bash submit_routing_compare.sh
```

运行前把脚本里的 `CHECKPOINT_CANO` / `CHECKPOINT_RETO` 改成实际路径；填 `VMAX`
即可让两张图共用同一色标。

## 布局/外观参数（`plots/rope_routing.py` 顶部）

CANO 与 RETO++ 共用同一出图函数 `plot_routing_map`，布局参数在
`postprocess/plots/rope_routing.py` 顶部改：`CMAP`、`PANEL_INCHES`、`COL_GAP`、
`ROW_GAP`、`COLORBAR_WIDTH`、`COLORBAR_TICKS`、`POINT_SIZE`、`ELEVATION`、
`AZIMUTH`、`OUTPUT_DPI`、`SHOW_INDEX` 等。

## 输出文件

- `cano_routing_CANO_block<block>_<case_id>.npz`
  - `coords`: `(N, 3)` 点云坐标
  - `routing_cano`: `(N, K)` CANO 的 cross-attention 权重（每簇对节点的注意力）
- `cano_routing_CANO_block<block>_<case_id>_routing_cano.png`
  - 每簇一幅空间分布图网格 + 共享 colorbar

## 批处理提交

`postprocess/submit_cano_routing.sh` 已按模板写好：

```bash
bash postprocess/submit_cano_routing.sh
# 或
cd postprocess && bash submit_cano_routing.sh
```

**运行前先打开脚本，把 `--checkpoint` 改成服务器上实际的 CANO checkpoint 路径**
（当前是带 `XXXXXXXX_XXXX` 的占位名）。日志在
`postprocess/logs/CANO_DrivAerML_routing_<timestamp>.log`，输出在
`postprocess/postprocess_results/cano_routing/`。

## 注意

- 目前脚本**只支持 `model_name: CANO`**。
- `routing_cano` 每一列（每个 cluster）在节点维度求和≈1（softmax 归一化保证）。
- 随机初始化的 checkpoint 也会跑通；只有训练好的 checkpoint 才体现「学到的」路由。
- 显存不够时可加 `--device cpu`（速度较慢）。
