# ShapeNet（MLCFD）单一表面尺度归一化（normalize_ShapeNet.py）

脚本：

```text
preprocess/normalize_ShapeNet.py
```

把 ShapeNet-Car（MLCFD）的**汽车表面场**与**外流场体场**重新归一化到**同一套、由汽车表面坐标
统计得到的单一 min-max 尺度**。

## 1. 归一化规则

输入坐标采用单一 min-max。这套 min-max 只由**汽车表面坐标**统计得到，表面场与体场共用：

```text
x_surface = (x_surface_physical - surface_min) / surface_range     # 落在 [0, 1]
x_volume  = (x_volume_physical  - surface_min) / surface_range     # 可超出 [0, 1]
```

汽车表面落在 `[0, 1]`；外流场体场坐标超出 `[0, 1]` 时脚本**不会裁剪**。

七维组合输入 `input`（`[x, y, z, sdf, nx, ny, nz]`）中的 XYZ 列会被一致地更新；SDF 与单位法向量
保持不变。物理量保持原有 mean-std 归一化不变：

```text
y_spressure  表面压力（mean-std）
y_velocity   体场速度（逐分量 mean-std）
```

> 与旧版 `process_mlcfd_split.py` 的区别：旧版对面场、体场各自统计一套 min-max；本脚本改为
> 面场、体场共用**一套**表面尺度 min-max。

## 2. 输入

```text
--input-dir  已归一化的 ShapeNet/MLCFD pkl 目录
```

兼容两种源格式：

- `mlcfd-shapenet-car-v2`：单一组合 `input`/`output` + `surface_mask`；
- `mlcfd-split-fields-v3`：显式的 `x_surface`/`x_volume` 字段。

目录需包含数字编号 PKL 与 `normalization_scalars.pkl`。

## 3. 运行

### 本地测试（冒烟）

```bash
cd ~/ML_Turbulent

/opt/anaconda3/envs/pgd-no/bin/python \
  preprocess/normalize_ShapeNet.py \
  --input-dir  preprocess/mlcfd_data/pkl_test_v2 \
  --output-dir /tmp/shapenet_surface_scale \
  --limit 3 \
  --overwrite
```

### 远端完整数据

```bash
python preprocess/normalize_ShapeNet.py \
  --input-dir  /data/.../mlcfd_data/pkl_data \
  --output-dir /data/.../mlcfd_data/pkl_data_surface_scale \
  --overwrite
```

## 4. 输出

每个样本生成一个 PKL，字段与源一致，但坐标改用单一表面尺度：

```python
{
    "schema_version": "shapenet-normalized-v4-surface-scale",
    "sample_index": 1,
    "sample_id": "...",
    "fold": "param0",
    "x_surface":    np.ndarray,  # (Ns, 3) float32，[0,1]
    "y_spressure":  np.ndarray,  # (Ns, 1) float32，不变
    "x_volume":     np.ndarray,  # (Nv, 3) float32，可超出 [0,1]
    "y_velocity":   np.ndarray,  # (Nv, 3) float32，不变
    "input":        np.ndarray,  # (N, 7) float32，XYZ 已更新
    "output":       np.ndarray,  # (N, 4) float32，不变
    "x":            np.ndarray,  # input 别名
    "y":            np.ndarray,  # output 别名
    "pos":          np.ndarray,  # (N, 3) float32，= input[:, :3]
    "surface_mask": np.ndarray,  # (N,) bool，表面节点为 True
    # mapping / source / normalization / metadata ...
}
```

七维输入顺序：`[x, y, z, sdf, normal_x, normal_y, normal_z]`；四维输出顺序：
`[velocity_x, velocity_y, velocity_z, pressure]`。

## 5. normalization_scalars.pkl

关键字段：

```text
surface_coords_min / max / range    单一 min-max（表面尺度）
volume_coords_min / max / range    与 surface_coords_* 完全相同
coords_min / max / range           兼容别名，与 surface_coords_* 相同
coordinate_scale_policy            surface_scale_for_surface_and_volume
volume_coordinates_may_exceed_unit_interval   True
y_spressure_mean / std
y_velocity_mean / std
output_mean / output_std           [velocity_x, velocity_y, velocity_z, pressure]
samples / num_samples
```

## 6. 反归一化

```python
x_surface_physical = x_surface * surface_coords_range + surface_coords_min
x_volume_physical  = x_volume  * surface_coords_range + surface_coords_min
pressure_physical  = y_spressure * y_spressure_std + y_spressure_mean
velocity_physical  = y_velocity * y_velocity_std + y_velocity_mean
```

表面与体场坐标必须用同一套 `surface_coords_*` 反归一化。
