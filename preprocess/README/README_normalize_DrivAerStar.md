# DrivAerStar 单一表面尺度归一化（normalize_DrivAerStar.py）

脚本：

```text
preprocess/normalize_DrivAerStar.py
```

把 DrivAerStar 的**汽车表面场**与**体场**重新归一化到**同一套、由汽车表面坐标统计得到的单一
min-max 尺度**。

## 1. 归一化规则

输入坐标采用单一 min-max。这套 min-max 只由**汽车表面坐标**统计得到，表面场与体场共用：

```text
x_surface = (x_surface_physical - surface_min) / surface_range     # 落在 [0, 1]
x_volume  = (x_volume_physical  - surface_min) / surface_range     # 可超出 [0, 1]
```

汽车表面落在 `[0, 1]`；风洞远场的体场坐标天然超出 `[0, 1]`，脚本**不会裁剪**。

物理量保持原有 mean-std 归一化不变：

```text
y_spressure  表面压力（mean-std）
y_wss        壁面剪切应力（逐分量 mean-std）
y_velocity   体场速度（逐分量 mean-std）
```

脚本是幂等的：如果输入已经是单一表面尺度，重新运行会得到相同的坐标。

## 2. 输入

```text
--input-dir  已归一化的 DrivAerStar pklFile 目录
```

该目录需包含数字编号 PKL（字段 `x_surface` / `y_spressure` / `y_wss` / `x_volume` /
`y_velocity`）以及 `normalization_scalars.pkl`。脚本兼容：

- 已使用 `surface_coords_*`（或旧版 `coords_*`）统计量的数据；
- 面场/体场分开统计的数据（会把二者重新统一到表面尺度）。

## 3. 运行

### 本地测试（冒烟）

```bash
cd ~/ML_Turbulent

/opt/anaconda3/envs/pgd-no/bin/python \
  preprocess/normalize_DrivAerStar.py \
  --input-dir  preprocess/DrivAerStar/case_E_pklFile_10test \
  --output-dir /tmp/drivaerstar_surface_scale \
  --limit 2 \
  --overwrite
```

### 远端完整数据

```bash
python preprocess/normalize_DrivAerStar.py \
  --input-dir  /data/.../DrivAerStar/case_E_pklFile \
  --output-dir /data/.../DrivAerStar/case_E_pklFile_surface_scale \
  --overwrite
```

## 4. 输出

每个样本生成一个 PKL，字段与输入一致，但 `x_surface`、`x_volume` 改用单一表面尺度：

```python
{
    "schema_version": "drivaerstar-normalized-v4-surface-scale",
    "sample_id": 121,
    "x_surface":   np.ndarray,  # (Ns, 3) float32，[0,1]
    "y_spressure": np.ndarray,  # (Ns, 1) float32，不变
    "y_wss":       np.ndarray,  # (Ns, 3) float32，不变
    "x_volume":    np.ndarray,  # (Nv, 3) float32，可超出 [0,1]
    "y_velocity":  np.ndarray,  # (Nv, 3) float32，不变
    # metadata / normalization / downsampling ...
}
```

## 5. normalization_scalars.pkl

关键字段：

```text
surface_coords_min / max / range    单一 min-max（表面尺度）
volume_coords_min / max / range    与 surface_coords_* 完全相同
coords_min / max / range           兼容别名，与 surface_coords_* 相同
coordinate_scale_policy            surface_scale_for_surface_and_volume
volume_coordinates_may_exceed_unit_interval   True
y_spressure_mean / std
y_wss_mean / std
y_velocity_mean / std
samples / num_samples
```

## 6. 反归一化

```python
x_surface_physical = x_surface * surface_coords_range + surface_coords_min
x_volume_physical  = x_volume  * surface_coords_range + surface_coords_min
pressure_physical  = y_spressure * y_spressure_std + y_spressure_mean
velocity_physical  = y_velocity * y_velocity_std + y_velocity_mean
wss_physical       = y_wss * y_wss_std + y_wss_mean
```

表面与体场坐标必须用同一套 `surface_coords_*` 反归一化。
