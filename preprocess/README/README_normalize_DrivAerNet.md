# DrivAerNet 统一表面尺度归一化（normalize_DrivAerNet.py）

脚本：

```text
preprocess/normalize_DrivAerNet.py
```

把 DrivAerNet **汽车表面场**（`DrivAerNet/`）与 **CFD 体场**（`DrivAerNet-CFD/`）作为一个数据集，
重新归一化到**同一套、由汽车表面坐标统计得到的单一 min-max 尺度**。

## 1. 归一化规则

输入坐标采用单一 min-max。这套 min-max 只由**汽车表面坐标**统计得到，表面场与体场共用：

```text
x_surface = (x_surface_physical - surface_min) / surface_range     # 落在 [0, 1]
x_volume  = (x_volume_physical  - surface_min) / surface_range     # 可超出 [0, 1]
```

其中

```text
surface_min   = 所有样本汽车表面坐标的逐轴最小值
surface_range = 所有样本汽车表面坐标的逐轴最大值 - surface_min
```

汽车表面落在 `[0, 1]`；风洞远场与尾流的体场坐标天然超出 `[0, 1]`，脚本**不会裁剪**。

物理量保持原有 mean-std 归一化不变：

```text
pressure / wss  表面场（mean-std，逐分量）
velocity        体场速度（mean-std，逐分量）
```

## 2. 为什么需要重新归一化

旧流程里 `process_DrivAerNet.py`（表面）与 `process_NetCFD.py`（体场）各自计算了一套坐标
min-max。同一物理位置上的表面点与体场单元可能被映射到不同的归一化坐标。本脚本把二者统一到
一套表面尺度 min-max，消除这种不一致。

## 3. 输入

两个目录，各自包含数字编号 PKL 和 `normalization_scalars.pkl`：

```text
--surface-dir  DrivAerNet/ 下的面场 pklFile 目录（字段：coor / normals / pressure 或 wss）
--volume-dir   DrivAerNet-CFD/ 下的体场目录（字段：x_volume / y_velocity）
```

脚本按数字编号匹配表面与体场样本；只存在于一侧的样本会被跳过并给出提示。

## 4. 运行

### 本地测试（单样本冒烟）

```bash
cd ~/ML_Turbulent

/opt/anaconda3/envs/pgd-no/bin/python \
  preprocess/normalize_DrivAerNet.py \
  --surface-dir preprocess/DrivAerNet/E_S_WWC_WMpklFile_10ktest \
  --volume-dir  preprocess/DrivAerNet-CFD/volume_velocity_pklFile_10k \
  --output-dir  /tmp/drivaernet_surface_scale \
  --overwrite
```

### 远端完整数据

把 `--surface-dir`、`--volume-dir` 指向对应完整目录即可：

```bash
python preprocess/normalize_DrivAerNet.py \
  --surface-dir /data/.../DrivAerNet/<variant>_pklFile \
  --volume-dir  /data/.../DrivAerNet-CFD/volume_velocity_pklFile \
  --output-dir  /data/.../DrivAerNet_surface_scale \
  --overwrite
```

`--limit N` 只处理前 N 个匹配样本；`--overwrite` 允许覆盖输出目录已有文件。

## 5. 输出

每个匹配样本生成一个统一 PKL：

```python
{
    "schema_version": "drivaernet-normalized-v4-surface-scale",
    "sample_id": 110,
    "coor":        np.ndarray,   # (Ns, 3) float32，表面坐标（单一 min-max）
    "x_surface":   np.ndarray,   # coor 的兼容别名
    "normals":     np.ndarray,   # (Ns, 3) float32，单位法向量（不变）
    "pressure":    np.ndarray,   # (Ns, 1) float32，表面压力（mean-std，不变）
    "y_spressure": np.ndarray,   # pressure 的兼容别名
    "x_volume":    np.ndarray,   # (Nv, 3) float32，体场坐标（同一套 min-max）
    "y_velocity":  np.ndarray,   # (Nv, 3) float32，体场速度（mean-std，不变）
    # 其余字段：downsample_indices / volume_downsample_indices / metadata / normalization ...
}
```

`coor[i]`、`normals[i]`、`pressure[i]` 对应同一个表面点；`x_volume[j]`、`y_velocity[j]` 对应同一个体场单元。

## 6. normalization_scalars.pkl

关键字段：

```text
surface_coords_min / max / range    单一 min-max（表面尺度）
volume_coords_min / max / range    与 surface_coords_* 完全相同
coords_min / max / range           兼容别名，与 surface_coords_* 相同
coordinate_scale_policy            surface_scale_for_surface_and_volume
volume_coordinates_may_exceed_unit_interval   True
pressure_mean / pressure_std        或 wss_mean / wss_std（表面物理量）
y_spressure_mean / y_spressure_std  表面压力（1 维）
y_velocity_mean / y_velocity_std    体场速度（3 维）
samples / num_samples
```

## 7. 反归一化

```python
x_surface_physical = x_surface * surface_coords_range + surface_coords_min
x_volume_physical  = x_volume  * surface_coords_range + surface_coords_min
pressure_physical  = pressure  * pressure_std  + pressure_mean
velocity_physical  = y_velocity * y_velocity_std + y_velocity_mean
```

表面与体场坐标必须用同一套 `surface_coords_*` 反归一化，不要使用不同的 min/max。
