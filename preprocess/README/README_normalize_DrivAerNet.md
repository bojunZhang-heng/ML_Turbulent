# DrivAerNet 统一表面尺度归一化（normalize_DrivAerNet.py）

脚本：

```text
preprocess/normalize_DrivAerNet.py
```

把 DrivAerNet **汽车表面场**（`DrivAerNet/`）与 **CFD 体场**（`DrivAerNet-CFD/`）作为同一个数据集，
重新归一化到**同一套、由汽车表面坐标统计得到的单一 min-max 尺度**。表面场与体场的文件**分开保存**，
但两套文件共用同一套 min-max。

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

## 3. 输入与输出

面场输入目录必需，体场输入目录可选（不提供时自动忽略体场，只做面场重新归一化）：

```text
--surface-dir  DrivAerNet/ 下的面场 pklFile 目录（字段：coor / normals / pressure 或 wss）  必需
--volume-dir   DrivAerNet-CFD/ 下的体场目录（字段：x_volume / y_velocity）                  可选
```

两个输出目录由用户自行指定：

```text
--surface-output-dir  重新归一化后的面场保存目录                                  必需
--volume-output-dir   重新归一化后的体场保存目录（提供 --volume-dir 时必需）       可选
```

表面与体场样本按各自目录独立处理，但共用由表面坐标统计出的同一套 min-max。

## 4. 运行

### 仅面场（无体场输入）

不传 `--volume-dir` 时，自动跳过体场，只对面场重新归一化：

```bash
cd ~/ML_Turbulent

/opt/anaconda3/envs/pgd-no/bin/python \
  preprocess/normalize_DrivAerNet.py \
  --surface-dir         preprocess/DrivAerNet/E_S_WWC_WMpklFile_10ktest \
  --surface-output-dir  /tmp/drivaernet_surface \
  --overwrite
```

### 面场 + 体场

```bash
/opt/anaconda3/envs/pgd-no/bin/python \
  preprocess/normalize_DrivAerNet.py \
  --surface-dir         preprocess/DrivAerNet/E_S_WWC_WMpklFile_10ktest \
  --volume-dir          preprocess/DrivAerNet-CFD/volume_velocity_pklFile_10k \
  --surface-output-dir  /tmp/drivaernet_surface \
  --volume-output-dir   /tmp/drivaernet_volume \
  --overwrite
```

### 远端完整数据

```bash
python preprocess/normalize_DrivAerNet.py \
  --surface-dir         /data/.../DrivAerNet/<variant>_pklFile \
  --volume-dir          /data/.../DrivAerNet-CFD/volume_velocity_pklFile \
  --surface-output-dir  /data/.../DrivAerNet_surface_scale \
  --volume-output-dir   /data/.../DrivAerNet_volume_scale \
  --overwrite
```

`--limit N` 只处理各目录前 N 个样本；`--overwrite` 允许覆盖输出目录已有文件。

## 5. 输出

面场始终写入 `--surface-output-dir`；体场仅在提供 `--volume-dir` 时写入
`--volume-output-dir`：

```text
--surface-output-dir/              # 表面场（coor / normals / pressure 或 wss）
│   ├── 110.pkl
│   ├── 111.pkl
│   └── normalization_scalars.pkl

--volume-output-dir/               # 体场（x_volume / y_velocity），仅体场模式
    ├── 109.pkl
    ├── 110.pkl
    └── normalization_scalars.pkl
```

### 表面 PKL（`--surface-output-dir` 下）

```python
{
    "schema_version": "drivaernet-normalized-v4-surface-scale",
    "coor":     np.ndarray,   # (Ns, 3) float32，表面坐标（单一 min-max，[0,1]）
    "normals":  np.ndarray,   # (Ns, 3) float32，单位法向量（不变）
    "pressure": np.ndarray,   # (Ns, 1) float32，表面压力（mean-std，不变）
    # 或 "wss": (Ns, C) float32（WSS 模式）
    # downsample_indices / downsampling / normalization ...
}
```

`coor[i]`、`normals[i]`、`pressure[i]` 对应同一个表面点。字段名与旧版 DrivAerNet 面场一致。

### 体场 PKL（`--volume-output-dir` 下）

```python
{
    "schema_version": "drivaernet-normalized-v4-surface-scale",
    "x_volume":   np.ndarray,   # (1, Nv, 3) float32，体场坐标（同一套 min-max，可超出 [0,1]）
    "y_velocity": np.ndarray,   # (1, Nv, 3) float32，体场速度（mean-std，不变）
    # volume_downsample_indices / downsampling / normalization ...
}
```

字段名与旧版 DrivAerNet-CFD 体场一致（首维为显式样本维）。

## 6. normalization_scalars.pkl

表面与体场两个子目录各有一份，二者坐标统计完全相同（同一套 min-max）：

```text
surface_coords_min / max / range    单一 min-max（表面尺度）
volume_coords_min / max / range    与 surface_coords_* 完全相同
coords_min / max / range           兼容别名，与 surface_coords_* 相同
coordinate_scale_policy            surface_scale_for_surface_and_volume
volume_coordinates_may_exceed_unit_interval   True
```

表面目录额外包含 `pressure_mean / pressure_std`（或 `wss_mean / wss_std`）；
体场目录额外包含 `y_velocity_mean / y_velocity_std`。

## 7. 反归一化

```python
x_surface_physical = coor       * surface_coords_range + surface_coords_min
x_volume_physical  = x_volume   * surface_coords_range + surface_coords_min
pressure_physical  = pressure   * pressure_std  + pressure_mean
velocity_physical  = y_velocity * y_velocity_std + y_velocity_mean
```

表面与体场坐标必须用同一套 `surface_coords_*` 反归一化，不要使用不同的 min/max。
