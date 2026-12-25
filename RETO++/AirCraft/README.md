# AirCraft —— 飞机表面气动场代理模型训练（RETO++）

本目录是 `RETO++/DrivAerML` 的飞机数据版本，代码与模型结构保持一致，仅把
数据集换成 Transolver_plus 的飞机表面 CFD 数据。

## 任务

只保留 **surface_pressure** 任务：

```text
输入:  (B, N, 3)  飞机表面坐标（归一化后 × coordinate_scale）
输出:  (B, N, 1)  表面压力系数 Cp（z-score 标准化）
```

## 数据

- 原始数据：`/Users/zhangbojun/ML_Turbulent/preprocess/aircraft_dataset`（30 个构型 × 5 个工况 = 150 个样本）。
- 处理后的 PKL：`/Users/zhangbojun/ML_Turbulent/preprocess/aircraft_dataset/aircraft_N10k_surface_scale`。

前处理：

```bash
cd /Users/zhangbojun/ML_Turbulent/RETO++/AirCraft
python process_data.py
```

生成 `x_surface`(N,3)、`y_spressure`(N,1)（目标 = Cp）与 `normalization_scalars.pkl`。

## 训练

```bash
cd /Users/zhangbojun/ML_Turbulent/RETO++/AirCraft
python main.py --config config_RETO_surface_pressure.yml
```

可用模型（均有 `config_<model>_surface_pressure.yml`）：

```text
Transolver
LinearNO
CANO
RETO
RETO_plus
RETO_plus_v2
SATO
```

训练协议可选：`adam_onecycle`、`adam_step`、`adamw_onecycle`、
`adamw_cosine_warmup`、`adamw_plateau`、`adamw_step`（见各 config 中
`training.training_protocol`）。

## 训练结果

（待训练后填写各模型的 surface_pressure 相对 L2 / R²。）
