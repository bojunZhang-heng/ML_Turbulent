# RETO++ 物理场任务配置

每个数据集目录为每个正式训练模型提供独立任务 YAML，命名规则为：

```text
config_<模型名>_<任务名>.yml
```

任务名与维度：

| 任务 | 输入 | 输出 | `space_dim` | `out_dim` |
|---|---|---|---:|---:|
| `surface_pressure` | 汽车表面坐标 | 表面压力 | 3 | 1 |
| `volume_velocity` | 体场坐标 | 三分量速度 | 3 | 3 |
| `surface_wss` | 汽车表面坐标 | 三分量壁面剪切应力 | 3 | 3 |
| `pressure` | DrivAerNet 表面坐标 | 表面压力 | 3 | 1 |

## 数据集支持范围

| 数据集 | 已配置模型 | 压力 | 速度 | WSS | 配置数 |
|---|---|---:|---:|---:|---:|
| DrivAerStar | Transolver、LinearNO、CANO、RETO_plus、RETO_plus_v2、RETO、SATO | 是 | 是 | 是 | 21 |
| DrivAerML | Transolver、LinearNO、CANO、RETO_plus、RETO_plus_v2、RETO、LinearNO_se、SATO | 是 | 是 | 是 | 24 |
| DrivAerNet | Transolver、LinearNO、CANO、RETO_plus、RETO_plus_v2、RETO、SATO | 是 | 否 | 否 | 7 |
| ShapeNet | Transolver、LinearNO、CANO、RETO_plus、RETO_plus_v2、RETO | 是 | 是 | 否 | 12 |

DrivAerNet 当前 PKL 和 DataLoader 只有表面压力，因此没有生成速度和 WSS 配置。ShapeNet 的 MLCFD v2 PKL 有表面压力和体场速度，但没有 WSS。

总计生成 64 份任务配置。这里的“已配置模型”指各数据集当前同时具备基础 YAML、并由 `main.py` 正式支持的训练模型；生成器会保留各模型基础 YAML 中的专属超参数。

## 使用方式

例如训练 DrivAerML 的 RETO_plus_v2 速度场：

```bash
cd ~/ML_Turbulent/RETO++/DrivAerML
python main.py --config config_RETO_plus_v2_volume_velocity.yml
```

训练 DrivAerStar 的 CANO 壁面剪切应力：

```bash
cd ~/ML_Turbulent/RETO++/DrivAerStar
python main.py --config config_CANO_surface_wss.yml
```

训练 ShapeNet 的 LinearNO 表面压力：

```bash
cd ~/ML_Turbulent/RETO++/ShapeNet
python main.py --config config_LinearNO_surface_pressure.yml
```

## 重新生成

任务配置由各模型已有的 `config_<模型>.yml` 复制模型专属超参数后生成。基础配置变化后，可在仓库根目录重新运行：

```bash
python RETO++/generate_task_configs.py
```

脚本只修改任务派生配置，不修改基础配置。
