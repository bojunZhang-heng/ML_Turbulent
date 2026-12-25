# Plasticity —— RETO++ 训练目录

本目录是 `RETO++/AirCraft` 的 Plasticity 数据版本，代码与模型结构保持一致。

## 任务

```text
输入:  (B, N, 3) 坐标 + 几何载荷
输出:  (B, N, 4) 变形场
```

`s['desc']`

## 数据

- 原始数据：`/Users/zhangbojun/ML_Turbulent/preprocess/Plasticity/plasticity`
- 处理后的 PKL：`/Users/zhangbojun/ML_Turbulent/preprocess/Plasticity/plasticity_processed`

前处理：

```bash
cd /Users/zhangbojun/ML_Turbulent/RETO++/Plasticity
python process_data.py
```

## 训练

```bash
cd /Users/zhangbojun/ML_Turbulent/RETO++/Plasticity
python main.py --config config_RETO.yml
```

可用模型（`config_<model>.yml`）：Transolver、LinearNO、CANO、RETO。
训练协议可选：`adam_onecycle`、`adam_step`、`adamw_onecycle`、
`adamw_cosine_warmup`、`adamw_plateau`、`adamw_step`。

## 训练结果

（待训练后填写各模型的相对 L2 / R²。）
