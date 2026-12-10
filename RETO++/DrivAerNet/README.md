# -----------------------------------------------------------------------
# Author: Bojun Zhang
# Date  : 2026-10-29 15:59:05
# File  : READEME
# -----------------------------------------------------------------------


# 模型记录
## DrivAerNet

## 体场速度预测

`preprocess/process_NetCFD.py` 生成的样本采用：

```text
x_volume: 归一化体场坐标，PKL 中形状 (1, N, 3)
y_velocity: 归一化速度，PKL 中形状 (1, N, 3)
```

训练目录支持任务名 `volume_velocity`。对应 YAML 必须显式配置 `out_dim: 3`；`main.py` 只负责校验，不会自动覆盖 YAML。可用配置：

```text
config_LinearNO_volume_velocity.yml
config_Transolver_volume_velocity.yml
config_CANO_volume_velocity.yml
config_RETO_plus_volume_velocity.yml
config_RETO_plus_v2_volume_velocity.yml
config_RETO_volume_velocity.yml
config_SATO_volume_velocity.yml
```

运行示例：

```bash
cd ~/ML_Turbulent/RETO++/DrivAerNet
python main.py --config config_RETO_plus_volume_velocity.yml
```

根据服务器上的实际位置修改配置中的 `data.data_path`。验证与测试阶段会先反归一化到物理速度，再报告总体相对 L2 误差以及 `u/v/w` 三个速度分量的相对误差。

### 快速测试 800组
222528 1205-1715 adamw_step 1000倍   效果更好
222687 1205-1716 adamw_step 1倍

### "cuda 1"  1209-1017 组
velocity RETO++

### "cuda 1"  1207-1017 组
278072 Transolver

### "cuda 4"  1202-1556 800组
83818 RETO

### "cuda 3"  1209-1612 pressure 1600组
354689 RETO 

### "cuda 5"  1205 pressure 800组
214817
214818
214819
214820
214821

### "cuda 5"  1205 pressure 1600组
215504
215505
215506
215507
215508

### "cuda 5"  1205 pressure 2400组
216189
216190
216191
216192
216193


### 8种车型-800组-10k-pressure
#### RETO_plus_v2
0.177    best_model_RETO_plus_v2_pressure_20261105_0910.pth
0.176    best_model_RETO_plus_v2_pressure_20261106_0951.pth 
0.181    best_model_RETO_plus_v2_pressure_20261106_0953.pth

#### CANO
0.178    best_model_CANO_pressure_20261029_1231.pth

#### RETO++
0.175    best_model_RETO_plus_pressure_20261029_1231.pth

#### Transolver
0.180    best_model_Transolver_pressure_20261029_1231.pth


### 8种车型-1600组-10k-pressure
#### RETO_plus
0.176748 best_model_RETO_plus_pressure_20261109_1348.pth

#### RETO_plus_v2
0.164616 best_model_RETO_plus_v2_pressure_20261109_1345.pth
0.164769 best_model_RETO_plus_v2_pressure_20261109_1348.pth

#### Transolver
0.167438 best_model_Transolver_pressure_20261107_1036.pth
0.167230 best_model_Transolver_pressure_20261109_1345.pth

#### CANO
0.172074 best_model_CANO_pressure_20261107_1036.pth
0.170248 best_model_CANO_pressure_20261109_1345.pth
0.172148 best_model_CANO_pressure_20261109_1348.pth


### 8种车型-全车-pressure
#### PID
2223406 RETO_plus   RETO_plus_DrivAerNet_2026_1029_1557
2114390 Transolver  Transolver_DrivAerNet_2026_1030_1249
2352559 CANO        CANO_DrivAerNet_2026_1101_1047
