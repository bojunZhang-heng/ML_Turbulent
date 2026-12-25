# `inference.py`

## 作用

执行一个模型的一次完整测试：重建 DataLoader、加载模型、推理、反归一化、累计指标、测量效率并返回绘图所需案例。

## 核心对象

### `OUTPUT_COMPONENTS`

规定任务输出维度：surface_pressure（压力）为 1。

### `select_device(name)`

支持 `auto`、`cpu`、`cuda`、`mps`。`auto` 的优先级为 CUDA、MPS、CPU。

### `synchronize(device)`

CUDA/MPS 异步执行会导致直接计时不准确，因此推理计时前后同步设备。

### `_sample_scalars(all_scalars, sim_id)`

单数据集直接返回统一统计量；多车型数据从 `by_vehicle` 中选择当前车型的归一化参数。

### `_component_names(task, count)`

为输出分量生成可读名称（标量压力输出使用 `pressure`）。

### `evaluate_run(...)`

主要流程：

1. 根据 YAML 重建测试 ID；
2. 创建 `batch_size=1` 的测试 DataLoader；
3. 按训练协议缩放模型输入坐标，构建模型并严格加载 checkpoint；
4. 配置 AMP，CUDA 下重置峰值显存；
5. 首批执行 warm-up；
6. 统一调用 `forward_model()`，必要时生成 SATO serialization order；
7. 将预测和目标从 mean-std 恢复到物理单位；
8. 计算全局、逐分量、逐案例、矢量方向与 bootstrap 指标；
9. 统计参数量、耗时、吞吐率和 CUDA 峰值显存；
10. 返回 summary、逐案例 rows 和一个场可视化案例。

AirCraft 当前训练协议在模型前向之前将归一化坐标放大 `1000` 倍。后处理默认执行相同操作，并在模型结果中记录 `input_coordinate_scale`。旧 checkpoint 如果是在未放大的坐标上训练，可在对应 YAML 中设置 `coordinate_scale: 1.0`。

坐标用途被明确分为三类：模型主输入使用放大后的坐标；SATO 的空间序列化始终使用未放大的 `[0, 1]` 归一化坐标，以避免 Morton/Hilbert 编码超过 16 位深度；相对位置分支继续使用物理 `raw_coords`。`coordinate_scale` 只改变第一类坐标。

运行时还会打印模型、任务、checkpoint、数据源、设备、AMP、参数量、测试 case ID，以及每个案例的全部指标。逐案例打印可由主程序的 `--no-print-per-case` 关闭。

## 返回值

```python
summary, case_rows, selected_case
```

`selected_case` 包含物理坐标、真实场和预测场。使用 `--save-predictions` 时还会保存每个案例的压缩 NPZ。

## 指标尺度

`normalized_mse` 仅用于训练尺度诊断；正式场指标全部使用 `denormalize_field()` 后的物理值。
