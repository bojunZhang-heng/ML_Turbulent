# `plots/raincloud.py`

## 作用

绘制 CANO 论文风格的逐案例 relative L2 分布图，将三种统计表达叠加：

- 左半 violin：概率密度；
- 中间 boxplot：中位数和四分位范围；
- 右侧 jitter scatter：每个真实测试案例。

## `plot_error_raincloud(values_by_model, output, seed=42)`

输入格式：

```python
{
    "Transolver": [0.08, 0.09, 0.07],
    "LinearNO": [0.07, 0.08, 0.06],
}
```

`seed` 只控制散点水平方向的视觉抖动，不改变指标。

## 输出

PNG，默认由主程序保存为：

```text
figures/error_raincloud.png
```

## 论文修图参数

具体绘图文件是 `postprocess/plots/raincloud.py`。文件顶部的
`PAPER FIGURE TUNING` 标记区集中保存论文排版参数，默认字体为
`Times New Roman`。可以直接调整字号、画布尺寸、小提琴宽度、箱线图线宽、
散点尺寸、模型名称旋转角度、网格透明度和输出 DPI。

字体设置通过 `plt.rc_context()` 仅作用于雨云图，不会改变其他图。

## 边界处理

单案例或所有误差完全相同时，代码添加极小的仅绘图扰动，防止 violin 核密度估计失败；原始数据和 box/scatter 数值不变。
