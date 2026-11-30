# `plots/efficiency_bubble.py`

## 作用

绘制 Transolver 论文风格的计算效率气泡图。

## `plot_efficiency_bubble(summaries, output)`

从每个模型 summary 读取：

```text
x 轴：milliseconds_per_case
y 轴：parameter_count（以百万参数为单位）
气泡面积：peak_cuda_memory_gb
文字标注：模型名和 case-equal mean relative L2
```

## 解释方式

理想模型位于左下区域：推理快且参数量少；同时标注的 relative L2 越低越好。气泡越小表示峰值 CUDA 显存越低。

## CPU/MPS 注意事项

PyTorch 当前没有与 CUDA 完全等价的统一峰值显存接口。CPU/MPS 没有峰值 CUDA 显存时使用最小气泡面积，因此不能与 CUDA 结果直接比较。正式 GPU 效率对比应在同一 CUDA GPU、同一 batch 和同一测试点数上运行。

论文修图参数集中在 `efficiency_bubble.py` 文件头部的
`PAPER FIGURE TUNING` 区域，包括新罗马字体、字号、画布、气泡大小、显存图例、
标注、坐标留白、网格和输出 DPI。标注会自动选择候选方向，尽量避免与其他
标注、图例和坐标边框重叠。
