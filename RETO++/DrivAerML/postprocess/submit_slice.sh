#!/bin/bash
# Submit Transolver Slice Matrix A visualization for DrivAerML.
# Template follows submit_test.sh. Run from postprocess (or anywhere; the
# script changes into its own directory).

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=2

# 确保 logs 目录存在
LOG_DIR=./logs
mkdir -p $LOG_DIR

# 用时间命名日志
TIMESTAMP=$(date "+%Y_%m%d_%H%M")

# ==================== 按需修改 ====================
CONFIG="../config_Transolver_surface_pressure.yml"

# 改成你训练好的 Transolver checkpoint 路径
CHECKPOINT="../experiment_DrivAerML_Transolver_surface_pressure/best_model_Transolver_surface_pressure_XXXX_relative_error.pth"

DATA_PATH="/data/zhangbojun/DrivAerML/drivaerML_N10k_surface_scale"

# 查看哪个 block：-1 = 最后一层（论文图常用）；其它层可改 0 / 1 / ...
BLOCK="-1"

# --head 0 = 只看第一个注意力头；
# 让全部 heads 求平均：把 HEAD_ARGS 改成空字符串 ""（或注释掉这一行）
HEAD_ARGS="--head 0"
# ================================================

cd "$(dirname "$0")" || exit 1

# 启动出图（后台）
nohup python ./plots/plot_slice_matrix.py \
  --config "$CONFIG" \
  --checkpoint "$CHECKPOINT" \
  --data-path "$DATA_PATH" \
  --device cuda \
  --block "$BLOCK" \
  $HEAD_ARGS \
  --output-dir postprocess_results/slice_matrix \
  > ${LOG_DIR}/slice_Transolver_DrivAerML_${TIMESTAMP}.log 2>&1 &

# 获取脚本 PID
PID=$!

# 记录 PID + 时间
PID_LOG=${LOG_DIR}/PID_${PID}_${TIMESTAMP}.log
echo "$(date '+%Y-%m-%d %H:%M:%S') | Slice plot PID: $PID" > $PID_LOG

# 同时在终端显示
cat $PID_LOG
