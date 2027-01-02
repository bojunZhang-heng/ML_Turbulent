#!/bin/bash
# Submit RETO_plus_v2 RoPE cross-attention routing + ablation visualization.
# Template follows submit_test.sh / submit_cluster.sh. Run from postprocess
# (or anywhere; the script changes into its own directory).

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=2

# 确保 logs 目录存在
LOG_DIR=./logs
mkdir -p $LOG_DIR

# 用时间命名日志
TIMESTAMP=$(date "+%Y_%m%d_%H%M")


cd "$(dirname "$0")" || exit 1

# 启动出图（后台）
nohup python ./plots/plot_rope_routing.py \
  --config ../config_RETO_plus_v2_surface_pressure.yml \
  --checkpoint ../experiment_DrivAerML_RETO_plus_v2_surface_pressure/best_model_RETO_plus_v2_surface_pressure_adamw_step_XXXXXXXX_XXXX_relative_error.pth \
  --data-path /data/zhangbojun/DrivAerML/DrivAerML_papaerScale_N10k \
  --device cuda \
  --block -1 \
  --output-dir postprocess_results/rope_routing \
  > ${LOG_DIR}/RETO_plus_v2_DrivAerML_rope_${TIMESTAMP}.log 2>&1 &

# 获取脚本 PID
PID=$!

# 记录 PID + 时间
PID_LOG=${LOG_DIR}/PID_${PID}_${TIMESTAMP}.log
echo "$(date '+%Y-%m-%d %H:%M:%S') | RoPE routing plot PID: $PID" > $PID_LOG

# 同时在终端显示
cat $PID_LOG
