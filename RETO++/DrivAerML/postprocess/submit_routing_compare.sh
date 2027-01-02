#!/bin/bash
# 一键运行 CANO vs RETO++ 的 cross-attention 路由对比。
# 同时跑 plot_cano_routing.py（CANO，无 RoPE）和 plot_rope_routing.py（RETO++，有 RoPE），
# 并用同一个 --vmax 保证两张图色标一致，方便并排对照。
#
# 用法：
#   cd RETO++/DrivAerML/postprocess
#   bash submit_routing_compare.sh
#
# 运行前改下面的 CHECKPOINT_*；如需看第一 head 或指定样本，改 HEAD_ARGS / CASE_ID。

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=2

LOG_DIR=./logs
mkdir -p $LOG_DIR
TIMESTAMP=$(date "+%Y_%m%d_%H%M")

cd "$(dirname "$0")" || exit 1

# ==================== 按需修改 ====================
CONFIG_CANO="../config_CANO_surface_pressure.yml"
CONFIG_RETO="../config_RETO_plus_v2_surface_pressure.yml"

CHECKPOINT_CANO="../experiment_DrivAerML_CANO_surface_pressure/best_model_CANO_surface_pressure_adamw_step_XXXXXXXX_XXXX_relative_error.pth"
CHECKPOINT_RETO="../experiment_DrivAerML_RETO_plus_v2_surface_pressure/best_model_RETO_plus_v2_surface_pressure_adamw_step_XXXXXXXX_XXXX_relative_error.pth"

DATA_PATH="/data/zhangbojun/DrivAerML/DrivAerML_papaerScale_N10k"

BLOCK="-1"            # 最后一层；也可 0 / 1 / ...
# HEAD_ARGS="--head 0" # 取消注释 = 只看第一个 head；留空 = 对全部 heads 求平均
HEAD_ARGS=""
CASE_ID=""            # 例如 "406"；留空 = 测试集第一个样本

# 共享色标上限（两张图用同一个值才公平）。
# 留空 = 各自用 max（不保证可比较）；填一个数 = 强制共用该 vmax。
# 经验：cross-attention 权重是 softmax 归一化、N≈1e4，典型值 1e-4 量级。
# 可先留空各跑一次，读各自日志里的 max，再回来填较大者。
VMAX=""
# ================================================

# 组装可选参数
VMAX_ARGS=""
[ -n "$VMAX" ] && VMAX_ARGS="--vmax $VMAX"
CASE_ARGS=""
[ -n "$CASE_ID" ] && CASE_ARGS="--case-id $CASE_ID"

# CANO（无 RoPE）
nohup python ./plots/plot_cano_routing.py \
  --config "$CONFIG_CANO" \
  --checkpoint "$CHECKPOINT_CANO" \
  --data-path "$DATA_PATH" \
  --device cuda \
  --block "$BLOCK" \
  $HEAD_ARGS $CASE_ARGS $VMAX_ARGS \
  --output-dir postprocess_results/routing_compare/cano \
  > ${LOG_DIR}/CANO_DrivAerML_routing_${TIMESTAMP}.log 2>&1 &
CANO_PID=$!

# RETO++（有 RoPE）
nohup python ./plots/plot_rope_routing.py \
  --config "$CONFIG_RETO" \
  --checkpoint "$CHECKPOINT_RETO" \
  --data-path "$DATA_PATH" \
  --device cuda \
  --block "$BLOCK" \
  $HEAD_ARGS $CASE_ARGS $VMAX_ARGS \
  --output-dir postprocess_results/routing_compare/reto \
  > ${LOG_DIR}/RETO_plus_v2_DrivAerML_rope_${TIMESTAMP}.log 2>&1 &
RETO_PID=$!

# 记录 PID
PID_LOG=${LOG_DIR}/PID_routing_compare_${TIMESTAMP}.log
{
  echo "$(date '+%Y-%m-%d %H:%M:%S') | CANO   routing PID: $CANO_PID"
  echo "$(date '+%Y-%m-%d %H:%M:%S') | RETO++ routing PID: $RETO_PID"
} > $PID_LOG

echo "CANO   路由 PID: $CANO_PID   日志: ${LOG_DIR}/CANO_DrivAerML_routing_${TIMESTAMP}.log"
echo "RETO++ 路由 PID: $RETO_PID   日志: ${LOG_DIR}/RETO_plus_v2_DrivAerML_rope_${TIMESTAMP}.log"
echo "输出目录: postprocess_results/routing_compare/{cano,reto}"
echo "PID 记录: $PID_LOG"
