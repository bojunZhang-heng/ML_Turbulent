#!/bin/bash
# AirCraft surface_pressure 训练/后处理提交脚本

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=2

# 确保 logs 目录存在
LOG_DIR=./logs
mkdir -p $LOG_DIR

# 用时间命名日志
TIMESTAMP=$(date "+%Y_%m%d_%H%M")


# 启动训练（后台，surface_pressure）
#nohup python main.py --config config_RETO_surface_pressure.yml > ${LOG_DIR}/RETO_AirCraft_${TIMESTAMP}.log 2>&1 &
#nohup python main.py --config config_RETO_plus_surface_pressure.yml > ${LOG_DIR}/RETO_plus_AirCraft_${TIMESTAMP}.log 2>&1 &
#nohup python main.py --config config_CANO_surface_pressure.yml > ${LOG_DIR}/CANO_AirCraft_${TIMESTAMP}.log 2>&1 &
#nohup python main.py --config config_Transolver_surface_pressure.yml > ${LOG_DIR}/Transolver_AirCraft_${TIMESTAMP}.log 2>&1 &

# postprocess 出图
nohup python ./plot_pointcloud.py \
  --runs-file runs.example.yml \
  --output-dir postprocess_results/plot_field \
  > ${LOG_DIR}/post-Multi_model_AirCraft_${TIMESTAMP}.log 2>&1 &



# 获取训练脚本 PID
PID=$!

# 记录 PID + 时间
PID_LOG=${LOG_DIR}/PID_${PID}_${TIMESTAMP}.log
echo "$(date '+%Y-%m-%d %H:%M:%S') | Training PID: $PID" > $PID_LOG

# 同时在终端显示
cat $PID_LOG
