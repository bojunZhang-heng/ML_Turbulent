"""Plasticity 2D 塑性变形场数据前处理。

读取 Transolver_plus Plasticity 数据集，生成与 RETO++ 兼容的逐样本 PKL，
供 ``RETO++/Plasticity`` 训练使用（任务：plasticity，输入网格坐标 + 几何载荷 -> 输出变形场）。

原始数据：
    preprocess/Plasticity/plasticity/plas_N987_T20.mat
        input  (987, 101)            几何载荷（x 方向函数，101 个值）
        output (987, 101, 31, 20, 4) 变形场（101x31 网格，20 个时间步，4 个分量）

987 个样本，101x31 = 3131 个网格点。本脚本采用**静态**处理：预测最后一个时间步的
4 分量变形场，输入为 (坐标 x, y, 几何载荷) 三维特征。完整时序版本需要模型支持
Time_Input，暂不启用。
"""

from __future__ import annotations

import logging
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import scipy.io as scio

RAW_DATA_ROOT = "/Users/zhangbojun/ML_Turbulent/preprocess/Plasticity/plasticity"
MAT_PATH = Path(RAW_DATA_ROOT) / "plas_N987_T20.mat"
OUTPUT_DIR = "/Users/zhangbojun/ML_Turbulent/preprocess/Plasticity/plasticity_processed"

S1, S2 = 101, 31        # x / y 网格尺寸
DEFORM = 4              # 变形分量数
FINAL_STEP = True       # True: 只取最后一个时间步；False: 展平全部 20 步

SCHEMA_VERSION = "plasticity-normalized-v1"

logger = logging.getLogger(__name__)


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )


def main() -> None:
    started_at = time.monotonic()

    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    for stale in output_dir.glob("*.pkl"):
        stale.unlink()

    logger.info("加载 %s（较大，请稍候）...", MAT_PATH)
    data = scio.loadmat(str(MAT_PATH), variable_names=["input", "output"])
    input_ = np.asarray(data["input"], dtype=np.float32)      # (987, 101)
    output = np.asarray(data["output"], dtype=np.float32)     # (987, 101, 31, 20, 4)
    del data
    logger.info("input=%s output=%s", input_.shape, output.shape)

    num_samples = input_.shape[0]
    num_points = S1 * S2

    # 网格坐标 (x, y)：与参考实现一致，meshgrid 后按 C 序展平。
    xs = np.linspace(0.0, 1.0, S1, dtype=np.float32)
    ys = np.linspace(0.0, 1.0, S2, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    pos = np.stack([gx.ravel(), gy.ravel()], axis=-1)  # (3131, 2)

    # 几何载荷：input (987, 101) -> 广播到 (987, 101, 31) -> (987, 3131, 1)
    geometry = np.broadcast_to(input_[:, :, None], (num_samples, S1, S2)).reshape(num_samples, num_points, 1)

    # 输入：坐标 (2) + 几何载荷 (1) = 3 维特征。
    coords = np.broadcast_to(pos[None, :, :], (num_samples, num_points, 2))
    x_input = np.concatenate([coords, geometry], axis=-1)  # (987, 3131, 3)

    # 输出：变形场（4 分量），取最后一个时间步或展平全部 20 步。
    if FINAL_STEP:
        y_output = output[:, :, :, -1, :].reshape(num_samples, num_points, DEFORM)
    else:
        y_output = output.transpose(0, 1, 2, 4, 3).reshape(num_samples, num_points, DEFORM * 20)

    logger.info("输入 shape=%s 输出 shape=%s", x_input.shape, y_output.shape)

    # 坐标/输入 min-max；输出 mean-std。
    x_min = x_input.reshape(-1, x_input.shape[-1]).min(axis=0).astype(np.float32)
    x_max = x_input.reshape(-1, x_input.shape[-1]).max(axis=0).astype(np.float32)
    x_range = np.where(x_max - x_min == 0, 1.0, x_max - x_min).astype(np.float32)
    y_mean = y_output.reshape(-1, y_output.shape[-1]).mean(axis=0).astype(np.float32)
    y_std = y_output.reshape(-1, y_output.shape[-1]).std(axis=0).astype(np.float32)
    y_std = np.where(y_std == 0, 1.0, y_std)

    x_n = ((x_input - x_min) / x_range).astype(np.float32)
    y_n = ((y_output - y_mean) / y_std).astype(np.float32)

    for index in range(num_samples):
        sample = {
            "schema_version": SCHEMA_VERSION,
            "sample_id": index + 1,
            "complete": True,
            "missing_required_files": (),
            "x": x_n[index],
            "y": y_n[index],
            "normalization": {
                "x": "global_minmax",
                "y": "global_componentwise_mean_std",
            },
        }
        with (output_dir / f"{index + 1}.pkl").open("wb") as handle:
            pickle.dump(sample, handle)

    scalars = {
        "schema_version": SCHEMA_VERSION,
        "data_dir": RAW_DATA_ROOT,
        "output_dir": str(output_dir),
        "num_samples": num_samples,
        "num_points_per_sample": num_points,
        "space_dim": int(x_input.shape[-1]),
        "out_dim": int(y_output.shape[-1]),
        "coords_min": x_min,
        "coords_max": x_max,
        "coords_range": x_range,
        "y_mean": y_mean,
        "y_std": y_std,
    }
    with (output_dir / "normalization_scalars.pkl").open("wb") as handle:
        pickle.dump(scalars, handle)

    logger.info("完成：%d 个样本写入 %s（%.1fs）", num_samples, output_dir, time.monotonic() - started_at)


if __name__ == "__main__":
    configure_logging()
    logger.info("process_data.py (Plasticity) started with PID %d", os.getpid())
    try:
        main()
    except Exception:
        logger.exception("Plasticity 数据前处理失败。")
        sys.exit(1)
    logger.info("process_data.py (Plasticity) completed successfully.")
