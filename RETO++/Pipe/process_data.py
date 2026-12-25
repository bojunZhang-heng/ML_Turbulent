"""Pipe 2D 管道流场数据前处理。

读取 Transolver_plus Pipe 数据集，生成与 RETO++ 兼容的逐样本 PKL，
供 ``RETO++/Pipe`` 训练使用（任务：pipe，输入 2D 网格坐标 -> 输出速度场）。

原始数据：
    preprocess/Pipe/pipe/Pipe_X.npy   (2310, 129, 129) 网格 x 坐标
    preprocess/Pipe/pipe/Pipe_Y.npy   (2310, 129, 129) 网格 y 坐标
    preprocess/Pipe/pipe/Pipe_Q.npy   (2310, 3, 129, 129) 流场（3 通道）

2310 个样本，原始 129x129 网格。为适配全点注意力（O(N^2)），默认按 ``DOWNSAMPLE``
因子下采样到 43x43 = 1849 个点。
"""

from __future__ import annotations

import logging
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

RAW_DATA_ROOT = "/Users/zhangbojun/ML_Turbulent/preprocess/Pipe/pipe"
OUTPUT_DIR = "/Users/zhangbojun/ML_Turbulent/preprocess/Pipe/pipe_processed"

# 129x129 -> 43x43（下采样因子；1 表示不降采样）。
DOWNSAMPLE = 3

SCHEMA_VERSION = "pipe-normalized-v1"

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

    root = Path(RAW_DATA_ROOT)
    x = np.load(root / "Pipe_X.npy", mmap_mode="r")   # (2310, 129, 129)
    y = np.load(root / "Pipe_Y.npy", mmap_mode="r")   # (2310, 129, 129)
    q = np.load(root / "Pipe_Q.npy", mmap_mode="r")   # (2310, 3, 129, 129)

    num_samples = x.shape[0]
    grid = x.shape[1]
    r = max(1, int(DOWNSAMPLE))
    s = (grid - 1) // r + 1
    logger.info("样本=%d 原始网格=%dx%d 下采样=%d -> %dx%d", num_samples, grid, grid, r, s, s)

    # input: (2310, s, s, 2) -> (num_samples, s*s, 2)
    input_ = np.stack([x[:, ::r, ::r], y[:, ::r, ::r]], axis=-1).astype(np.float32)
    input_ = input_.reshape(num_samples, -1, 2)
    # target: Q[:, 0] (2310, s, s) -> (num_samples, s*s, 1)
    target = np.ascontiguousarray(q[:, 0, ::r, ::r], dtype=np.float32)
    target = target.reshape(num_samples, -1, 1)

    # 坐标 min-max -> [0,1]；目标 mean-std。
    coords_min = input_.reshape(-1, 2).min(axis=0).astype(np.float32)
    coords_max = input_.reshape(-1, 2).max(axis=0).astype(np.float32)
    coords_range = np.where(coords_max - coords_min == 0, 1.0, coords_max - coords_min).astype(np.float32)
    y_mean = float(target.mean())
    y_std = float(target.std()) or 1.0

    logger.info("坐标范围 min=%s max=%s", coords_min, coords_max)
    logger.info("目标 mean=%.6f std=%.6f", y_mean, y_std)

    input_n = ((input_ - coords_min) / coords_range).astype(np.float32)
    target_n = ((target - y_mean) / y_std).astype(np.float32)

    for index in range(num_samples):
        sample = {
            "schema_version": SCHEMA_VERSION,
            "sample_id": index + 1,
            "complete": True,
            "missing_required_files": (),
            "x": input_n[index],   # (N, 2) 归一化坐标
            "y": target_n[index],  # (N, 1) 归一化流场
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
        "num_points_per_sample": int(input_.shape[1]),
        "space_dim": 2,
        "out_dim": 1,
        "downsample": r,
        "coords_min": coords_min,
        "coords_max": coords_max,
        "coords_range": coords_range,
        "y_mean": np.asarray([y_mean], dtype=np.float32),
        "y_std": np.asarray([y_std], dtype=np.float32),
    }
    with (output_dir / "normalization_scalars.pkl").open("wb") as handle:
        pickle.dump(scalars, handle)

    logger.info("完成：%d 个样本写入 %s（%.1fs）", num_samples, output_dir, time.monotonic() - started_at)


if __name__ == "__main__":
    configure_logging()
    logger.info("process_data.py (Pipe) started with PID %d", os.getpid())
    try:
        main()
    except Exception:
        logger.exception("Pipe 数据前处理失败。")
        sys.exit(1)
    logger.info("process_data.py (Pipe) completed successfully.")
