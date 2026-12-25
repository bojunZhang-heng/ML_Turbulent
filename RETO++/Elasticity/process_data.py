"""Elasticity 2D 应力场数据前处理。

读取 Transolver_plus Elasticity 数据集，生成与 RETO++ 兼容的逐样本 PKL，
供 ``RETO++/Elasticity`` 训练使用（任务：elasticity，输入 2D 网格节点坐标 -> 输出应力）。

原始数据：
    preprocess/Elasticity/elasticity/Meshes/Random_UnitCell_XY_10.npy    (972, 2, 2000) 节点坐标
    preprocess/Elasticity/elasticity/Meshes/Random_UnitCell_sigma_10.npy (972, 2000)    应力

2000 个样本，每个样本 972 个节点（2D 坐标 + 标量应力）。
"""

from __future__ import annotations

import logging
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

RAW_DATA_ROOT = "/Users/zhangbojun/ML_Turbulent/preprocess/Elasticity/elasticity"
OUTPUT_DIR = "/Users/zhangbojun/ML_Turbulent/preprocess/Elasticity/elasticity_processed"

SCHEMA_VERSION = "elasticity-normalized-v1"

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

    # XY: (972, 2, 2000) -> (num_samples, num_points, 2)
    coords = np.load(Path(RAW_DATA_ROOT) / "Meshes" / "Random_UnitCell_XY_10.npy")
    coords = np.ascontiguousarray(coords.transpose(2, 0, 1), dtype=np.float32)
    # sigma: (972, 2000) -> (num_samples, num_points, 1)
    sigma = np.load(Path(RAW_DATA_ROOT) / "Meshes" / "Random_UnitCell_sigma_10.npy")
    sigma = np.ascontiguousarray(sigma.transpose(1, 0)[..., None], dtype=np.float32)

    num_samples = coords.shape[0]
    logger.info("坐标 shape=%s 应力 shape=%s", coords.shape, sigma.shape)

    # 坐标 min-max -> [0,1]；应力 mean-std 标准化。
    coords_min = coords.reshape(-1, coords.shape[-1]).min(axis=0).astype(np.float32)
    coords_max = coords.reshape(-1, coords.shape[-1]).max(axis=0).astype(np.float32)
    coords_range = np.where(coords_max - coords_min == 0, 1.0, coords_max - coords_min).astype(np.float32)
    y_mean = float(sigma.mean())
    y_std = float(sigma.std()) or 1.0

    logger.info("坐标范围 min=%s max=%s", coords_min, coords_max)
    logger.info("应力 mean=%.6f std=%.6f", y_mean, y_std)

    coords_n = ((coords - coords_min) / coords_range).astype(np.float32)
    y_n = ((sigma - y_mean) / y_std).astype(np.float32)

    for index in range(num_samples):
        sample = {
            "schema_version": SCHEMA_VERSION,
            "sample_id": index + 1,
            "complete": True,
            "missing_required_files": (),
            "x": coords_n[index],   # (N, 2) 归一化坐标
            "y": y_n[index],        # (N, 1) 归一化应力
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
        "num_points_per_sample": int(coords.shape[1]),
        "space_dim": int(coords.shape[-1]),
        "out_dim": int(sigma.shape[-1]),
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
    logger.info("process_data.py (Elasticity) started with PID %d", os.getpid())
    try:
        main()
    except Exception:
        logger.exception("Elasticity 数据前处理失败。")
        sys.exit(1)
    logger.info("process_data.py (Elasticity) completed successfully.")
