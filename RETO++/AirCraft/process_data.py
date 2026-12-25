"""AirCraft 表面 CFD 数据前处理。

读取 Transolver_plus 飞机表面数据集（Tecplot ``.dat`` 文本格式），
生成与 ``RETO++/DrivAerML`` 完全兼容的逐样本 PKL 与 ``normalization_scalars.pkl``，
供 ``RETO++/AirCraft`` 训练使用（任务：surface_pressure，输入 XYZ -> 输出 Cp）。

原始数据目录结构
-----------------
::

    aircraft_dataset/
        <design_id>/                          # 30 个飞机几何构型（1, 2, 3, 11, ..., 93）
            Mach02.00_Alpha00.00_Beta00.00/Components.i.dat
            Mach07.00_Alpha00.00_Beta00.00/Components.i.dat
            Mach07.00_Alpha00.00_Beta02.00/Components.i.dat
            Mach07.00_Alpha07.00_Beta00.00/Components.i.dat
            Mach07.00_Alpha07.00_Beta02.00/Components.i.dat

``Components.i.dat`` 是 Tecplot 文本格式：

.. code-block:: text

    TITLE = "Solution mapped to surface triangulation"
    VARIABLES = x,y,z, Cp, Rho, U, V, W, Pressure
    ZONE T="Surface", N = 331971, E=663938, F=FEPOINT,ET=TRIANGLE
    <N 行节点数据: x y z Cp Rho U V W Pressure>
    <E 行三角形连接: i j k>

每个样本包含 331971 个表面节点与 663938 个三角形。原始数据为表面网格
（无体场、无壁面剪应力），因此本脚本只产出 ``x_surface``（坐标）与
``y_spressure``（压力系数 Cp）两个训练字段。

生成的数据（与 DrivAerML 对齐）
--------------------------------
- ``<sample_id>.pkl``：``x_surface``(N,3) 归一化坐标、``y_spressure``(N,1)
  归一化 Cp。
- ``normalization_scalars.pkl``：坐标 min-max 与 Cp mean-std 统计量。

用法：在本目录（RETO++/AirCraft）执行 ``python process_data.py``。
"""

from __future__ import annotations

import logging
import os
import pickle
import re
import sys
import time
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# 可配置项
# ---------------------------------------------------------------------------
RAW_DATA_ROOT = "/Users/zhangbojun/ML_Turbulent/preprocess/aircraft_dataset"
OUTPUT_DIR = "/Users/zhangbojun/ML_Turbulent/preprocess/aircraft_dataset/aircraft_N10k_surface_scale"

# 每个样本下采样后的表面点数（原始 331971 -> 10000，与 DrivAerML 对齐）。
NUM_POINTS = 10_000
# 随机下采样种子（可复现）。
SEED = 42
# 表面压力任务的目标物理量：'Cp'（压力系数）。
PRESSURE_FIELD = "Cp"

SCHEMA_VERSION = "aircraft-normalized-surface-v1"

logger = logging.getLogger(__name__)


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )


def parse_components_dat(path: str | Path) -> dict[str, np.ndarray]:
    """解析单个 ``Components.i.dat`` 文件，返回节点物理量。

    只读取 ZONE 声明中的 N 个节点行，忽略其后的三角形连接行。
    """
    path = Path(path)
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        handle.readline()  # TITLE
        variables_line = handle.readline().strip()
        zone_line = handle.readline().strip()

        variables = [
            v.strip() for v in variables_line.split("=", 1)[1].split(",")
        ]
        n_match = re.search(r"N\s*=\s*(\d+)", zone_line)
        if n_match is None:
            raise ValueError(f"无法解析 ZONE 行中的 N: {zone_line}")
        n = int(n_match.group(1))

        data = np.loadtxt(handle, max_rows=n)

    if data.ndim != 2 or data.shape[1] != len(variables):
        raise ValueError(
            f"{path.name}: 期望 {len(variables)} 列，实际 {data.shape}"
        )

    def column(name: str) -> int:
        if name not in variables:
            raise ValueError(f"{path.name}: 缺少变量 {name!r}（现有 {variables}）")
        return variables.index(name)

    xyz = data[:, [column("x"), column("y"), column("z")]].astype(np.float32)
    cp = data[:, column("Cp")].astype(np.float32)

    return {
        "xyz": xyz,  # (N, 3)
        "Cp": cp,    # (N,)
    }


def parse_condition(condition: str) -> tuple[float, float, float]:
    """从 'Mach02.00_Alpha00.00_Beta00.00' 解析 Mach/Alpha/Beta。"""
    match = re.match(r"Mach(\d+\.\d+)_Alpha(\d+\.\d+)_Beta(\d+\.\d+)", condition)
    if match is None:
        raise ValueError(f"无法解析工况名: {condition!r}")
    return float(match.group(1)), float(match.group(2)), float(match.group(3))


def discover_samples(root: str | Path) -> list[dict]:
    """枚举所有 (design, condition) 样本，按 design/condition 排序。"""
    root = Path(root)
    samples: list[dict] = []
    design_dirs = [
        d for d in root.iterdir()
        if d.is_dir() and d.name.isdigit()
    ]
    for design_dir in sorted(design_dirs, key=lambda d: int(d.name)):
        for dat_path in sorted(design_dir.glob("*/Components.i.dat")):
            condition = dat_path.parent.name
            mach, alpha, beta = parse_condition(condition)
            samples.append(
                {
                    "design_id": design_dir.name,
                    "condition": condition,
                    "Mach": mach,
                    "Alpha": alpha,
                    "Beta": beta,
                    "path": dat_path,
                }
            )
    return samples


def main() -> None:
    started_at = time.monotonic()

    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 每次运行都从原始 .dat 重新生成，避免旧样本污染统计量或重复归一化。
    for stale in output_dir.glob("*.pkl"):
        stale.unlink()
        logger.info("删除旧文件: %s", stale.name)

    samples = discover_samples(RAW_DATA_ROOT)
    if not samples:
        raise FileNotFoundError(
            f"在 {RAW_DATA_ROOT} 下未发现任何 Components.i.dat 文件"
        )
    logger.info(
        "发现 %d 个样本（%d 个构型 × 工况）。",
        len(samples),
        len({s["design_id"] for s in samples}),
    )

    # 所有样本的网格节点数一致（331971），使用同一组随机下采样索引。
    first = parse_components_dat(samples[0]["path"])
    total_nodes = first["xyz"].shape[0]
    if total_nodes < NUM_POINTS:
        raise ValueError(
            f"目标点数 {NUM_POINTS} 超过样本节点数 {total_nodes}"
        )
    rng = np.random.default_rng(SEED)
    downsample_indices = rng.permutation(total_nodes)[:NUM_POINTS].astype(np.int64)

    # 第一遍：读取 + 下采样，收集全局统计量所需的坐标与 Cp。
    parsed: list[dict] = []
    all_xyz = []
    all_cp = []
    for index, sample in enumerate(samples, start=1):
        data = parse_components_dat(sample["path"])
        xyz = data["xyz"][downsample_indices]           # (N, 3)
        cp = data["Cp"][downsample_indices]             # (N,)
        parsed.append(
            {
                **sample,
                "xyz": xyz,
                "cp": cp,
                "downsample_indices": downsample_indices,
            }
        )
        all_xyz.append(xyz)
        all_cp.append(cp)
        logger.info(
            "读取 %d/%d: design=%s condition=%s nodes=%d",
            index, len(samples), sample["design_id"], sample["condition"], total_nodes,
        )

    all_xyz = np.concatenate(all_xyz, axis=0)  # (S*N, 3)
    all_cp = np.concatenate(all_cp, axis=0)    # (S*N,)

    # 坐标 min-max -> [0, 1]；Cp mean-std 标准化。
    coords_min = np.min(all_xyz, axis=0).astype(np.float32)
    coords_max = np.max(all_xyz, axis=0).astype(np.float32)
    coords_range = np.where(
        coords_max - coords_min == 0, 1.0, coords_max - coords_min
    ).astype(np.float32)
    cp_mean = float(np.mean(all_cp))
    cp_std = float(np.std(all_cp))
    if cp_std == 0:
        cp_std = 1.0

    logger.info("坐标范围: min=%s max=%s", coords_min, coords_max)
    logger.info("Cp 统计量: mean=%.6f std=%.6f", cp_mean, cp_std)

    # 第二遍：归一化并写逐样本 PKL。
    for index, entry in enumerate(parsed, start=1):
        x_surface = ((entry["xyz"] - coords_min) / coords_range).astype(np.float32)
        y_spressure = (((entry["cp"] - cp_mean) / cp_std)
                       .astype(np.float32).reshape(-1, 1))

        sample_dict = {
            "schema_version": SCHEMA_VERSION,
            "sample_id": index,
            "design_id": entry["design_id"],
            "condition": entry["condition"],
            "Mach": entry["Mach"],
            "Alpha": entry["Alpha"],
            "Beta": entry["Beta"],
            "complete": True,
            "missing_required_files": (),
            "x_surface": x_surface,                       # (N, 3) 归一化坐标
            "y_spressure": y_spressure,                   # (N, 1) 归一化 Cp
            "surface_downsample_indices": entry["downsample_indices"],
            "normalization": {
                "x_surface": "global_surface_minmax",
                "y_spressure": "global_componentwise_mean_std",
            },
            "downsampling": {
                "schema": "aircraft",
                "point_set": ["surface"],
                "method": "random",
                "seed": SEED,
                "original_num_points": int(total_nodes),
                "sampled_num_points": int(NUM_POINTS),
            },
        }
        target_path = output_dir / f"{index}.pkl"
        with target_path.open("wb") as handle:
            pickle.dump(sample_dict, handle)

    # 写归一化统计量。
    normalization_scalars = {
        "schema_version": SCHEMA_VERSION,
        "data_dir": RAW_DATA_ROOT,
        "output_dir": str(output_dir),
        "num_samples": len(samples),
        "num_points_per_sample": int(NUM_POINTS),
        "source_num_nodes": int(total_nodes),
        "pressure_field": PRESSURE_FIELD,
        # 表面坐标 min-max（v2 命名，供 dataloader._get_raw_coords 使用）。
        "surface_coords_min": coords_min,
        "surface_coords_max": coords_max,
        "surface_coords_range": coords_range,
        # v1 兼容命名。
        "coords_min": coords_min,
        "coords_max": coords_max,
        "coords_range": coords_range,
        # Cp（y_spressure）mean-std。
        "y_spressure_mean": np.asarray([cp_mean], dtype=np.float32),
        "y_spressure_std": np.asarray([cp_std], dtype=np.float32),
        # 兼容命名。
        "pressure_mean": np.asarray([cp_mean], dtype=np.float32),
        "pressure_std": np.asarray([cp_std], dtype=np.float32),
        "downsampling": {
            "method": "random",
            "seed": SEED,
            "num_points": {"surface": int(NUM_POINTS)},
        },
        "coordinate_normalization_scopes": {
            "x_surface": {
                "statistics_prefix": "surface_coords",
                "population": "aircraft surface coordinates",
            },
        },
    }
    scalars_path = output_dir / "normalization_scalars.pkl"
    with scalars_path.open("wb") as handle:
        pickle.dump(normalization_scalars, handle)

    logger.info("完成：%d 个样本写入 %s", len(samples), output_dir)
    logger.info("归一化统计量写入 %s", scalars_path)
    logger.info(
        "总耗时 %.1fs", time.monotonic() - started_at,
    )


if __name__ == "__main__":
    configure_logging()
    logger.info("process_data.py (AirCraft) started with PID %d", os.getpid())
    try:
        main()
    except Exception:
        logger.exception("AirCraft 数据前处理失败。")
        sys.exit(1)
    logger.info("process_data.py (AirCraft) completed successfully.")
