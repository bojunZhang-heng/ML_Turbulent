#!/usr/bin/env python3
"""Re-normalize DrivAerML PKLs onto the RETO paper's scale and statistics.

The source directory (``drivaerML_N10k_surface_scale``) stores:
  * surface + volume coordinates with the ``surface_scale`` policy
    (both use the surface min-max, so volume values may exceed [0,1]);
  * physical fields with dataset-recomputed mean/std.

This script first **denormalizes everything** back to physical units using the
source ``normalization_scalars.pkl`` (surface/volume coordinates, pressure, WSS,
velocity, total-pressure coefficient), then **re-normalizes** following the RETO
reference (``RETO/preprocessors_DrivAerML/drivaerml_dataset.py``):

  * coordinates -- paper shared scalar range [-40, 80], stored as
    ``(raw + 40) / 120`` in [0, 1] (RETO++ multiplies by ``coordinate_scale=1000``
    at model input, reproducing the paper's [0, 1000] scale);
  * physical fields -- the fixed ``DrivAerMLStats`` moments, per component
    ``(x - mean) / std``.

Usage:
    python convert_drivaerml_to_paper.py \
        --input-dir  /Users/zhangbojun/ML_Turbulent/preprocess/DrivAerML/drivaerML_N10k_surface_scale \
        --output-dir /Users/zhangbojun/ML_Turbulent/preprocess/DrivAerML/DrivAerML_paperScale_N10k
"""

from __future__ import annotations

import argparse
import copy
import os
import pickle
from pathlib import Path
from typing import Any

import numpy as np


SCALARS_FILENAME = "normalization_scalars.pkl"
SCHEMA_VERSION = "drivaerml-paper-scale-paper-stats-v1"

# Paper coordinate range (single scalar applied to all three XYZ axes).
PAPER_MIN = -40.0
PAPER_MAX = 80.0
PAPER_RANGE = PAPER_MAX - PAPER_MIN  # 120.0

# Fixed DrivAerML statistics from RETO's DrivAerMLStats.
# The volume pressure coefficient is stored as ``volume_cell_totalpcoeff`` in
# this dataset; the paper normalizes the equivalent volume pressure field with
# the ``volume_pMeanTrim`` moments.
PAPER_STATS: dict[str, dict[str, tuple[float, ...]]] = {
    "y_spressure": {"mean": (-229.772,), "std": (269.345,)},
    "y_wss": {"mean": (-1.20054, 0.00149358, -0.0720107), "std": (2.07670, 1.35628, 1.11426)},
    "y_velocity": {"mean": (16.7909, -0.0382238, 0.407968), "std": (16.4115, 8.63614, 6.64996)},
    "volume_cell_totalpcoeff": {"mean": (0.171387,), "std": (0.500826)},
}

# (output key, coordinate prefix for denormalization) for coordinate fields.
COORDINATE_FIELDS = (("x_surface", "surface_coords"), ("x_volume", "volume_coords"))
PHYSICAL_FIELDS = tuple(PAPER_STATS)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Re-normalize DrivAerML PKLs to the RETO paper scale/statistics.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path(
            "/Users/zhangbojun/ML_Turbulent/preprocess/DrivAerML/drivaerML_N10k_surface_scale"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "/Users/zhangbojun/ML_Turbulent/preprocess/DrivAerML/DrivAerML_paperScale_N10k"
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def atomic_pickle_dump(value: Any, destination: Path) -> None:
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    try:
        with temporary.open("wb") as stream:
            pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def numbered_pkls(directory: Path) -> list[Path]:
    return sorted(
        (p for p in directory.glob("*.pkl") if p.stem.isdigit()),
        key=lambda p: int(p.stem),
    )


def denormalize(values: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return values.astype(np.float64) * std + mean


def convert_sample(sample: dict[str, Any], scalars: dict[str, Any]) -> dict[str, Any]:
    result = sample.copy()

    for field, prefix in COORDINATE_FIELDS:
        if field not in result:
            continue
        minimum = np.asarray(scalars[f"{prefix}_min"], dtype=np.float64)
        values_range = np.asarray(scalars[f"{prefix}_range"], dtype=np.float64)
        physical = denormalize(result[field], minimum, values_range)
        result[field] = ((physical - PAPER_MIN) / PAPER_RANGE).astype(np.float32, copy=False)

    for field in PHYSICAL_FIELDS:
        if field not in result:
            continue
        # First denormalize with the SOURCE statistics (recomputed mean/std).
        source_mean = np.asarray(scalars[f"{field}_mean"], dtype=np.float64)
        source_std = np.asarray(scalars[f"{field}_std"], dtype=np.float64)
        physical = denormalize(result[field], source_mean, source_std)
        # Then re-normalize with the paper's fixed DrivAerMLStats moments.
        stats = PAPER_STATS[field]
        paper_mean = np.asarray(stats["mean"], dtype=np.float64)
        paper_std = np.asarray(stats["std"], dtype=np.float64)
        result[field] = ((physical - paper_mean) / paper_std).astype(np.float32, copy=False)

    result["schema_version"] = SCHEMA_VERSION
    normalization = dict(result.get("normalization", {}))
    normalization.update(
        {
            "x_surface": "paper_minmax_40_80",
            "x_volume": "paper_minmax_40_80",
            **{field: "paper_componentwise_mean_std" for field in PHYSICAL_FIELDS},
        }
    )
    result["normalization"] = normalization
    return result


def build_output_scalars(scalars: dict[str, Any]) -> dict[str, Any]:
    output = copy.deepcopy(scalars)

    target_min = np.full(3, PAPER_MIN, dtype=np.float32)
    target_max = np.full(3, PAPER_MAX, dtype=np.float32)
    target_range = np.full(3, PAPER_RANGE, dtype=np.float32)
    for prefix in ("coords", "surface_coords", "volume_coords"):
        output[f"{prefix}_min"] = target_min
        output[f"{prefix}_max"] = target_max
        output[f"{prefix}_range"] = target_range

    for field, stats in PAPER_STATS.items():
        output[f"{field}_mean"] = np.asarray(stats["mean"], dtype=np.float32)
        output[f"{field}_std"] = np.asarray(stats["std"], dtype=np.float32)
        output[f"{field}_source"] = "DrivAerMLStats (paper fixed)"

    output["schema_version"] = SCHEMA_VERSION
    output["normalization"] = {
        "x_surface": "paper_minmax_40_80",
        "x_volume": "paper_minmax_40_80",
        **{field: "paper_componentwise_mean_std" for field in PHYSICAL_FIELDS},
    }
    output["coordinate_normalization"] = "paper_minmax_40_80"
    output["coordinate_normalization_note"] = (
        "Surface and volume XYZ share one scalar [-40, 80] range; "
        "stored as (raw+40)/120 and scaled by coordinate_scale=1000 at train time."
    )
    output["physical_normalization_note"] = (
        "Targets use the fixed DrivAerML dataset moments from "
        "RETO/preprocessors_DrivAerML/drivaerml_dataset.py (DrivAerMLStats)."
    )
    output.pop("source_coordinate_scalars", None)
    output.pop("coordinate_scale_policy", None)
    output.pop("volume_coordinates_may_exceed_unit_interval", None)
    output.pop("normalized_coordinate_bounds", None)
    return output


def main() -> int:
    args = parse_args()
    input_dir = args.input_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()

    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input directory not found: {input_dir}")
    if input_dir == output_dir:
        raise ValueError("Output directory must differ from input directory")

    scalar_path = input_dir / SCALARS_FILENAME
    if not scalar_path.is_file():
        raise FileNotFoundError(f"Missing {scalar_path}")
    with scalar_path.open("rb") as stream:
        scalars = pickle.load(stream)
    if not isinstance(scalars, dict):
        raise TypeError(f"{scalar_path}: expected a dictionary")

    paths = numbered_pkls(input_dir)
    if not paths:
        raise FileNotFoundError(f"No numbered PKL files found in {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    destinations = [output_dir / p.name for p in paths]
    destinations.append(output_dir / SCALARS_FILENAME)
    existing = [p for p in destinations if p.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(f"Output exists: {existing[0]}; pass --overwrite to replace")
    if args.overwrite:
        for path in existing:
            path.unlink()
        for path in output_dir.glob("*.pkl.tmp"):
            path.unlink()

    print("=" * 72)
    print("DrivAerML re-normalization: surface_scale -> paper scale + paper stats")
    print(f"Input directory : {input_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Samples         : {len(paths)}")
    print(f"Coordinate      : [{PAPER_MIN}, {PAPER_MAX}] -> (raw+40)/120, x1000 at train")
    print("Physical fields : fixed DrivAerMLStats (paper)")
    print("=" * 72)

    for position, source in enumerate(paths, start=1):
        with source.open("rb") as stream:
            sample = pickle.load(stream)
        if not isinstance(sample, dict):
            raise TypeError(f"{source}: expected a dictionary")
        result = convert_sample(sample, scalars)
        atomic_pickle_dump(result, output_dir / source.name)
        if position == 1 or position % 100 == 0 or position == len(paths):
            print(f"[{position:>4}/{len(paths)}] {source.name}")

    output_scalars = build_output_scalars(scalars)
    atomic_pickle_dump(output_scalars, output_dir / SCALARS_FILENAME)

    print("=" * 72)
    print(f"Converted {len(paths)} samples.")
    print(f"Scalars: {output_dir / SCALARS_FILENAME}")
    for field in PHYSICAL_FIELDS:
        mean = output_scalars[f"{field}_mean"]
        std = output_scalars[f"{field}_std"]
        print(f"  {field:26s}: mean={mean} std={std}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
