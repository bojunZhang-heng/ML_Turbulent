#!/usr/bin/env python3
"""DrivAerML preprocessing: raw run_*/*.npy -> normalized per-sample PKL + scalars.

Reproduces the RETO paper's Transolver-on-DrivAerML normalization:

  * coordinates -- the paper's shared scalar [-40, 80] min-max range, stored as
    ``(raw + 40) / 120`` in [0, 1]. RETO++ multiplies by ``coordinate_scale=1000``
    at model input (utils/ml_SATO.py), which reproduces the paper's [0, 1000]
    coordinate scale exactly.

  * physical targets -- the fixed dataset statistics from the RETO reference
    (``RETO/preprocessors_DrivAerML/drivaerml_dataset.py``, ``DrivAerMLStats``),
    standardised per component with ``(x - mean) / std``.

These fixed statistics must be used (rather than recomputing on the current
handful of samples) so the numbers match the full 500-design DrivAerML dataset
the paper was evaluated on.

Output layout (flat, as expected by RETO++/DrivAerML_test/dataloader.py):

    <output_dir>/11.pkl
    <output_dir>/110.pkl
    ...
    <output_dir>/normalization_scalars.pkl

Each ``<id>.pkl`` contains the fields consumed by ``dataloader.py``:

    x_surface, y_spressure, x_volume, y_velocity, y_wss, volume_cell_totalpcoeff

Usage:
    python process_data_DrivAerML.py \
        --input-dir  /Users/zhangbojun/ML_Turbulent/preprocess/DrivAerML/DrivAerML_run_10k \
        --output-dir /Users/zhangbojun/ML_Turbulent/preprocess/DrivAerML/DrivAerML_run_10k_pkl
"""

from __future__ import annotations

import argparse
import os
import pickle
import re
from pathlib import Path
from typing import Any

import numpy as np


SCALARS_FILENAME = "normalization_scalars.pkl"
SCHEMA_VERSION = "drivaerml-paper-scale-paper-stats-v1"

# Paper coordinate range (single scalar applied to all three XYZ axes).
PAPER_MIN = -40.0
PAPER_MAX = 80.0
PAPER_RANGE = PAPER_MAX - PAPER_MIN  # 120.0

# Fixed DrivAerML dataset statistics from RETO's DrivAerMLStats.
# The volume pressure coefficient field is stored as ``volume_cell_totalpcoeff``
# in this dataset; the paper normalizes the equivalent volume pressure field
# with the ``volume_pMeanTrim`` moments listed in DrivAerMLStats.
PAPER_STATS: dict[str, dict[str, tuple[float, ...]]] = {
    "y_spressure": {
        "mean": (-229.772,),
        "std": (269.345,),
    },
    "y_wss": {
        "mean": (-1.20054, 0.00149358, -0.0720107),
        "std": (2.07670, 1.35628, 1.11426),
    },
    "y_velocity": {
        "mean": (16.7909, -0.0382238, 0.407968),
        "std": (16.4115, 8.63614, 6.64996),
    },
    "volume_cell_totalpcoeff": {
        "mean": (0.171387,),
        "std": (0.500826,),
    },
}

# (source filename, output key, kind, components, required)
FIELD_SPECS: tuple[tuple[str, str, str, int, bool], ...] = (
    ("surface_position_vtp.npy", "x_surface", "coordinate", 3, True),
    ("surface_pressure.npy", "y_spressure", "physical", 1, True),
    ("surface_wallshearstress.npy", "y_wss", "physical", 3, True),
    ("volume_cell_position.npy", "x_volume", "coordinate", 3, True),
    ("volume_cell_velocity.npy", "y_velocity", "physical", 3, True),
    ("volume_cell_totalpcoeff.npy", "volume_cell_totalpcoeff", "physical", 1, False),
)

COORDINATE_FIELDS = ("x_surface", "x_volume")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert DrivAerML run_*/*.npy into normalized per-sample PKL files.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path(
            "/Users/zhangbojun/ML_Turbulent/preprocess/DrivAerML/DrivAerML_run_10k"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "/Users/zhangbojun/ML_Turbulent/preprocess/DrivAerML/DrivAerML_run_10k_pkl"
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def run_id(run_dir: Path) -> int:
    match = re.fullmatch(r"run_(\d+)", run_dir.name)
    if match is None:
        raise ValueError(f"Invalid run directory name: {run_dir.name}")
    return int(match.group(1))


def load_array(path: Path, components: int) -> np.ndarray:
    values = np.load(path, allow_pickle=False)
    if values.ndim == 1 and components == 1:
        values = values[:, None]
    if values.ndim != 2 or values.shape[1] != components:
        raise ValueError(
            f"{path}: expected shape (N,{components}), got {values.shape}"
        )
    if values.shape[0] == 0:
        raise ValueError(f"{path}: array is empty")
    if not np.isfinite(values).all():
        raise ValueError(f"{path}: array contains NaN or Inf")
    return np.asarray(values, dtype=np.float32)


def build_scalars(sample_ids: list[int]) -> dict[str, Any]:
    """Build normalization_scalars.pkl with paper coordinate + fixed stats."""
    target_min = np.full(3, PAPER_MIN, dtype=np.float32)
    target_max = np.full(3, PAPER_MAX, dtype=np.float32)
    target_range = np.full(3, PAPER_RANGE, dtype=np.float32)

    scalars: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "coordinate_fields": COORDINATE_FIELDS,
        "physical_fields": tuple(PAPER_STATS),
        "normalization": {
            "x_surface": "paper_minmax_40_80",
            "x_volume": "paper_minmax_40_80",
            **{name: "global_componentwise_mean_std" for name in PAPER_STATS},
        },
        "coordinate_normalization": "paper_minmax_40_80",
        "coordinate_normalization_note": (
            "Surface and volume XYZ share one scalar [-40, 80] range; "
            "stored as (raw+40)/120 and scaled by coordinate_scale=1000 at train time."
        ),
        "physical_normalization_note": (
            "Targets use the fixed DrivAerML dataset moments from "
            "RETO/preprocessors_DrivAerML/drivaerml_dataset.py (DrivAerMLStats)."
        ),
        "sample_ids": sorted(sample_ids),
        "num_samples": len(sample_ids),
    }

    # Coordinate statistics: both the legacy shared keys and the v2
    # field-specific surface/volume keys (dataloader.py reads both).
    for prefix in ("coords", "surface_coords", "volume_coords"):
        scalars[f"{prefix}_min"] = target_min
        scalars[f"{prefix}_max"] = target_max
        scalars[f"{prefix}_range"] = target_range

    # Fixed per-field target moments.
    for name, stats in PAPER_STATS.items():
        mean = np.asarray(stats["mean"], dtype=np.float32)
        std = np.asarray(stats["std"], dtype=np.float32)
        scalars[f"{name}_mean"] = mean
        scalars[f"{name}_std"] = std
        scalars[f"{name}_source"] = "DrivAerMLStats (paper fixed)"
    return scalars


def atomic_pickle_dump(value: Any, destination: Path) -> None:
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    try:
        with temporary.open("wb") as stream:
            pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def convert_run(run_dir: Path, sample_id: int) -> dict[str, Any]:
    arrays: dict[str, np.ndarray] = {}
    available_files: list[str] = []
    missing_required: list[str] = []

    for source_name, output_name, kind, components, required in FIELD_SPECS:
        source = run_dir / source_name
        if not source.is_file():
            if required:
                missing_required.append(source_name)
            continue
        values = load_array(source, components)
        available_files.append(source_name)
        if kind == "coordinate":
            values = ((values - PAPER_MIN) / PAPER_RANGE).astype(
                np.float32, copy=False
            )
        else:
            stats = PAPER_STATS[output_name]
            mean = np.asarray(stats["mean"], dtype=np.float32)
            std = np.asarray(stats["std"], dtype=np.float32)
            values = ((values - mean) / std).astype(np.float32, copy=False)
        arrays[output_name] = values

    # Validate alignment within each geometric group.
    surface_lengths = {
        len(arrays[name])
        for name in ("x_surface", "y_spressure", "y_wss")
        if name in arrays
    }
    volume_lengths = {
        len(arrays[name])
        for name in ("x_volume", "y_velocity", "volume_cell_totalpcoeff")
        if name in arrays
    }
    if len(surface_lengths) > 1:
        raise ValueError(f"{run_dir.name}: misaligned surface arrays {surface_lengths}")
    if len(volume_lengths) > 1:
        raise ValueError(f"{run_dir.name}: misaligned volume arrays {volume_lengths}")

    sample: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "sample_id": sample_id,
        "source_run": run_dir.name,
        "complete": not missing_required,
        "missing_required_files": tuple(missing_required),
        "normalization": {
            "x_surface": "paper_minmax_40_80",
            "x_volume": "paper_minmax_40_80",
            **{name: "global_componentwise_mean_std" for name in PAPER_STATS},
        },
    }
    sample.update(arrays)
    return sample


def main() -> int:
    args = parse_args()
    input_dir = args.input_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()

    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input directory not found: {input_dir}")
    if input_dir == output_dir:
        raise ValueError("Output directory must differ from input directory")

    run_dirs = sorted(input_dir.glob("run_*"), key=run_id)
    if not run_dirs:
        raise FileNotFoundError(f"No run_* directories found in {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(output_dir.glob("*.pkl"))
    if existing and not args.overwrite:
        raise FileExistsError(
            f"Output exists: {existing[0]}; pass --overwrite to replace"
        )
    if args.overwrite:
        for path in output_dir.glob("*.pkl"):
            path.unlink()
        for path in output_dir.glob("*.pkl.tmp"):
            path.unlink()

    print("=" * 72)
    print("DrivAerML preprocessing (paper scale + paper fixed stats)")
    print(f"Input directory : {input_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Run directories : {len(run_dirs)}")
    print(f"Coordinate scale: ({PAPER_MIN}, {PAPER_MAX}) -> [0,1], x1000 at train")
    print("Physical fields : fixed DrivAerMLStats (paper)")
    print("=" * 72)

    sample_ids: list[int] = []
    for position, run_dir in enumerate(run_dirs, start=1):
        if not list(run_dir.glob("*.npy")):
            print(f"[{position:>4}/{len(run_dirs)}] {run_dir.name}: empty, skipped")
            continue
        sample_id = run_id(run_dir)
        sample = convert_run(run_dir, sample_id)
        destination = output_dir / f"{sample_id}.pkl"
        atomic_pickle_dump(sample, destination)
        sample_ids.append(sample_id)
        fields = sum(1 for key in sample if isinstance(sample[key], np.ndarray))
        print(
            f"[{position:>4}/{len(run_dirs)}] {run_dir.name} -> {destination.name} "
            f"(fields={fields}, complete={sample['complete']})"
        )

    if not sample_ids:
        raise RuntimeError("No non-empty run directories were converted")

    scalars = build_scalars(sample_ids)
    scalars["data_dir"] = str(input_dir)
    scalars["output_dir"] = str(output_dir)
    atomic_pickle_dump(scalars, output_dir / SCALARS_FILENAME)

    print("=" * 72)
    print(f"Converted {len(sample_ids)} samples.")
    print(f"Scalars: {output_dir / SCALARS_FILENAME}")
    for name in ("y_spressure", "y_wss", "y_velocity", "volume_cell_totalpcoeff"):
        mean = scalars[f"{name}_mean"]
        std = scalars[f"{name}_std"]
        print(f"  {name:26s}: mean={mean} std={std}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
