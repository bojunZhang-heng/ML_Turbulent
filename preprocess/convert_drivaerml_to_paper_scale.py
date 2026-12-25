#!/usr/bin/env python3
"""Re-normalize DrivAerML coordinates to the paper's shared (-40, 80) min-max scale.

The RETO paper normalizes *both* surface and volume positions with ONE scalar
range [-40, 80], scaled to [0, 1000]:

    normalized = (raw - (-40)) / (80 - (-40)) * 1000 = (raw + 40) / 120 * 1000

RETO++ stores coordinates in [0, 1] and applies the ``*1000`` at training time
via ``coordinate_scale=1000`` (utils/ml_SATO.py).  To reproduce the paper, this
script therefore stores:

    paper = (raw + 40) / 120          # in [0, 1]; ml_SATO then multiplies by 1000

so the model ends up seeing the exact paper coordinate range (surface
~[325, 367] after the *1000).

Physical fields (y_spressure / y_velocity / y_wss / volume_cell_totalpcoeff)
keep their mean-std normalization untouched.

Usage:
    python convert_drivaerml_to_paper_scale.py \
        --input-dir /Users/zhangbojun/ML_Turbulent/preprocess/DrivAerML/drivaerML_N10k_surface_scale \
        --output-dir /Users/zhangbojun/ML_Turbulent/preprocess/DrivAerML/DrivAerML_10k_paperSacle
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
COORDINATE_FIELDS = ("x_surface", "x_volume")
FIELD_PREFIXES = {
    "x_surface": "surface_coords",
    "x_volume": "volume_coords",
}

# The paper's shared coordinate range (single scalar, applied to all 3 axes).
PAPER_MIN = -40.0
PAPER_MAX = 80.0
PAPER_RANGE = PAPER_MAX - PAPER_MIN  # 120.0

SCHEMA_VERSION = "drivaerml-paper-scale-v1"
NORMALIZATION_TAG = "paper_minmax_40_80"


def vector3(value: Any, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if array.shape != (3,) or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain three finite values, got {array}")
    return array


def source_transform(scalars: dict[str, Any], field: str) -> tuple[np.ndarray, np.ndarray]:
    """Return the (min, range) used to de-normalize ``field`` back to physical."""
    prefix = FIELD_PREFIXES[field]
    min_key = f"{prefix}_min"
    range_key = f"{prefix}_range"
    if min_key in scalars and range_key in scalars:
        minimum = vector3(scalars[min_key], min_key)
        values_range = vector3(scalars[range_key], range_key)
    elif "coords_min" in scalars and "coords_range" in scalars:
        minimum = vector3(scalars["coords_min"], "coords_min")
        values_range = vector3(scalars["coords_range"], "coords_range")
    else:
        raise KeyError(
            f"Cannot reconstruct {field}: expected {min_key}/{range_key} "
            "or legacy coords_min/coords_range"
        )
    if np.any(values_range <= 0.0):
        raise ValueError(f"Invalid non-positive coordinate range for {field}")
    return minimum, values_range


def numbered_pkls(directory: Path) -> list[Path]:
    return sorted(
        (path for path in directory.glob("*.pkl") if path.stem.isdigit()),
        key=lambda path: int(path.stem),
    )


def load_pickle(path: Path) -> Any:
    with path.open("rb") as stream:
        return pickle.load(stream)


def atomic_pickle_dump(value: Any, destination: Path) -> None:
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    try:
        with temporary.open("wb") as stream:
            pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def recover_physical(
    normalized: np.ndarray, minimum: np.ndarray, values_range: np.ndarray, field: str, source: Path
) -> np.ndarray:
    values = np.asarray(normalized)
    if values.ndim != 2 or values.shape[1] != 3:
        raise ValueError(f"{source}: {field} must have shape (N,3), got {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError(f"{source}: {field} contains NaN or Inf")
    return values.astype(np.float64) * values_range + minimum


def apply_paper_scale(physical: np.ndarray) -> np.ndarray:
    return ((physical - PAPER_MIN) / PAPER_RANGE).astype(np.float32)


def migrate_directory(input_dir: Path, output_dir: Path, overwrite: bool) -> int:
    input_dir = input_dir.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input directory not found: {input_dir}")
    if input_dir == output_dir:
        raise ValueError("Output directory must differ from input directory")

    scalar_path = input_dir / SCALARS_FILENAME
    if not scalar_path.is_file():
        raise FileNotFoundError(f"Missing {scalar_path}")
    scalars = load_pickle(scalar_path)
    if not isinstance(scalars, dict):
        raise TypeError(f"{scalar_path}: expected a dictionary")

    paths = numbered_pkls(input_dir)
    if not paths:
        raise FileNotFoundError(f"No numbered PKL files found in {input_dir}")

    source_transforms = {field: source_transform(scalars, field) for field in COORDINATE_FIELDS}

    output_dir.mkdir(parents=True, exist_ok=True)
    destinations = [output_dir / path.name for path in paths]
    destinations.append(output_dir / SCALARS_FILENAME)
    existing = [path for path in destinations if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(f"Output exists: {existing[0]}; pass --overwrite to replace")
    if overwrite:
        for path in existing:
            path.unlink()
        for path in output_dir.glob("*.pkl.tmp"):
            path.unlink()

    print("=" * 72)
    print(f"Input directory  : {input_dir}")
    print(f"Output directory : {output_dir}")
    print(f"Samples          : {len(paths)}")
    print(f"Target min/max   : [{PAPER_MIN}, {PAPER_MAX}]  (range={PAPER_RANGE})")
    print(f"Stored as        : (raw - {PAPER_MIN}) / {PAPER_RANGE}  -> [0,1], x1000 at train")
    print("Physical fields  : copied unchanged (mean-std kept)")
    print("=" * 72)

    normalized_bounds = {field: {"min": np.inf, "max": -np.inf} for field in COORDINATE_FIELDS}
    for position, source in enumerate(paths, start=1):
        sample = load_pickle(source)
        if not isinstance(sample, dict):
            raise TypeError(f"{source}: expected a dictionary")

        result = sample.copy()
        for field in COORDINATE_FIELDS:
            if field not in sample:
                continue
            old_min, old_range = source_transforms[field]
            physical = recover_physical(sample[field], old_min, old_range, field, source)
            result[field] = apply_paper_scale(physical)
            normalized_bounds[field]["min"] = min(
                normalized_bounds[field]["min"], float(result[field].min())
            )
            normalized_bounds[field]["max"] = max(
                normalized_bounds[field]["max"], float(result[field].max())
            )

        # Preserve every non-coordinate array byte-for-byte; only retag coords.
        normalization = dict(sample.get("normalization", {}))
        normalization["x_surface"] = NORMALIZATION_TAG
        normalization["x_volume"] = NORMALIZATION_TAG
        result["normalization"] = normalization
        result["schema_version"] = SCHEMA_VERSION

        destination = output_dir / source.name
        atomic_pickle_dump(result, destination)
        print(f"[convert {position:>4}/{len(paths)}] {source.name}")

    # ---- update normalization_scalars.pkl ----
    output_scalars = copy.deepcopy(scalars)
    target_min = np.full(3, PAPER_MIN, dtype=np.float32)
    target_max = np.full(3, PAPER_MAX, dtype=np.float32)
    target_range = np.full(3, PAPER_RANGE, dtype=np.float32)
    for prefix in ("coords", "surface_coords", "volume_coords"):
        output_scalars[f"{prefix}_min"] = target_min
        output_scalars[f"{prefix}_max"] = target_max
        output_scalars[f"{prefix}_range"] = target_range

    output_scalars["schema_version"] = SCHEMA_VERSION
    output_scalars["coordinate_fields"] = COORDINATE_FIELDS
    output_scalars["coordinate_normalization"] = NORMALIZATION_TAG
    output_scalars["coordinate_normalization_note"] = (
        "Surface and volume XYZ share one scalar [-40, 80] range; "
        "stored as (raw+40)/120 and scaled by coordinate_scale=1000 at train time."
    )
    output_scalars["migrated_from_directory"] = str(input_dir)
    output_scalars["output_dir"] = str(output_dir)
    normalization = dict(output_scalars.get("normalization", {}))
    normalization.update({"x_surface": NORMALIZATION_TAG, "x_volume": NORMALIZATION_TAG})
    output_scalars["normalization"] = normalization

    atomic_pickle_dump(output_scalars, output_dir / SCALARS_FILENAME)
    print(f"Updated scalars   : {output_dir / SCALARS_FILENAME}")
    for field in COORDINATE_FIELDS:
        b = normalized_bounds[field]
        print(f"  {field:12s}: stored range [{b['min']:.4f}, {b['max']:.4f}]")
    print("Conversion complete.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Re-normalize DrivAerML surface/volume XYZ with the paper's "
            "single [-40, 80] min-max scale; physical fields are left untouched."
        ),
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
            "/Users/zhangbojun/ML_Turbulent/preprocess/DrivAerML/DrivAerML_10k_paperSacle"
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return migrate_directory(args.input_dir, args.output_dir, args.overwrite)


if __name__ == "__main__":
    raise SystemExit(main())
