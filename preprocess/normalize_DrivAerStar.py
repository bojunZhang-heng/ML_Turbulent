#!/usr/bin/env python3
"""Re-normalize DrivAerStar (surface + volume) with one surface-scale min-max.

Reads already-normalized DrivAerStar pickles (``x_surface``, ``y_spressure``,
``y_wss``, ``x_volume``, ``y_velocity``), recovers their physical coordinates,
then computes **one** dataset-wide min-max from the car-surface coordinates and
applies that single min-max to both the surface and volume coordinate sets.

    x_surface = (x_surface_physical - surface_min) / surface_range   # in [0, 1]
    x_volume  = (x_volume_physical  - surface_min) / surface_range   # may exceed [0, 1]

The car surface therefore stays inside ``[0, 1]`` while the far-field volume may
extend beyond it; no clipping is applied.  Physical fields (pressure, WSS and
velocity) are already mean/std normalized and are copied unchanged, so the
output is byte-for-byte identical for every non-coordinate array.

This script is idempotent: if the source already uses a single surface-scale
min-max, re-running it reproduces the same coordinates.
"""

from __future__ import annotations

import argparse
import os
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np


SCALARS_FILENAME = "normalization_scalars.pkl"
SCHEMA_VERSION = "drivaerstar-normalized-v4-surface-scale"
COORDINATE_FIELDS = ("x_surface", "x_volume")
PHYSICAL_FIELDS = ("y_spressure", "y_wss", "y_velocity")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Directory of DrivAerStar pickles and their normalization_scalars.pkl.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory that will receive the re-normalized pickles.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only the first N samples (for a smoke test).",
    )
    return parser.parse_args()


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


def numbered_pickles(directory: Path) -> list[Path]:
    paths = [path for path in directory.glob("*.pkl") if path.stem.isdigit()]
    return sorted(paths, key=lambda path: int(path.stem))


def vector3(value: Any, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if array.shape != (3,):
        raise ValueError(f"{name} must contain three values, got shape {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains NaN or Inf")
    return array


def resolve_coord_transform(scalars: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(minimum, range)`` from surface (or legacy shared) statistics."""
    for min_key, range_key in (
        ("surface_coords_min", "surface_coords_range"),
        ("coords_min", "coords_range"),
    ):
        if min_key in scalars and range_key in scalars:
            minimum = vector3(scalars[min_key], min_key)
            values_range = vector3(scalars[range_key], range_key)
            if np.any(values_range <= 0.0):
                raise ValueError(f"{range_key} must be strictly positive")
            return minimum, values_range
    raise KeyError("Cannot recover coordinates: expected surface_coords_* or coords_*")


def recover_coordinates(
    normalized: np.ndarray,
    minimum: np.ndarray,
    values_range: np.ndarray,
    field: str,
    source: Path,
) -> np.ndarray:
    values = np.asarray(normalized, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 3:
        raise ValueError(f"{source}: {field} must have shape (N,3), got {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError(f"{source}: {field} contains NaN or Inf")
    return values * values_range + minimum


def normalize_coordinates(
    physical: np.ndarray,
    minimum: np.ndarray,
    values_range: np.ndarray,
) -> np.ndarray:
    return ((physical - minimum) / values_range).astype(np.float32, copy=False)


def collect_surface_minmax(
    paths: list[Path],
    source_transform: tuple[np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    minimum = np.full(3, np.inf, dtype=np.float64)
    maximum = np.full(3, -np.inf, dtype=np.float64)
    for position, path in enumerate(paths, start=1):
        sample = load_pickle(path)
        if not isinstance(sample, dict) or "x_surface" not in sample:
            raise ValueError(f"{path}: missing 'x_surface'")
        physical = recover_coordinates(
            sample["x_surface"], *source_transform, "x_surface", path
        )
        minimum = np.minimum(minimum, physical.min(axis=0))
        maximum = np.maximum(maximum, physical.max(axis=0))
        print(f"[statistics {position:>4}/{len(paths)}] {path.name}")
    if not np.isfinite(minimum).all() or not np.isfinite(maximum).all():
        raise RuntimeError("No finite surface coordinates were found")
    return minimum, maximum


def convert_sample(
    source: Path,
    destination: Path,
    source_transform: tuple[np.ndarray, np.ndarray],
    target_min: np.ndarray,
    target_range: np.ndarray,
) -> None:
    sample = load_pickle(source)
    if not isinstance(sample, dict):
        raise TypeError(f"{source}: expected a dictionary")
    result = dict(sample)
    for field in COORDINATE_FIELDS:
        if field not in sample:
            raise ValueError(f"{source}: missing {field!r}")
        physical = recover_coordinates(sample[field], *source_transform, field, source)
        result[field] = normalize_coordinates(physical, target_min, target_range)
    result["schema_version"] = SCHEMA_VERSION
    normalization = dict(sample.get("normalization", {}))
    for field in COORDINATE_FIELDS:
        normalization[field] = "global_surface_minmax"
    result["normalization"] = normalization
    atomic_pickle_dump(result, destination)


def verify_output(source: Path, destination: Path) -> None:
    original = load_pickle(source)
    output = load_pickle(destination)
    for field in COORDINATE_FIELDS:
        values = output.get(field)
        if not isinstance(values, np.ndarray) or values.ndim != 2 or values.shape[1] != 3:
            raise RuntimeError(f"{destination}: invalid {field}")
        if values.dtype != np.float32 or not np.isfinite(values).all():
            raise RuntimeError(f"{destination}: bad dtype/values for {field}")
    if np.any(output["x_surface"] < -1.0e-5) or np.any(output["x_surface"] > 1.0 + 1.0e-5):
        raise RuntimeError(f"{destination}: x_surface outside [0,1]")
    for field in PHYSICAL_FIELDS:
        if field in original and not np.array_equal(original[field], output[field]):
            raise RuntimeError(f"{destination}: {field} changed")


def build_scalars(
    source_scalars: dict[str, Any],
    surface_min: np.ndarray,
    surface_max: np.ndarray,
    surface_range: np.ndarray,
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    scalars = dict(source_scalars)
    for key in ("coords_min", "coords_max", "coords_range"):
        scalars.pop(key, None)
    scalars["schema_version"] = SCHEMA_VERSION
    scalars["coordinate_fields"] = COORDINATE_FIELDS
    scalars["coordinate_scale_policy"] = "surface_scale_for_surface_and_volume"
    scalars["volume_coordinates_may_exceed_unit_interval"] = True
    flat_min = surface_min.astype(np.float32)
    flat_max = surface_max.astype(np.float32)
    flat_range = surface_range.astype(np.float32)
    for prefix in ("coords", "surface_coords", "volume_coords"):
        scalars[f"{prefix}_min"] = flat_min.copy()
        scalars[f"{prefix}_max"] = flat_max.copy()
        scalars[f"{prefix}_range"] = flat_range.copy()
    normalization = dict(scalars.get("normalization", {}))
    for field in COORDINATE_FIELDS:
        normalization[field] = "global_surface_minmax"
    scalars["normalization"] = normalization
    scalars["coordinate_normalization_scopes"] = {
        "x_surface": {
            "statistics_prefix": "surface_coords",
            "population": "all DrivAerStar car-surface cell centers",
        },
        "x_volume": {
            "statistics_prefix": "surface_coords",
            "population": "car-surface cell centers; volume values may exceed [0,1]",
        },
    }
    scalars["samples"] = records
    scalars["num_samples"] = len(records)
    return scalars


def main() -> int:
    args = parse_args()
    input_dir = args.input_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if input_dir == output_dir:
        raise ValueError("--output-dir must differ from --input-dir")
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input directory not found: {input_dir}")
    scalar_path = input_dir / SCALARS_FILENAME
    if not scalar_path.is_file():
        raise FileNotFoundError(f"Missing {scalar_path}")
    source_scalars = load_pickle(scalar_path)
    if not isinstance(source_scalars, dict):
        raise TypeError(f"{scalar_path}: expected a dictionary")

    paths = numbered_pickles(input_dir)
    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("--limit must be positive")
        paths = paths[: args.limit]
    if not paths:
        raise FileNotFoundError(f"No numbered pickles found in {input_dir}")

    print("=" * 78)
    print("DrivAerStar surface-scale re-normalization")
    print(f"Input directory  : {input_dir}")
    print(f"Output directory : {output_dir}")
    print(f"Samples          : {len(paths)}")
    print("=" * 78)

    source_transform = resolve_coord_transform(source_scalars)
    surface_min, surface_max = collect_surface_minmax(paths, source_transform)
    surface_range = surface_max - surface_min
    surface_range[surface_range <= np.finfo(np.float32).eps] = 1.0
    print(f"Surface minimum  : {surface_min}")
    print(f"Surface maximum  : {surface_max}")
    print(f"Surface range    : {surface_range}")

    output_dir.mkdir(parents=True, exist_ok=True)
    destinations = [output_dir / path.name for path in paths]
    scalar_destination = output_dir / SCALARS_FILENAME
    existing = [path for path in (*destinations, scalar_destination) if path.exists()]
    if existing and not args.overwrite:
        preview = ", ".join(str(path) for path in existing[:5])
        raise FileExistsError(f"Output exists; pass --overwrite to replace it: {preview}")
    if args.overwrite:
        for path in existing:
            path.unlink()
        for path in output_dir.glob("*.pkl.tmp"):
            path.unlink()

    records: list[dict[str, Any]] = []
    for position, source in enumerate(paths, start=1):
        started = time.monotonic()
        destination = output_dir / source.name
        convert_sample(source, destination, source_transform, surface_min, surface_range)
        verify_output(source, destination)
        sample = load_pickle(destination)
        records.append(
            {
                "sample_id": int(source.stem),
                "surface_points": int(len(sample["x_surface"])),
                "volume_points": int(len(sample["x_volume"])),
                "source_pkl": str(source),
            }
        )
        print(
            f"[convert {position:>4}/{len(paths)}] {source.name} "
            f"surface={len(sample['x_surface'])} volume={len(sample['x_volume'])} "
            f"{time.monotonic() - started:.2f}s"
        )

    scalars = build_scalars(source_scalars, surface_min, surface_max, surface_range, records)
    scalars["input_dir"] = str(input_dir)
    scalars["output_dir"] = str(output_dir)
    atomic_pickle_dump(scalars, scalar_destination)
    print(f"Wrote normalization scalars: {scalar_destination}")
    print("Done. Source pickles were not modified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
