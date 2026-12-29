#!/usr/bin/env python3
"""Re-normalize ShapeNet-Car MLCFD (surface + volume) with one surface-scale min-max.

Reads already-normalized ShapeNet/MLCFD pickles, recovers their physical
coordinates, then computes **one** dataset-wide min-max from the car-surface
coordinates and applies that single min-max to both the surface and the volume
coordinate sets.  This replaces the earlier split-field scheme that used two
independent min-max statistics for the surface and the volume.

    x_surface = (x_surface_physical - surface_min) / surface_range   # in [0, 1]
    x_volume  = (x_volume_physical  - surface_min) / surface_range   # may exceed [0, 1]

The combined 7-D input (``input``/``x``/``pos``) has its XYZ columns updated
consistently; SDF and unit normals are left unchanged.  Physical fields
(pressure and velocity) are already mean/std normalized and are copied
unchanged, byte-for-byte.

Both source layouts are accepted:

* ``mlcfd-shapenet-car-v2`` -- a single combined ``input``/``output`` array with
  a ``surface_mask``;
* ``mlcfd-split-fields-v3`` -- explicit ``x_surface``/``x_volume`` fields.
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
SCHEMA_VERSION = "shapenet-normalized-v4-surface-scale"
COORDINATE_FIELDS = ("x_surface", "x_volume")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Directory of ShapeNet/MLCFD pickles and their normalization_scalars.pkl.",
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


def resolve_coord_transform(scalars: dict[str, Any], kind: str) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(minimum, range)`` for ``surface``, ``volume`` or ``combined``."""
    if kind == "surface":
        candidates = [("surface_coords_min", "surface_coords_range"), ("coords_min", "coords_range")]
    elif kind == "volume":
        candidates = [("volume_coords_min", "volume_coords_range"), ("coords_min", "coords_range")]
    else:
        candidates = [("coords_min", "coords_range")]
    for min_key, range_key in candidates:
        if min_key in scalars and range_key in scalars:
            minimum = vector3(scalars[min_key], min_key)
            values_range = vector3(scalars[range_key], range_key)
            if np.any(values_range <= 0.0):
                raise ValueError(f"{range_key} must be strictly positive")
            return minimum, values_range
    raise KeyError(f"Cannot recover {kind} coordinates from normalization scalars")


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


def decode_coordinates(
    sample: dict[str, Any],
    scalars: dict[str, Any],
    path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(surface_physical, volume_physical, surface_mask)``."""
    mask = np.asarray(sample.get("surface_mask", sample.get("surf")), dtype=bool).reshape(-1)
    if not mask.any() or mask.all():
        raise ValueError(f"{path}: both surface and volume nodes are required")
    if "x_surface" in sample and "x_volume" in sample:
        surface_norm = sample["x_surface"]
        volume_norm = sample["x_volume"]
        surface_min, surface_range = resolve_coord_transform(scalars, "surface")
        volume_min, volume_range = resolve_coord_transform(scalars, "volume")
    else:
        combined = np.asarray(sample.get("input", sample.get("x")), dtype=np.float64)[:, :3]
        if combined.shape[0] != mask.shape[0]:
            raise ValueError(f"{path}: input and surface_mask are misaligned")
        combined_min, combined_range = resolve_coord_transform(scalars, "combined")
        surface_norm = combined[mask]
        volume_norm = combined[~mask]
        surface_min = volume_min = combined_min
        surface_range = volume_range = combined_range
    surface_physical = recover_coordinates(surface_norm, surface_min, surface_range, "x_surface", path)
    volume_physical = recover_coordinates(volume_norm, volume_min, volume_range, "x_volume", path)
    return surface_physical, volume_physical, mask


def decode_physical_fields(
    sample: dict[str, Any],
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Return ``(y_spressure, y_velocity, combined_output)`` (already normalized)."""
    if "y_spressure" in sample and "y_velocity" in sample:
        y_spressure = np.asarray(sample["y_spressure"], dtype=np.float32)
        y_velocity = np.asarray(sample["y_velocity"], dtype=np.float32)
        combined_output = np.asarray(sample.get("output", sample.get("y")), dtype=np.float32)
        return y_spressure, y_velocity, combined_output
    combined_output = np.asarray(sample.get("output", sample.get("y")), dtype=np.float32)
    if combined_output.ndim != 2 or combined_output.shape[1] != 4:
        raise ValueError(f"expected combined output (N,4), got {combined_output.shape}")
    y_velocity = combined_output[~mask, :3].astype(np.float32, copy=False)
    y_spressure = combined_output[mask, 3:4].astype(np.float32, copy=False)
    return y_spressure, y_velocity, combined_output


def collect_surface_minmax(
    paths: list[Path],
    scalars: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    minimum = np.full(3, np.inf, dtype=np.float64)
    maximum = np.full(3, -np.inf, dtype=np.float64)
    for position, path in enumerate(paths, start=1):
        sample = load_pickle(path)
        if not isinstance(sample, dict):
            raise TypeError(f"{path}: expected a dictionary")
        surface_physical, _volume_physical, _mask = decode_coordinates(sample, scalars, path)
        minimum = np.minimum(minimum, surface_physical.min(axis=0))
        maximum = np.maximum(maximum, surface_physical.max(axis=0))
        print(f"[statistics {position:>4}/{len(paths)}] {path.name}")
    if not np.isfinite(minimum).all() or not np.isfinite(maximum).all():
        raise RuntimeError("No finite surface coordinates were found")
    return minimum, maximum


def convert_sample(
    source: Path,
    destination: Path,
    scalars: dict[str, Any],
    target_min: np.ndarray,
    target_range: np.ndarray,
) -> None:
    sample = load_pickle(source)
    if not isinstance(sample, dict):
        raise TypeError(f"{source}: expected a dictionary")
    surface_physical, volume_physical, mask = decode_coordinates(sample, scalars, source)
    y_spressure, y_velocity, combined_output = decode_physical_fields(sample, mask)

    x_surface = normalize_coordinates(surface_physical, target_min, target_range)
    x_volume = normalize_coordinates(volume_physical, target_min, target_range)

    result = dict(sample)
    result["x_surface"] = x_surface
    result["x_volume"] = x_volume
    result["y_spressure"] = y_spressure
    result["y_velocity"] = y_velocity

    combined_input = np.asarray(sample.get("input", sample.get("x")), dtype=np.float32).copy()
    if combined_input.shape[0] != mask.shape[0] or combined_input.shape[1] != 7:
        raise ValueError(f"{source}: unexpected combined input shape {combined_input.shape}")
    combined_input[mask, :3] = x_surface
    combined_input[~mask, :3] = x_volume
    result["input"] = combined_input
    result["x"] = combined_input
    result["pos"] = combined_input[:, :3].copy()
    result["output"] = combined_output
    result["y"] = combined_output
    result["surface_mask"] = mask
    result["surf"] = mask

    result["schema_version"] = SCHEMA_VERSION
    normalization = dict(sample.get("normalization", {}))
    normalization["x_surface"] = "global_surface_minmax"
    normalization["x_volume"] = "global_surface_minmax"
    result["normalization"] = normalization
    metadata = dict(sample.get("metadata", {}))
    metadata["coordinate_normalization"] = "single surface-scale min-max"
    metadata["surface_points"] = int(mask.sum())
    metadata["volume_points"] = int((~mask).sum())
    result["metadata"] = metadata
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
    if len(output["x_surface"]) != len(output["y_spressure"]):
        raise RuntimeError(f"{destination}: surface fields misaligned")
    if len(output["x_volume"]) != len(output["y_velocity"]):
        raise RuntimeError(f"{destination}: volume fields misaligned")
    original_output = np.asarray(original.get("output", original.get("y")), dtype=np.float32)
    if not np.array_equal(original_output, output["output"]):
        raise RuntimeError(f"{destination}: physical output changed")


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
    normalization["x_surface"] = "global_surface_minmax"
    normalization["x_volume"] = "global_surface_minmax"
    scalars["normalization"] = normalization
    scalars["coordinate_normalization_scopes"] = {
        "x_surface": {
            "statistics_prefix": "surface_coords",
            "population": "all ShapeNet car-surface points",
        },
        "x_volume": {
            "statistics_prefix": "surface_coords",
            "population": "car-surface points; volume values may exceed [0,1]",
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
    print("ShapeNet (MLCFD) surface-scale re-normalization")
    print(f"Input directory  : {input_dir}")
    print(f"Output directory : {output_dir}")
    print(f"Samples          : {len(paths)}")
    print("=" * 78)

    surface_min, surface_max = collect_surface_minmax(paths, source_scalars)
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
        convert_sample(source, destination, source_scalars, surface_min, surface_range)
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
