#!/usr/bin/env python3
"""Re-normalize DrivAerNet (surface + CFD volume) with one surface-scale min-max.

This script reads the already-normalized DrivAerNet surface pickles
(``coor``/``normals``/``pressure`` or ``wss``) and the DrivAerNet-CFD volume
pickles (``x_volume``/``y_velocity``), recovers their *physical* coordinates,
then computes **one** dataset-wide min-max from the car-surface coordinates and
uses that single min-max for **both** coordinate sets.

Resulting convention:

    x_surface = (x_surface_physical - surface_min) / surface_range   # in [0, 1]
    x_volume  = (x_volume_physical  - surface_min) / surface_range   # may exceed [0, 1]

The car surface therefore lands inside ``[0, 1]`` while the far-field volume may
extend beyond it; the script never clips those values.  Physical fields
(pressure/wss and velocity) are kept unchanged at the array level because they
are already mean/std normalized by the source pipelines.

Why this matters: the legacy surface pipeline and the legacy CFD pipeline each
computed their own coordinate min-max, so a surface point and the volume cell
at the same physical location could map to different normalized coordinates.
This script removes that inconsistency by sharing a single surface-scale
min-max across both point sets.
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
SCHEMA_VERSION = "drivaernet-normalized-v4-surface-scale"
SURFACE_COORD_FIELD = "coor"
VOLUME_COORD_FIELD = "x_volume"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--surface-dir",
        type=Path,
        required=True,
        help="Directory of DrivAerNet surface pickles and their normalization_scalars.pkl.",
    )
    parser.add_argument(
        "--volume-dir",
        type=Path,
        required=True,
        help="Directory of DrivAerNet-CFD volume pickles and their normalization_scalars.pkl.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory that will receive the unified re-normalized pickles.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only the first N matched samples (for a smoke test).",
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
    """Accept a (3,) or (1, 3) min/max/range and return a flat float64 (3,)."""
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if array.shape != (3,):
        raise ValueError(f"{name} must contain three values, got shape {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains NaN or Inf")
    return array


def resolve_coord_transform(
    scalars: dict[str, Any],
    kind: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(minimum, range)`` that recovers physical coordinates.

    ``kind`` is ``"surface"`` or ``"volume"``.  The source pipelines use
    ``coords_min/coords_range`` for the surface and ``surface_coords_*`` (or a
    legacy ``coords_*``) for the volume.
    """
    candidates: list[tuple[str, str]] = []
    if kind == "surface":
        candidates = [("coords_min", "coords_range")]
    else:
        candidates = [
            ("surface_coords_min", "surface_coords_range"),
            ("coords_min", "coords_range"),
        ]
    for min_key, range_key in candidates:
        if min_key in scalars and range_key in scalars:
            minimum = vector3(scalars[min_key], min_key)
            values_range = vector3(scalars[range_key], range_key)
            if np.any(values_range <= 0.0):
                raise ValueError(f"{range_key} must be strictly positive")
            return minimum, values_range
    raise KeyError(
        f"Cannot recover {kind} coordinates from normalization scalars; "
        f"looked for {candidates}"
    )


def recover_coordinates(
    normalized: np.ndarray,
    minimum: np.ndarray,
    values_range: np.ndarray,
    field: str,
    source: Path,
) -> np.ndarray:
    values = np.asarray(normalized, dtype=np.float64)
    if values.ndim == 3 and values.shape[0] == 1:  # (1, N, C) -> (N, C)
        values = values[0]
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


def surface_physical_field(sample: dict[str, Any]) -> str | None:
    if "pressure" in sample:
        return "pressure"
    if "wss" in sample:
        return "wss"
    return None


def match_samples(
    surface_dir: Path,
    volume_dir: Path,
) -> list[tuple[int, Path, Path]]:
    surface_by_id = {int(path.stem): path for path in numbered_pickles(surface_dir)}
    volume_by_id = {int(path.stem): path for path in numbered_pickles(volume_dir)}
    common = sorted(set(surface_by_id) & set(volume_by_id))
    if not common:
        raise RuntimeError(
            "No sample IDs are shared between the surface and volume directories"
        )
    unmatched = sorted(set(surface_by_id) ^ set(volume_by_id))
    if unmatched:
        print(f"[warn] {len(unmatched)} samples exist in only one directory and are skipped")
    return [(sample_id, surface_by_id[sample_id], volume_by_id[sample_id]) for sample_id in common]


def collect_surface_minmax(
    pairs: list[tuple[int, Path, Path]],
    surface_transform: tuple[np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    minimum = np.full(3, np.inf, dtype=np.float64)
    maximum = np.full(3, -np.inf, dtype=np.float64)
    for position, (sample_id, surface_path, _volume_path) in enumerate(pairs, start=1):
        sample = load_pickle(surface_path)
        if not isinstance(sample, dict) or SURFACE_COORD_FIELD not in sample:
            raise ValueError(f"{surface_path}: missing {SURFACE_COORD_FIELD!r}")
        physical = recover_coordinates(
            sample[SURFACE_COORD_FIELD],
            *surface_transform,
            SURFACE_COORD_FIELD,
            surface_path,
        )
        minimum = np.minimum(minimum, physical.min(axis=0))
        maximum = np.maximum(maximum, physical.max(axis=0))
        print(f"[statistics {position:>4}/{len(pairs)}] surface {surface_path.name}")
    if not np.isfinite(minimum).all() or not np.isfinite(maximum).all():
        raise RuntimeError("No finite surface coordinates were found")
    return minimum, maximum


def build_scalars(
    surface_scalars: dict[str, Any],
    volume_scalars: dict[str, Any],
    surface_min: np.ndarray,
    surface_max: np.ndarray,
    surface_range: np.ndarray,
    surface_field: str,
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    scalars: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "coordinate_fields": (SURFACE_COORD_FIELD, VOLUME_COORD_FIELD),
        "coordinate_scale_policy": "surface_scale_for_surface_and_volume",
        "volume_coordinates_may_exceed_unit_interval": True,
        "normalization": {
            SURFACE_COORD_FIELD: "global_surface_minmax",
            VOLUME_COORD_FIELD: "global_surface_minmax",
        },
        "coordinate_normalization_scopes": {
            SURFACE_COORD_FIELD: {
                "statistics_prefix": "surface_coords",
                "population": "all DrivAerNet car-surface points",
            },
            VOLUME_COORD_FIELD: {
                "statistics_prefix": "surface_coords",
                "population": "car-surface points; volume values may exceed [0,1]",
            },
        },
        "samples": records,
        "num_samples": len(records),
        "source_surface_directory": str(surface_scalars.get("_dir", "")),
        "source_volume_directory": str(volume_scalars.get("_dir", "")),
    }
    # One single min-max stored under every compatible prefix.
    flat_min = surface_min.astype(np.float32)
    flat_max = surface_max.astype(np.float32)
    flat_range = surface_range.astype(np.float32)
    for prefix in ("coords", "surface_coords", "volume_coords"):
        scalars[f"{prefix}_min"] = flat_min.copy()
        scalars[f"{prefix}_max"] = flat_max.copy()
        scalars[f"{prefix}_range"] = flat_range.copy()
    # Physical-field statistics are copied verbatim from the source pipelines.
    if surface_field == "pressure":
        scalars["field_name"] = "pressure"
        scalars["field_components"] = 1
        for key in ("pressure_mean", "pressure_std"):
            if key in surface_scalars:
                scalars[key] = surface_scalars[key]
        if "pressure_mean" in surface_scalars:
            scalars["y_spressure_mean"] = np.asarray(
                surface_scalars["pressure_mean"], dtype=np.float32
            ).reshape(-1)
            scalars["y_spressure_std"] = np.asarray(
                surface_scalars["pressure_std"], dtype=np.float32
            ).reshape(-1)
    else:
        scalars["field_name"] = "wss"
        scalars["field_components"] = 3
        for key in ("wss_mean", "wss_std"):
            if key in surface_scalars:
                scalars[key] = surface_scalars[key]
    for key in ("y_velocity_mean", "y_velocity_std", "velocity_mean", "velocity_std"):
        if key in volume_scalars:
            scalars[key] = volume_scalars[key]
    return scalars


def convert_pair(
    sample_id: int,
    surface_path: Path,
    volume_path: Path,
    destination: Path,
    surface_transform: tuple[np.ndarray, np.ndarray],
    volume_transform: tuple[np.ndarray, np.ndarray],
    target_min: np.ndarray,
    target_range: np.ndarray,
) -> None:
    surface_sample = load_pickle(surface_path)
    if not isinstance(surface_sample, dict):
        raise TypeError(f"{surface_path}: expected a dictionary")
    volume_sample = load_pickle(volume_path)
    if not isinstance(volume_sample, dict):
        raise TypeError(f"{volume_path}: expected a dictionary")

    surface_physical = recover_coordinates(
        surface_sample[SURFACE_COORD_FIELD],
        *surface_transform,
        SURFACE_COORD_FIELD,
        surface_path,
    )
    volume_physical = recover_coordinates(
        volume_sample[VOLUME_COORD_FIELD],
        *volume_transform,
        VOLUME_COORD_FIELD,
        volume_path,
    )

    x_surface = normalize_coordinates(surface_physical, target_min, target_range)
    x_volume = normalize_coordinates(volume_physical, target_min, target_range)

    # Surface fields: keep everything except the coordinates, which are replaced.
    result: dict[str, Any] = dict(surface_sample)
    result[SURFACE_COORD_FIELD] = x_surface
    result["x_surface"] = x_surface
    field = surface_physical_field(surface_sample)
    if field == "pressure":
        result["y_spressure"] = np.asarray(surface_sample["pressure"], dtype=np.float32)
    elif field == "wss":
        result["y_wss"] = np.asarray(surface_sample["wss"], dtype=np.float32)

    # Volume fields.
    result[VOLUME_COORD_FIELD] = x_volume
    if "y_velocity" in volume_sample:
        velocity = np.asarray(volume_sample["y_velocity"], dtype=np.float32)
        if velocity.ndim == 3 and velocity.shape[0] == 1:
            velocity = velocity[0]
        result["y_velocity"] = velocity
    for key in ("volume_downsample_indices", "surface_downsample_indices"):
        if key in volume_sample and key not in result:
            result[key] = volume_sample[key]

    result["schema_version"] = SCHEMA_VERSION
    result["sample_id"] = sample_id
    result["normalization"] = {
        SURFACE_COORD_FIELD: "global_surface_minmax",
        VOLUME_COORD_FIELD: "global_surface_minmax",
    }
    result["metadata"] = {
        "surface_points": int(len(x_surface)),
        "volume_points": int(len(x_volume)),
        "surface_source": str(surface_path),
        "volume_source": str(volume_path),
        "coordinate_semantics": "surface_points_and_volume_points",
        "coordinate_normalization": "single surface-scale min-max",
    }
    atomic_pickle_dump(result, destination)


def verify_output(
    destination: Path,
    surface_path: Path,
    volume_path: Path,
) -> None:
    sample = load_pickle(destination)
    for field in (SURFACE_COORD_FIELD, VOLUME_COORD_FIELD):
        values = np.asarray(sample[field])
        if values.ndim != 2 or values.shape[1] != 3 or values.dtype != np.float32:
            raise RuntimeError(f"{destination}: invalid {field}")
        if not np.isfinite(values).all():
            raise RuntimeError(f"{destination}: {field} contains NaN or Inf")
    if np.any(sample[SURFACE_COORD_FIELD] < -1.0e-5) or np.any(
        sample[SURFACE_COORD_FIELD] > 1.0 + 1.0e-5
    ):
        raise RuntimeError(f"{destination}: surface coordinates outside [0,1]")
    # Physical arrays must match the sources byte-for-byte.
    source_surface = load_pickle(surface_path)
    source_volume = load_pickle(volume_path)
    field = surface_physical_field(source_surface)
    if field is not None and not np.array_equal(sample[field], source_surface[field]):
        raise RuntimeError(f"{destination}: surface {field} changed")
    source_velocity = np.asarray(source_volume.get("y_velocity"))
    if source_velocity.ndim == 3 and source_velocity.shape[0] == 1:
        source_velocity = source_velocity[0]
    if "y_velocity" in sample and not np.array_equal(sample["y_velocity"], source_velocity):
        raise RuntimeError(f"{destination}: y_velocity changed")


def main() -> int:
    args = parse_args()
    surface_dir = args.surface_dir.expanduser().resolve()
    volume_dir = args.volume_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if surface_dir == volume_dir:
        raise ValueError("--surface-dir and --volume-dir must differ")
    if output_dir in (surface_dir, volume_dir):
        raise ValueError("--output-dir must differ from the source directories")
    if not surface_dir.is_dir():
        raise NotADirectoryError(f"Surface directory not found: {surface_dir}")
    if not volume_dir.is_dir():
        raise NotADirectoryError(f"Volume directory not found: {volume_dir}")

    surface_scalar_path = surface_dir / SCALARS_FILENAME
    volume_scalar_path = volume_dir / SCALARS_FILENAME
    if not surface_scalar_path.is_file():
        raise FileNotFoundError(f"Missing {surface_scalar_path}")
    if not volume_scalar_path.is_file():
        raise FileNotFoundError(f"Missing {volume_scalar_path}")

    surface_scalars = load_pickle(surface_scalar_path)
    volume_scalars = load_pickle(volume_scalar_path)
    if not isinstance(surface_scalars, dict) or not isinstance(volume_scalars, dict):
        raise TypeError("normalization_scalars.pkl must contain a dictionary")
    surface_scalars["_dir"] = str(surface_dir)
    volume_scalars["_dir"] = str(volume_dir)

    pairs = match_samples(surface_dir, volume_dir)
    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("--limit must be positive")
        pairs = pairs[: args.limit]

    print("=" * 78)
    print("DrivAerNet unified surface-scale re-normalization")
    print(f"Surface directory : {surface_dir}")
    print(f"Volume directory  : {volume_dir}")
    print(f"Output directory  : {output_dir}")
    print(f"Matched samples   : {len(pairs)}")
    print("=" * 78)

    surface_transform = resolve_coord_transform(surface_scalars, "surface")
    volume_transform = resolve_coord_transform(volume_scalars, "volume")

    surface_min, surface_max = collect_surface_minmax(pairs, surface_transform)
    surface_range = surface_max - surface_min
    surface_range[surface_range <= np.finfo(np.float32).eps] = 1.0
    print(f"Surface minimum   : {surface_min}")
    print(f"Surface maximum   : {surface_max}")
    print(f"Surface range     : {surface_range}")

    output_dir.mkdir(parents=True, exist_ok=True)
    destinations = [output_dir / f"{sample_id}.pkl" for sample_id, _, _ in pairs]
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
    first_surface_field: str | None = None
    for position, (sample_id, surface_path, volume_path) in enumerate(pairs, start=1):
        started = time.monotonic()
        destination = output_dir / f"{sample_id}.pkl"
        convert_pair(
            sample_id,
            surface_path,
            volume_path,
            destination,
            surface_transform,
            volume_transform,
            surface_min,
            surface_range,
        )
        verify_output(destination, surface_path, volume_path)
        sample = load_pickle(destination)
        field = surface_physical_field(load_pickle(surface_path))
        first_surface_field = field
        records.append(
            {
                "sample_id": sample_id,
                "surface_points": int(len(sample[SURFACE_COORD_FIELD])),
                "volume_points": int(len(sample[VOLUME_COORD_FIELD])),
                "surface_source": str(surface_path),
                "volume_source": str(volume_path),
            }
        )
        print(
            f"[convert {position:>4}/{len(pairs)}] {sample_id} "
            f"surface={len(sample[SURFACE_COORD_FIELD])} "
            f"volume={len(sample[VOLUME_COORD_FIELD])} "
            f"{time.monotonic() - started:.2f}s"
        )

    scalars = build_scalars(
        surface_scalars,
        volume_scalars,
        surface_min,
        surface_max,
        surface_range,
        first_surface_field or "pressure",
        records,
    )
    scalars["output_dir"] = str(output_dir)
    atomic_pickle_dump(scalars, scalar_destination)
    print(f"Wrote normalization scalars: {scalar_destination}")
    print("Done. Source pickles were not modified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
