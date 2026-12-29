#!/usr/bin/env python3
"""Re-normalize DrivAerNet surface (and optionally CFD volume) with one shared
surface-scale min-max.

Reads the already-normalized DrivAerNet surface pickles (``coor``/``normals``/
``pressure`` or ``wss``) and, when provided, the DrivAerNet-CFD volume pickles
(``x_volume``/``y_velocity``).  It recovers their *physical* coordinates, then
computes **one** dataset-wide min-max from the car-surface coordinates and uses
that single min-max for **both** coordinate sets.

Resulting convention:

    x_surface = (x_surface_physical - surface_min) / surface_range   # in [0, 1]
    x_volume  = (x_volume_physical  - surface_min) / surface_range   # may exceed [0, 1]

The volume dataset is optional: if ``--volume-dir`` is omitted, the script
re-normalizes the surface dataset only.  Surface and volume samples are written
to **separate** user-specified output directories (``--surface-output-dir`` and
``--volume-output-dir``) while both share the same single surface-scale min-max.
Physical fields (pressure/wss and velocity) are kept unchanged at the array
level because they are already mean/std normalized by the source pipelines.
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
        default=None,
        help=(
            "Directory of DrivAerNet-CFD volume pickles and their "
            "normalization_scalars.pkl. Optional: omit it to re-normalize the "
            "surface dataset only."
        ),
    )
    parser.add_argument(
        "--surface-output-dir",
        type=Path,
        required=True,
        help="Directory that will receive the re-normalized surface pickles.",
    )
    parser.add_argument(
        "--volume-output-dir",
        type=Path,
        default=None,
        help=(
            "Directory that will receive the re-normalized volume pickles. "
            "Required when --volume-dir is provided; ignored otherwise."
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only the first N samples of each directory (for a smoke test).",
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
) -> tuple[np.ndarray, tuple[int, ...]]:
    """Recover physical coordinates, returning ``(physical (N,3), original_shape)``."""
    values = np.asarray(normalized, dtype=np.float64)
    original_shape = values.shape
    if values.ndim == 3 and values.shape[0] == 1:  # (1, N, C) -> (N, C)
        values = values[0]
    if values.ndim != 2 or values.shape[1] != 3:
        raise ValueError(f"{source}: {field} must have shape (N,3) or (1,N,3), got {original_shape}")
    if not np.isfinite(values).all():
        raise ValueError(f"{source}: {field} contains NaN or Inf")
    return values * values_range + minimum, original_shape


def normalize_coordinates(
    physical: np.ndarray,
    minimum: np.ndarray,
    values_range: np.ndarray,
    original_shape: tuple[int, ...],
) -> np.ndarray:
    normalized = ((physical - minimum) / values_range).astype(np.float32, copy=False)
    if len(original_shape) == 3:
        normalized = normalized.reshape(original_shape)
    return normalized


def surface_physical_field(sample: dict[str, Any]) -> str | None:
    if "pressure" in sample:
        return "pressure"
    if "wss" in sample:
        return "wss"
    return None


def collect_surface_minmax(
    paths: list[Path],
    surface_transform: tuple[np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    minimum = np.full(3, np.inf, dtype=np.float64)
    maximum = np.full(3, -np.inf, dtype=np.float64)
    for position, path in enumerate(paths, start=1):
        sample = load_pickle(path)
        if not isinstance(sample, dict) or SURFACE_COORD_FIELD not in sample:
            raise ValueError(f"{path}: missing {SURFACE_COORD_FIELD!r}")
        physical, _shape = recover_coordinates(
            sample[SURFACE_COORD_FIELD],
            *surface_transform,
            SURFACE_COORD_FIELD,
            path,
        )
        minimum = np.minimum(minimum, physical.min(axis=0))
        maximum = np.maximum(maximum, physical.max(axis=0))
        print(f"[statistics {position:>4}/{len(paths)}] surface {path.name}")
    if not np.isfinite(minimum).all() or not np.isfinite(maximum).all():
        raise RuntimeError("No finite surface coordinates were found")
    return minimum, maximum


def renormalize_surface_sample(
    source: Path,
    destination: Path,
    surface_transform: tuple[np.ndarray, np.ndarray],
    target_min: np.ndarray,
    target_range: np.ndarray,
) -> None:
    sample = load_pickle(source)
    if not isinstance(sample, dict):
        raise TypeError(f"{source}: expected a dictionary")
    if SURFACE_COORD_FIELD not in sample:
        raise ValueError(f"{source}: missing {SURFACE_COORD_FIELD!r}")
    physical, original_shape = recover_coordinates(
        sample[SURFACE_COORD_FIELD],
        *surface_transform,
        SURFACE_COORD_FIELD,
        source,
    )
    result = dict(sample)
    result[SURFACE_COORD_FIELD] = normalize_coordinates(
        physical, target_min, target_range, original_shape
    )
    result["schema_version"] = SCHEMA_VERSION
    result["normalization"] = {SURFACE_COORD_FIELD: "global_surface_minmax"}
    atomic_pickle_dump(result, destination)


def renormalize_volume_sample(
    source: Path,
    destination: Path,
    volume_transform: tuple[np.ndarray, np.ndarray],
    target_min: np.ndarray,
    target_range: np.ndarray,
) -> None:
    sample = load_pickle(source)
    if not isinstance(sample, dict):
        raise TypeError(f"{source}: expected a dictionary")
    if VOLUME_COORD_FIELD not in sample:
        raise ValueError(f"{source}: missing {VOLUME_COORD_FIELD!r}")
    physical, original_shape = recover_coordinates(
        sample[VOLUME_COORD_FIELD],
        *volume_transform,
        VOLUME_COORD_FIELD,
        source,
    )
    result = dict(sample)
    result[VOLUME_COORD_FIELD] = normalize_coordinates(
        physical, target_min, target_range, original_shape
    )
    result["schema_version"] = SCHEMA_VERSION
    result["normalization"] = {VOLUME_COORD_FIELD: "global_surface_minmax"}
    atomic_pickle_dump(result, destination)


def coordinate_scalars(
    surface_min: np.ndarray,
    surface_max: np.ndarray,
    surface_range: np.ndarray,
) -> dict[str, np.ndarray]:
    flat_min = surface_min.astype(np.float32)
    flat_max = surface_max.astype(np.float32)
    flat_range = surface_range.astype(np.float32)
    result: dict[str, np.ndarray] = {}
    for prefix in ("coords", "surface_coords", "volume_coords"):
        result[f"{prefix}_min"] = flat_min.copy()
        result[f"{prefix}_max"] = flat_max.copy()
        result[f"{prefix}_range"] = flat_range.copy()
    return result


def build_surface_scalars(
    surface_scalars: dict[str, Any],
    surface_min: np.ndarray,
    surface_max: np.ndarray,
    surface_range: np.ndarray,
    records: list[dict[str, Any]],
    surface_field: str,
) -> dict[str, Any]:
    scalars: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "coordinate_fields": (SURFACE_COORD_FIELD,),
        "coordinate_scale_policy": "surface_scale_for_surface_and_volume",
        "volume_coordinates_may_exceed_unit_interval": True,
        "normalization": {SURFACE_COORD_FIELD: "global_surface_minmax"},
        "samples": records,
        "num_samples": len(records),
    }
    scalars.update(coordinate_scalars(surface_min, surface_max, surface_range))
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
    return scalars


def build_volume_scalars(
    volume_scalars: dict[str, Any],
    surface_min: np.ndarray,
    surface_max: np.ndarray,
    surface_range: np.ndarray,
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    scalars: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "coordinate_fields": (VOLUME_COORD_FIELD,),
        "coordinate_scale_policy": "surface_scale_for_surface_and_volume",
        "volume_coordinates_may_exceed_unit_interval": True,
        "normalization": {VOLUME_COORD_FIELD: "global_surface_minmax"},
        "samples": records,
        "num_samples": len(records),
    }
    scalars.update(coordinate_scalars(surface_min, surface_max, surface_range))
    for key in ("y_velocity_mean", "y_velocity_std", "velocity_mean", "velocity_std"):
        if key in volume_scalars:
            scalars[key] = volume_scalars[key]
    return scalars


def prepare_output_dir(directory: Path, overwrite: bool, names: list[str]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    pending = [directory / name for name in names]
    pending.append(directory / SCALARS_FILENAME)
    existing = [path for path in pending if path.exists()]
    if existing and not overwrite:
        preview = ", ".join(str(path) for path in existing[:5])
        raise FileExistsError(f"Output exists; pass --overwrite to replace it: {preview}")
    if overwrite:
        for path in existing:
            path.unlink()
        for path in directory.glob("*.pkl.tmp"):
            path.unlink()


def verify_surface(source: Path, destination: Path) -> None:
    original = load_pickle(source)
    output = load_pickle(destination)
    values = output[SURFACE_COORD_FIELD]
    if values.ndim not in (2, 3) or values.shape[-1] != 3 or values.dtype != np.float32:
        raise RuntimeError(f"{destination}: invalid {SURFACE_COORD_FIELD}")
    if not np.isfinite(values).all():
        raise RuntimeError(f"{destination}: {SURFACE_COORD_FIELD} contains NaN or Inf")
    if np.any(values < -1.0e-5) or np.any(values > 1.0 + 1.0e-5):
        raise RuntimeError(f"{destination}: surface coordinates outside [0,1]")
    field = surface_physical_field(original)
    if field is not None and not np.array_equal(output[field], original[field]):
        raise RuntimeError(f"{destination}: surface {field} changed")


def verify_volume(source: Path, destination: Path) -> None:
    original = load_pickle(source)
    output = load_pickle(destination)
    values = output[VOLUME_COORD_FIELD]
    if values.ndim not in (2, 3) or values.shape[-1] != 3 or values.dtype != np.float32:
        raise RuntimeError(f"{destination}: invalid {VOLUME_COORD_FIELD}")
    if not np.isfinite(values).all():
        raise RuntimeError(f"{destination}: {VOLUME_COORD_FIELD} contains NaN or Inf")
    if "y_velocity" in original and not np.array_equal(
        output.get("y_velocity"), original["y_velocity"]
    ):
        raise RuntimeError(f"{destination}: y_velocity changed")


def main() -> int:
    args = parse_args()
    surface_dir = args.surface_dir.expanduser().resolve()
    volume_dir = args.volume_dir.expanduser().resolve() if args.volume_dir is not None else None
    surface_out_dir = args.surface_output_dir.expanduser().resolve()
    volume_out_dir = (
        args.volume_output_dir.expanduser().resolve()
        if args.volume_output_dir is not None
        else None
    )

    if volume_dir is None and volume_out_dir is not None:
        print("[warn] --volume-output-dir is ignored because --volume-dir was not provided")
        volume_out_dir = None
    if volume_dir is not None and volume_out_dir is None:
        raise ValueError("--volume-output-dir is required when --volume-dir is provided")

    if not surface_dir.is_dir():
        raise NotADirectoryError(f"Surface directory not found: {surface_dir}")
    if surface_dir == volume_dir:
        raise ValueError("--surface-dir and --volume-dir must differ")
    if volume_dir is not None and not volume_dir.is_dir():
        raise NotADirectoryError(f"Volume directory not found: {volume_dir}")
    if surface_out_dir in (surface_dir, volume_dir):
        raise ValueError("--surface-output-dir must differ from the source directories")
    if volume_out_dir is not None and volume_out_dir in (surface_dir, volume_dir):
        raise ValueError("--volume-output-dir must differ from the source directories")
    if volume_out_dir is not None and surface_out_dir == volume_out_dir:
        raise ValueError("--surface-output-dir and --volume-output-dir must differ")

    surface_scalar_path = surface_dir / SCALARS_FILENAME
    if not surface_scalar_path.is_file():
        raise FileNotFoundError(f"Missing {surface_scalar_path}")

    surface_scalars = load_pickle(surface_scalar_path)
    if not isinstance(surface_scalars, dict):
        raise TypeError("normalization_scalars.pkl must contain a dictionary")

    surface_paths = numbered_pickles(surface_dir)
    volume_paths: list[Path] = []
    if volume_dir is not None:
        volume_scalar_path = volume_dir / SCALARS_FILENAME
        if not volume_scalar_path.is_file():
            raise FileNotFoundError(f"Missing {volume_scalar_path}")
        volume_scalars = load_pickle(volume_scalar_path)
        if not isinstance(volume_scalars, dict):
            raise TypeError("normalization_scalars.pkl must contain a dictionary")
        volume_paths = numbered_pickles(volume_dir)
    else:
        volume_scalars: dict[str, Any] | None = None

    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("--limit must be positive")
        surface_paths = surface_paths[: args.limit]
        volume_paths = volume_paths[: args.limit]
    if not surface_paths:
        raise FileNotFoundError(f"No numbered pickles found in {surface_dir}")
    if volume_dir is not None and not volume_paths:
        raise FileNotFoundError(f"No numbered pickles found in {volume_dir}")

    print("=" * 78)
    print("DrivAerNet surface-scale re-normalization (separate surface/volume)")
    print(f"Surface directory : {surface_dir}")
    print(f"Surface output    : {surface_out_dir}")
    print(f"Surface samples   : {len(surface_paths)}")
    if volume_dir is not None:
        print(f"Volume directory  : {volume_dir}")
        print(f"Volume output     : {volume_out_dir}")
        print(f"Volume samples    : {len(volume_paths)}")
    else:
        print("Volume directory  : (none, surface-only mode)")
    print("=" * 78)

    surface_transform = resolve_coord_transform(surface_scalars, "surface")

    # The single min-max is derived from the car surface only.
    surface_min, surface_max = collect_surface_minmax(surface_paths, surface_transform)
    surface_range = surface_max - surface_min
    surface_range[surface_range <= np.finfo(np.float32).eps] = 1.0
    print(f"Surface minimum   : {surface_min}")
    print(f"Surface maximum   : {surface_max}")
    print(f"Surface range     : {surface_range}")

    prepare_output_dir(
        surface_out_dir, args.overwrite, [path.name for path in surface_paths]
    )
    if volume_dir is not None:
        prepare_output_dir(
            volume_out_dir, args.overwrite, [path.name for path in volume_paths]
        )

    surface_field: str | None = None
    surface_records: list[dict[str, Any]] = []
    for position, source in enumerate(surface_paths, start=1):
        started = time.monotonic()
        destination = surface_out_dir / source.name
        renormalize_surface_sample(
            source, destination, surface_transform, surface_min, surface_range
        )
        verify_surface(source, destination)
        sample = load_pickle(destination)
        surface_field = surface_physical_field(load_pickle(source))
        surface_records.append(
            {
                "sample_id": int(source.stem),
                "surface_points": int(len(sample[SURFACE_COORD_FIELD])),
                "source_pkl": str(source),
            }
        )
        print(
            f"[surface {position:>4}/{len(surface_paths)}] {source.name} "
            f"points={len(sample[SURFACE_COORD_FIELD])} "
            f"{time.monotonic() - started:.2f}s"
        )

    if volume_dir is not None:
        volume_transform = resolve_coord_transform(volume_scalars, "volume")
        volume_records: list[dict[str, Any]] = []
        for position, source in enumerate(volume_paths, start=1):
            started = time.monotonic()
            destination = volume_out_dir / source.name
            renormalize_volume_sample(
                source, destination, volume_transform, surface_min, surface_range
            )
            verify_volume(source, destination)
            sample = load_pickle(destination)
            points = int(np.asarray(sample[VOLUME_COORD_FIELD]).reshape(-1, 3).shape[0])
            volume_records.append(
                {
                    "sample_id": int(source.stem),
                    "volume_points": points,
                    "source_pkl": str(source),
                }
            )
            print(
                f"[volume  {position:>4}/{len(volume_paths)}] {source.name} "
                f"points={points} {time.monotonic() - started:.2f}s"
            )

    surface_scalars_out = build_surface_scalars(
        surface_scalars,
        surface_min,
        surface_max,
        surface_range,
        surface_records,
        surface_field or "pressure",
    )
    surface_scalars_out["source_dir"] = str(surface_dir)
    surface_scalars_out["output_dir"] = str(surface_out_dir)
    atomic_pickle_dump(surface_scalars_out, surface_out_dir / SCALARS_FILENAME)
    print(f"Wrote surface scalars: {surface_out_dir / SCALARS_FILENAME}")

    if volume_dir is not None:
        volume_scalars_out = build_volume_scalars(
            volume_scalars,
            surface_min,
            surface_max,
            surface_range,
            volume_records,
        )
        volume_scalars_out["source_dir"] = str(volume_dir)
        volume_scalars_out["output_dir"] = str(volume_out_dir)
        atomic_pickle_dump(volume_scalars_out, volume_out_dir / SCALARS_FILENAME)
        print(f"Wrote volume scalars : {volume_out_dir / SCALARS_FILENAME}")

    print("Done. Source pickles were not modified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
