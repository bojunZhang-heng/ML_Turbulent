#!/usr/bin/env python3
"""Downsample raw DrivAerML run_*/npy point clouds from 100k to 10k.

The paper dataset in ``preprocess/DrivAerML/DrivAerML_run`` stores one NPY file
per field per run (``surface_position_vtp.npy``, ``surface_pressure.npy``,
``surface_wallshearstress.npy``, ``volume_cell_position.npy``,
``volume_cell_totalpcoeff.npy``, ``volume_cell_velocity.npy``), each with
100 000 points.

This script keeps the exact same ``run_<id>/*.npy`` layout and filenames and
only subsamples every point cloud to ``num_points`` points. Surface and volume
groups receive independent random indices so each field stays aligned with its
own coordinate array. Sampling is deterministic (seeded per sample).

Usage:
    python downsample_DrivAerML_run.py \
        --input-dir  /Users/zhangbojun/ML_Turbulent/preprocess/DrivAerML/DrivAerML_run \
        --output-dir /Users/zhangbojun/ML_Turbulent/preprocess/DrivAerML/DrivAerML_run_10k \
        --num-points 10000 --seed 42
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


SURFACE_FILES = (
    "surface_position_vtp.npy",
    "surface_pressure.npy",
    "surface_wallshearstress.npy",
)
VOLUME_FILES = (
    "volume_cell_position.npy",
    "volume_cell_totalpcoeff.npy",
    "volume_cell_velocity.npy",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Downsample raw DrivAerML run_*/npy point clouds.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path(
            "/Users/zhangbojun/ML_Turbulent/preprocess/DrivAerML/DrivAerML_run"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "/Users/zhangbojun/ML_Turbulent/preprocess/DrivAerML/DrivAerML_run_10k"
        ),
    )
    parser.add_argument("--num-points", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def run_id(run_dir: Path) -> int:
    return int(run_dir.name.split("_")[-1])


def sample_group(
    run_dir: Path,
    out_run: Path,
    files: tuple[str, ...],
    num_points: int,
    rng: np.random.Generator,
) -> None:
    """Subsample one aligned group (surface or volume) with shared indices."""
    coordinate_file = files[0]
    coord_path = run_dir / coordinate_file
    if not coord_path.is_file():
        return
    coordinates = np.load(coord_path)
    n_points = coordinates.shape[0]
    if n_points <= num_points:
        indices = np.arange(n_points, dtype=np.int64)
    else:
        indices = np.sort(
            rng.choice(n_points, size=num_points, replace=False)
        ).astype(np.int64, copy=False)
    for filename in files:
        source = run_dir / filename
        if not source.is_file():
            continue
        values = np.load(source)
        if values.shape[0] != n_points:
            raise ValueError(
                f"{source}: {values.shape[0]} points, expected {n_points} "
                f"(aligned with {coordinate_file})"
            )
        np.save(out_run / filename, values[indices])


def main() -> int:
    args = parse_args()
    if args.num_points <= 0:
        raise ValueError("--num-points must be positive")

    input_dir = args.input_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input directory not found: {input_dir}")
    if input_dir == output_dir:
        raise ValueError("Output directory must differ from input directory")

    run_dirs = sorted(input_dir.glob("run_*"), key=run_id)
    if not run_dirs:
        raise FileNotFoundError(f"No run_* directories found in {input_dir}")

    existing = sorted(output_dir.glob("run_*")) if output_dir.is_dir() else []
    if existing and not args.overwrite:
        raise FileExistsError(
            f"Output already contains {len(existing)} run directories; "
            "pass --overwrite to replace"
        )
    if args.overwrite and output_dir.is_dir():
        import shutil

        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("DrivAerML raw npy downsampling")
    print(f"Input directory : {input_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Target points   : {args.num_points}")
    print(f"Seed            : {args.seed}")
    print(f"Run directories : {len(run_dirs)}")
    print("=" * 72)

    # One deterministic child seed per run directory (sorted by run id).
    child_seeds = np.random.SeedSequence(args.seed).spawn(len(run_dirs))
    processed = 0
    skipped = 0
    for position, (run_dir, child_seed) in enumerate(zip(run_dirs, child_seeds), start=1):
        npy_files = list(run_dir.glob("*.npy"))
        if not npy_files:
            print(f"[{position:>4}/{len(run_dirs)}] {run_dir.name}: empty, skipped")
            skipped += 1
            continue
        out_run = output_dir / run_dir.name
        out_run.mkdir(parents=True, exist_ok=True)
        # A single generator draws surface then volume indices, mirroring the
        # existing PKL downsampler's sequential draw order.
        rng = np.random.default_rng(child_seed)
        sample_group(run_dir, out_run, SURFACE_FILES, args.num_points, rng)
        sample_group(run_dir, out_run, VOLUME_FILES, args.num_points, rng)
        processed += 1
        print(
            f"[{position:>4}/{len(run_dirs)}] {run_dir.name}: "
            f"{len(npy_files)} files -> 10k"
        )

    print("=" * 72)
    print(f"Processed: {processed} runs; skipped: {skipped} empty runs.")
    print(f"Output   : {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
