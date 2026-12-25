#!/usr/bin/env python3
"""Only generate the ground-truth / prediction point-cloud comparison figure.

This is a slim version of ``evaluate_models.py``: it runs inference for the
given models and writes a single point-cloud figure (Ground Truth + each
model's prediction + absolute error) without any metric tables, CSVs or other
plots.

Usage examples
--------------
    # A single model
    python plot_pointcloud.py --config config_Transolver_surface_pressure.yml \
        --checkpoint path/to/best_model.pth --label Transolver

    # Multiple models
    python plot_pointcloud.py \
        --run GroundTruth config_A.yml ckpt_A.pth \
        --run Transolver  config_B.yml ckpt_B.pth \
        --run RETO        config_C.yml ckpt_C.pth

    # Or a runs-file
    python plot_pointcloud.py --runs-file runs.yml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_split import load_config
from inference import evaluate_run
from plots.field_maps import plot_field_comparison


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--run", nargs=3, action="append", metavar=("LABEL", "CONFIG", "CHECKPOINT"),
        help="Model label, YAML and checkpoint. Repeat this option to compare models.",
    )
    parser.add_argument(
        "--runs-file", type=Path, default=None,
        help="YAML/JSON manifest containing a runs list (label/config/checkpoint).",
    )
    parser.add_argument("--config", type=Path, help="Backward-compatible single-run YAML")
    parser.add_argument("--checkpoint", type=Path, help="Backward-compatible single-run checkpoint")
    parser.add_argument("--label", default=None, help="Label used with --config/--checkpoint")
    parser.add_argument("--output-dir", type=Path, default=Path("postprocess_results"))
    parser.add_argument("--data-path", type=Path, default=None, help="Override YAML data path for every run")
    parser.add_argument("--max-test-samples", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument(
        "--amp", action=argparse.BooleanOptionalAction, default=None,
        help="Override the YAML training.amp flag; None means use the YAML value.",
    )
    parser.add_argument("--plot-case-id", default=None, help="Case ID to plot (first case by default)")
    parser.add_argument("--save-predictions", action="store_true", help="Also dump per-case prediction .npz files")
    parser.add_argument(
        "--print-per-case",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Print per-case metrics during inference.",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.max_test_samples < 0:
        parser.error("--max-test-samples must be non-negative")
    if bool(args.config) != bool(args.checkpoint):
        parser.error("--config and --checkpoint must be supplied together")
    runs = list(args.run or [])
    if args.runs_file:
        import yaml

        manifest_path = args.runs_file.expanduser().resolve()
        manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
        manifest_runs = manifest if isinstance(manifest, list) else manifest.get("runs")
        if not isinstance(manifest_runs, list):
            parser.error("--runs-file must contain a list or a mapping with key 'runs'")
        for index, item in enumerate(manifest_runs, start=1):
            if not isinstance(item, dict):
                parser.error(f"runs-file entry {index} must be a mapping")
            try:
                label = str(item["label"])
                config = Path(item["config"])
                checkpoint = Path(item["checkpoint"])
            except KeyError as error:
                parser.error(f"runs-file entry {index} is missing {error.args[0]!r}")
            config = config if config.is_absolute() else manifest_path.parent / config
            checkpoint = checkpoint if checkpoint.is_absolute() else manifest_path.parent / checkpoint
            runs.append((label, str(config), str(checkpoint)))
    if args.config:
        runs.append((args.label or args.config.stem.replace("config_", ""), str(args.config), str(args.checkpoint)))
    if not runs:
        parser.error("provide at least one --run, or --config together with --checkpoint")
    labels = [run[0] for run in runs]
    if len(labels) != len(set(labels)):
        parser.error("every run LABEL must be unique")
    args.runs = [(label, Path(config), Path(checkpoint)) for label, config, checkpoint in runs]
    return args


def _print_json(title, value):
    print(f"\n{'=' * 24} {title} {'=' * 24}", flush=True)
    print(json.dumps(value, ensure_ascii=False, indent=2, default=str), flush=True)


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir = args.output_dir / "figures"

    cases = {}
    for label, config_path, checkpoint in args.runs:
        raw_cfg, cfg = load_config(config_path)
        _print_json(f"FLATTENED YAML: {label}", cfg)
        summary, rows, selected_case = evaluate_run(
            label, config_path, checkpoint, raw_cfg, cfg, args
        )
        if selected_case is None:
            print(f"[{label}] no case selected (empty test split or plot-case-id not found)")
            continue
        cases[label] = selected_case
        print(f"[{label}] case={selected_case['case_id']}, points={selected_case['truth'].shape[0]}")

    if not cases:
        raise RuntimeError("No model produced a selected case to plot")

    reference = next(iter(cases.values()))
    output = figure_dir / f"field_comparison_{reference['case_id'].replace('/', '_')}.png"
    plot_field_comparison(
        reference["case_id"],
        reference["coords"],
        reference["truth"],
        {label: cases[label]["prediction"] for label in cases},
        output,
    )
    print(f"\nPoint-cloud figure: {output.resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
