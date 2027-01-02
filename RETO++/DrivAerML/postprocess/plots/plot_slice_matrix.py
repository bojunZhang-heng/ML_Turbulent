#!/usr/bin/env python3
"""Extract Transolver slice allocation matrix A and plot its spatial maps.

For each attention block, Transolver computes softmax slice weights
``A = softmax(in_project_slice(x_mid) / temperature)`` of shape
``(B, heads, N, slice_num)``.  This script hooks ``Attn.in_project_slice``,
runs one test case forward, averages the weights over heads (or selects one
head), and draws a grid of per-slice spatial maps (8 x 8 for slice_num=64).

Example (run from the DrivAerML directory)
-------
    python postprocess/plots/plot_slice_matrix.py \
        --config config_Transolver_surface_pressure.yml \
        --checkpoint path/to/best_model.pth \
        --data-path /Users/.../drivaerML_N10k_surface_scale \
        --device cuda --block -1 --head 0

    # 对 head 求平均：省略 --head
"""

from __future__ import annotations

import argparse
import inspect
import sys
from pathlib import Path

import numpy as np
import torch

POSTPROCESS_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _path in (POSTPROCESS_ROOT, PROJECT_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from data_split import display_case_id, load_config, resolve_test_data
from dataloader import create_data_loaders
from inference import (
    DEFAULT_COORDINATE_SCALE,
    OUTPUT_COMPONENTS,
    _load_scalars,
    _unpack_batch,
    forward_model,
    select_device,
)
from model_registry import build_model, load_checkpoint
from plots.field_maps import clip_velocity_far_points, VELOCITY_TASKS
from plots.slice_matrix import plot_slice_matrix


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", type=Path, required=True, help="Training YAML")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Transolver checkpoint")
    parser.add_argument("--data-path", type=Path, default=None, help="Override YAML data path")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--case-id", default=None, help="Test case id; first test case if omitted")
    parser.add_argument("--block", type=int, default=0, help="Transolver block index (0-based)")
    parser.add_argument("--head", type=int, default=None, help="Head index; None averages over heads")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("postprocess_results/slice_matrix")
    )
    parser.add_argument("--cmap", default=None, help="Override colormap")
    parser.add_argument(
        "--vmax-percentile", type=float, default=None,
        help="Use this percentile of weights as vmax (default: max)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    raw_cfg, cfg = load_config(args.config)
    model_name = str(cfg.get("model_name", ""))
    if model_name != "Transolver":
        raise ValueError(f"This script only supports Transolver, got model_name={model_name!r}")
    task = str(cfg.get("predicted_feature_name", "surface_pressure")).lower()
    if task not in OUTPUT_COMPONENTS:
        raise ValueError(f"Unsupported task {task!r}")
    cfg = dict(cfg)
    cfg["out_dim"] = OUTPUT_COMPONENTS[task]
    coordinate_scale = float(cfg.get("coordinate_scale", DEFAULT_COORDINATE_SCALE))
    normalize = bool(cfg.get("normalize", True))
    use_coordinate_scale = bool(cfg.get("use_coordinate_scale", True))

    data_source, test_ids = resolve_test_data(raw_cfg, cfg, args.data_path)
    if not test_ids:
        raise ValueError("Reconstructed test split is empty")
    loader_kwargs = dict(
        batch_size=1, train_index=[], val_index=[], test_index=test_ids,
        shuffle=False, predicted_feature_name=task,
    )
    if "coordinate_only" in inspect.signature(create_data_loaders).parameters:
        loader_kwargs["coordinate_only"] = True
    _, _, loader, scalars = create_data_loaders(data_source, **loader_kwargs)
    if scalars is None:
        scalars = _load_scalars(data_source)
    if scalars is None:
        raise FileNotFoundError("normalization_scalars.pkl is required")

    device = select_device(args.device)
    model = build_model(model_name, cfg)
    load_checkpoint(model, args.checkpoint, expected_model_name=model_name)
    model = model.float().to(device).eval()

    num_blocks = len(model.blocks)
    if not -num_blocks <= args.block < num_blocks:
        raise ValueError(f"block index {args.block} out of range for {num_blocks} blocks")
    block_index = args.block % num_blocks

    captured = {}

    def _capture(module, inputs, output):
        # ``in_project_slice(x_mid)`` 输出 (B, H, N, G)，再按 temperature
        # 做 softmax 即得到 slice_weights；这里直接复算，避免误钩到同一
        # 个 softmax 模块在注意力里的第二次调用。
        attn = model.blocks[block_index].Attn
        weights = torch.softmax(output / attn.temperature, dim=-1)
        captured["slice_weights"] = weights.detach().float().cpu()

    handle = model.blocks[block_index].Attn.in_project_slice.register_forward_hook(
        _capture
    )

    target_id = None
    coords_np = None
    weights_full = None
    try:
        with torch.inference_mode():
            for batch in loader:
                coorf, raw_coords, seg_matrix, target, sim_ids = _unpack_batch(
                    batch, scalars, task
                )
                case_id = display_case_id(sim_ids[0])
                if args.case_id is not None and str(case_id) != str(args.case_id):
                    continue
                expected_space_dim = int(cfg.get("space_dim", coorf.shape[-1]))
                serialization_coords = coorf[..., :expected_space_dim].to(device)
                raw_coords_device = raw_coords.to(device)
                model_coords = (
                    serialization_coords
                    if normalize
                    else raw_coords_device[..., :expected_space_dim]
                )
                if use_coordinate_scale:
                    model_coords = model_coords * coordinate_scale
                coorf = model_coords
                captured.clear()
                _ = forward_model(
                    model_name, model, coorf, raw_coords_device,
                    serialization_coords, seg_matrix, cfg,
                )
                target_id = case_id
                coords_np = raw_coords[0].detach().cpu().numpy()
                weights_full = captured.get("slice_weights")
                break
    finally:
        handle.remove()

    if target_id is None or weights_full is None:
        raise RuntimeError(
            "No matching test case found, or slice weights were not captured."
        )

    # weights_full: (B, heads, N, G)
    weights_all = weights_full[0]  # (heads, N, G)
    if args.head is None:
        weights = weights_all.mean(dim=0)  # (N, G)
    else:
        weights = weights_all[args.head]
    weights_np = weights.detach().cpu().numpy()
    coords_np, weights_np = clip_velocity_far_points(
        coords_np, task in VELOCITY_TASKS, weights_np
    )

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"slice_matrix_{model_name}_block{block_index}_{target_id}".replace("/", "_")
    npz_path = out_dir / f"{stem}.npz"
    np.savez_compressed(npz_path, coords=coords_np, weights=weights_np)

    vmax = None
    if args.vmax_percentile is not None:
        vmax = float(np.nanpercentile(weights_np, args.vmax_percentile))
    kwargs = {}
    if args.cmap:
        kwargs["cmap"] = args.cmap
    png_path = out_dir / f"{stem}.png"
    plot_slice_matrix(coords_np, weights_np, png_path, vmax=vmax, **kwargs)

    print(
        f"case={target_id} block={block_index} heads={weights_all.shape[0]} "
        f"points={weights_np.shape[0]} slices={weights_np.shape[1]}"
    )
    print(f"npz : {npz_path.resolve()}")
    print(f"png : {png_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
