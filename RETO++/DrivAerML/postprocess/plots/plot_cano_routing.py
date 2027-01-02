#!/usr/bin/env python3
"""Extract CANO's cross-attention routing A and plot its spatial maps.

CANO has no RoPE; its cluster-to-node cross-attention is
``A = softmax( clustered_q @ k^T * scale )`` with shape ``(B, heads, K, N)``,
where ``clustered_q`` is the content-query cluster centroid.  This script hooks
``attn`` (forward hook) to capture the pre-LN input ``x``, recomputes
``clustered_q`` and the cross-attention weights with the model's own methods,
averages over heads (or selects one head), and draws one panel per cluster.

This is the CANO counterpart of RETO_plus_v2's RoPE routing map, intended to be
placed side by side with ``plot_rope_routing.py``'s ``_routing_rope`` figure.

Example (run from the DrivAerML directory)
-------
    python postprocess/plots/plot_cano_routing.py \
        --config config_CANO_surface_pressure.yml \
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
from plots.rope_routing import plot_routing_map


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", type=Path, required=True, help="Training YAML")
    parser.add_argument("--checkpoint", type=Path, required=True, help="CANO checkpoint")
    parser.add_argument("--data-path", type=Path, default=None, help="Override YAML data path")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--case-id", default=None, help="Test case id; first test case if omitted")
    parser.add_argument("--block", type=int, default=0, help="CANO block index (0-based)")
    parser.add_argument("--head", type=int, default=None, help="Head index; None averages over heads")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("postprocess_results/cano_routing")
    )
    parser.add_argument("--cmap", default=None, help="Override routing colormap")
    parser.add_argument(
        "--vmax", type=float, default=None,
        help="Absolute vmax for the routing map (use the same value across models for a fair comparison)",
    )
    parser.add_argument(
        "--vmax-percentile", type=float, default=None,
        help="Percentile of routing attention as vmax (default: max)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    raw_cfg, cfg = load_config(args.config)
    model_name = str(cfg.get("model_name", ""))
    if model_name != "CANO":
        raise ValueError(f"This script only supports CANO, got model_name={model_name!r}")
    task = str(cfg.get("predicted_feature_name", "surface_pressure")).lower().strip()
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

    def _capture(module, args_, output):
        # CANO 的 ``ClusterAttention.forward(x)`` → args_ = (x,)
        x = args_[0]
        attn = module
        q, k, v = attn._project_qkv(x)
        cluster_assignment = attn._cluster_assignment(q)
        clustered_q = attn._aggregate_cluster_queries(cluster_assignment, q)
        logits = torch.einsum("bhkd,bhnd->bhkn", clustered_q, k) * attn.scale
        a_cano = torch.softmax(logits, dim=-1)  # (B, H, K, N)
        captured["routing_cano"] = a_cano.detach().float().cpu()

    handle = model.blocks[block_index].attn.register_forward_hook(_capture)

    target_id = None
    coords_np = None
    routing_full = None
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
                routing_full = captured.get("routing_cano")
                break
    finally:
        handle.remove()

    if target_id is None or routing_full is None:
        raise RuntimeError(
            "No matching test case found, or routing weights were not captured."
        )

    # routing_full: (B, heads, K, N)
    routing_all = routing_full[0]  # (heads, K, N)
    if args.head is None:
        routing = routing_all.mean(dim=0)  # (K, N)
    else:
        routing = routing_all[args.head]
    routing_np = routing.detach().cpu().numpy().T  # (N, K)
    coords_np, routing_np = clip_velocity_far_points(
        coords_np, task in VELOCITY_TASKS, routing_np
    )

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"cano_routing_{model_name}_block{block_index}_{target_id}".replace("/", "_")
    npz_path = out_dir / f"{stem}.npz"
    np.savez_compressed(npz_path, coords=coords_np, routing_cano=routing_np)

    vmax = None
    if args.vmax is not None:
        vmax = args.vmax
    elif args.vmax_percentile is not None:
        vmax = float(np.nanpercentile(routing_np, args.vmax_percentile))

    kwargs = {}
    if args.cmap:
        kwargs["cmap"] = args.cmap
    png_path = out_dir / f"{stem}_routing_cano.png"
    plot_routing_map(coords_np, routing_np, png_path, vmax=vmax, **kwargs)

    print(
        f"case={target_id} block={block_index} heads={routing_all.shape[0]} "
        f"points={routing_np.shape[0]} clusters={routing_np.shape[1]}"
    )
    print(
        f"routing max={routing_np.max():.3e}  "
        f"99th={np.nanpercentile(routing_np, 99):.3e}"
    )
    print(f"npz : {npz_path.resolve()}")
    print(f"png : {png_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
