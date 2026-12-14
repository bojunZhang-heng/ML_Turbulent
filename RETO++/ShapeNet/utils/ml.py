import os
import math

import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import GradScaler, autocast
from tqdm import tqdm

from dataloader import canonical_task_name
from SATO_dataset.Dataset import pos_to_order_inverse_index
from utils.drag_coefficient import calculate_cd


SEGMENTED_MODELS = {
    "transolver_seg",
    "transolver_seg_v2",
    "SegLinearNO",
    "SegLinearNO_v2",
}
SERIALIZED_MODELS = {"SATO"}


def scale_model_coordinates(model_input, coordinate_scale):
    """Scale only XYZ while preserving SDF, normals and other channels."""
    scale = float(coordinate_scale)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(
            f"coordinate_scale must be finite and positive, got {scale!r}"
        )
    scaled_input = model_input.clone()
    scaled_input[..., :3] *= scale
    return scaled_input


def coords_min_range(normalization_scalars, predicted_feature_name):
    """Return (coords_min, coords_range) used to denormalize the XYZ channels."""
    if normalization_scalars is None:
        return None, None
    task = canonical_task_name(predicted_feature_name)
    prefix = "volume_coords" if task == "volume_velocity" else "surface_coords"
    return (
        normalization_scalars.get(f"{prefix}_min"),
        normalization_scalars.get(f"{prefix}_range"),
    )


def resolve_model_coords(
    model_input,
    coords_min,
    coords_range,
    normalize=True,
    use_coordinate_scale=True,
    coordinate_scale=1000.0,
):
    """Denormalize (optional) and scale (optional) only the XYZ channels.

    - ``normalize=False`` reconstructs the original physical XYZ from the
      min-max statistics (``coords_min``/``coords_range``), leaving SDF and
      normal channels untouched.
    - ``use_coordinate_scale=True`` multiplies the XYZ by ``coordinate_scale``
      (e.g. 1000).
    """
    if not normalize and coords_min is not None and coords_range is not None:
        model_input = model_input.clone()
        cmin = torch.as_tensor(
            coords_min, device=model_input.device, dtype=model_input.dtype
        )
        crange = torch.as_tensor(
            coords_range, device=model_input.device, dtype=model_input.dtype
        )
        model_input[..., :3] = model_input[..., :3] * crange + cmin
    if use_coordinate_scale:
        model_input = scale_model_coordinates(model_input, coordinate_scale)
    return model_input


def prepare_model_input(
    model_name,
    model_input,
    coordinate_scale,
    normalize=True,
    use_coordinate_scale=True,
    coords_min=None,
    coords_range=None,
):
    """Create unscaled SATO orders before scaling XYZ for model input."""
    order = inverse = None
    if model_name in SERIALIZED_MODELS:
        serialization_coords = model_input[..., :3]
        order, inverse = pos_to_order_inverse_index(
            serialization_coords,
            model_input.device,
            tensor=True,
        )
    model_input = resolve_model_coords(
        model_input,
        coords_min,
        coords_range,
        normalize=normalize,
        use_coordinate_scale=use_coordinate_scale,
        coordinate_scale=coordinate_scale,
    )
    return model_input, order, inverse


def build_training_protocol(model, args, train_loader, num_epochs):
    """Build the optimizer and scheduler selected in the YAML file."""
    protocol = args.training_protocol
    learning_rate = float(args.learning_rate)
    weight_decay = float(args.weight_decay)
    min_learning_rate = float(args.min_learning_rate)

    if learning_rate <= 0.0:
        raise ValueError(f"learning_rate must be positive, got {learning_rate}")
    if weight_decay < 0.0:
        raise ValueError(f"weight_decay must be non-negative, got {weight_decay}")
    if not 0.0 <= min_learning_rate <= learning_rate:
        raise ValueError(
            "min_learning_rate must be between zero and learning_rate, got "
            f"{min_learning_rate} and {learning_rate}"
        )

    if protocol == "adam_onecycle":
        optimizer = optim.Adam(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=learning_rate,
            total_steps=max(1, len(train_loader) * num_epochs),
            pct_start=args.onecycle_pct_start,
            div_factor=args.onecycle_div_factor,
            final_div_factor=args.onecycle_final_div_factor,
        )
        step_mode = "batch"
    elif protocol in {
        "adamw_onecycle",
        "adamw_cosine_warmup",
        "adamw_plateau",
        "adamw_step",
    }:
        optimizer = optim.AdamW(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        if protocol == "adamw_onecycle":
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer,
                max_lr=learning_rate,
                total_steps=max(1, len(train_loader) * num_epochs),
                pct_start=args.onecycle_pct_start,
                div_factor=args.onecycle_div_factor,
                final_div_factor=args.onecycle_final_div_factor,
            )
            step_mode = "batch"
        elif protocol == "adamw_cosine_warmup":
            if not 0.0 < args.warmup_start_factor <= 1.0:
                raise ValueError("warmup_start_factor must be in (0, 1]")
            if not 0 <= args.warmup_epochs < num_epochs:
                raise ValueError(
                    "warmup_epochs must be non-negative and smaller than num_epochs"
                )
            min_factor = min_learning_rate / learning_rate

            def warmup_cosine_factor(epoch):
                if args.warmup_epochs and epoch < args.warmup_epochs:
                    progress = epoch / max(1, args.warmup_epochs)
                    return args.warmup_start_factor + (
                        1.0 - args.warmup_start_factor
                    ) * progress
                cosine_epochs = max(1, num_epochs - args.warmup_epochs)
                progress = min(
                    1.0,
                    (epoch - args.warmup_epochs) / cosine_epochs,
                )
                return min_factor + 0.5 * (1.0 - min_factor) * (
                    1.0 + math.cos(math.pi * progress)
                )

            scheduler = torch.optim.lr_scheduler.LambdaLR(
                optimizer, lr_lambda=warmup_cosine_factor
            )
            step_mode = "epoch"
        elif protocol == "adamw_plateau":
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="min",
                factor=args.plateau_factor,
                patience=args.plateau_patience,
                min_lr=min_learning_rate,
            )
            step_mode = "validation"
        else:
            if args.scheduler_step <= 0:
                raise ValueError("scheduler_step must be positive")
            if not 0.0 < args.scheduler_gamma <= 1.0:
                raise ValueError("scheduler_gamma must be in (0, 1]")
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer,
                step_size=args.scheduler_step,
                gamma=args.scheduler_gamma,
            )
            step_mode = "epoch"
    else:
        raise ValueError(f"Unsupported training protocol: {protocol}")

    return optimizer, scheduler, step_mode


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def configure_amp(device, amp_enabled=False):
    """Configure automatic mixed precision (AMP).

    ``amp_enabled`` is the master switch, driven by the yml ``training.amp``
    option through ``main.py``. It defaults to ``False`` so training runs in
    plain float32. When enabled on CUDA, bfloat16 is preferred and falls back
    to float16 with ``GradScaler``.
    """
    amp_enabled = bool(amp_enabled) and device.type == "cuda"
    if not amp_enabled:
        return False, torch.float32, GradScaler(device="cuda", enabled=False)

    amp_dtype = (
        torch.bfloat16
        if torch.cuda.is_bf16_supported()
        else torch.float16
    )
    scaler = GradScaler(
        device="cuda",
        enabled=amp_dtype == torch.float16,
    )
    return amp_enabled, amp_dtype, scaler


def register_mem_hooks(model):
    """Register temporary CUDA-memory hooks on leaf modules."""
    hooks = []
    layer_stats = []

    def make_hook(name):
        def hook(module, inputs, output):
            torch.cuda.synchronize()
            allocated_gb = torch.cuda.memory_allocated() / 1024**3
            if isinstance(output, torch.Tensor):
                output_shape = tuple(output.shape)
                output_mb = output.numel() * output.element_size() / 1024**2
            elif isinstance(output, (tuple, list)):
                output_shape = "tuple"
                output_mb = sum(
                    item.numel() * item.element_size() / 1024**2
                    for item in output
                    if isinstance(item, torch.Tensor)
                )
            else:
                output_shape = type(output).__name__
                output_mb = 0.0
            layer_stats.append(
                {
                    "name": name,
                    "module": module.__class__.__name__,
                    "output_shape": output_shape,
                    "output_mb": output_mb,
                    "allocated_gb": allocated_gb,
                }
            )

        return hook

    for name, module in model.named_modules():
        if not list(module.children()):
            hooks.append(module.register_forward_hook(make_hook(name)))
    return hooks, layer_stats


def remove_mem_hooks(hooks):
    for hook in hooks:
        hook.remove()


def print_mem_report(layer_stats, top_k=20):
    """Print the CUDA-memory report once, during the first training batch."""
    print("\n" + "=" * 100)
    print(f"{'layer':50s} {'module':18s} {'output_shape':22s} {'out_MB':>8s} {'alloc_GB':>9s}")
    print("-" * 100)
    for stat in layer_stats:
        print(
            f"{stat['name'][:50]:50s} {stat['module'][:18]:18s} "
            f"{str(stat['output_shape'])[:22]:22s} "
            f"{stat['output_mb']:>8.1f} {stat['allocated_gb']:>9.2f}"
        )
    print("\nLargest output tensors:")
    for stat in sorted(layer_stats, key=lambda item: -item["output_mb"])[:top_k]:
        print(
            f"  {stat['name'][:60]:60s} out={stat['output_mb']:>8.1f}MB "
            f"shape={stat['output_shape']} alloc={stat['allocated_gb']:.2f}GB"
        )
    print("=" * 100 + "\n")


def _unpack_batch(batch_data):
    if len(batch_data) == 6:
        return batch_data
    if len(batch_data) == 5:
        model_input, seg_matrix, target, surface_mask, sim_ids = batch_data
        return model_input, seg_matrix, target, surface_mask, sim_ids, [{} for _ in sim_ids]
    if len(batch_data) == 4:
        model_input, seg_matrix, target, sim_ids = batch_data
        surface_mask = torch.ones(target.shape[:-1], dtype=torch.bool)
        return model_input, seg_matrix, target, surface_mask, sim_ids, [{} for _ in sim_ids]
    raise ValueError(f"Unsupported batch format with {len(batch_data)} fields")


def _forward_model(
    model_name, model, model_input, seg_matrix, order=None, inverse=None
):
    if model_name == "Transolver":
        output = model(model_input)
    elif model_name in SEGMENTED_MODELS:
        output = model((model_input, seg_matrix))
    elif model_name == "SATO":
        output = model(model_input, order, inverse)
    elif model_name in ("LinearNO", "RopeLinearNO", "RopeLinearNO_v2", "RETO", "RETO_plus", "RETO_plus_v2", "CANO"):
        output = model(model_input)
    else:
        raise ValueError(f"Model name {model_name} not supported")
    if output.ndim == 2 and model_input.shape[0] == 1:
        output = output.unsqueeze(0)
    if output.ndim != 3:
        raise ValueError(f"Model output must have shape (B, N, C), got {tuple(output.shape)}")
    return output


def _physics_loss(output, target, surface_mask, pressure_weight):
    if output.shape != target.shape:
        raise ValueError(
            f"Model output shape {tuple(output.shape)} != target shape {tuple(target.shape)}. "
            "Check predicted_feature_name and model.out_dim."
        )
    if output.shape[-1] == 1:
        pressure_loss = nn.functional.mse_loss(output, target)
        return pressure_loss, output.new_zeros(()), pressure_loss
    if output.shape[-1] == 3:
        velocity_loss = nn.functional.mse_loss(output, target)
        return velocity_loss, velocity_loss, output.new_zeros(())
    if output.shape[-1] != 4:
        raise ValueError(
            f"Expected pressure (1), velocity (3), or [u,v,w,p] (4) output; "
            f"got {output.shape[-1]} channels"
        )
    if not surface_mask.any():
        raise ValueError("surface_mask contains no surface nodes")
    velocity_loss = nn.functional.mse_loss(output[..., :3], target[..., :3])
    pressure_loss = nn.functional.mse_loss(
        output[..., 3][surface_mask], target[..., 3][surface_mask]
    )
    total_loss = velocity_loss + pressure_weight * pressure_loss
    return total_loss, velocity_loss, pressure_loss


def _output_statistics(normalization_scalars, reference, predicted_feature_name):
    if normalization_scalars is None:
        raise ValueError("normalization_scalars.pkl is required for physical-scale metrics")
    task = canonical_task_name(predicted_feature_name)
    keys = {
        "combined": ("output_mean", "output_std"),
        "surface_pressure": ("y_spressure_mean", "y_spressure_std"),
        "volume_velocity": ("y_velocity_mean", "y_velocity_std"),
    }
    mean_key, std_key = keys[task]
    if mean_key not in normalization_scalars or std_key not in normalization_scalars:
        raise KeyError(
            f"normalization_scalars must contain {mean_key} and {std_key} "
            f"for task {task!r}"
        )
    mean = torch.as_tensor(
        normalization_scalars[mean_key], device=reference.device, dtype=reference.dtype
    )
    std = torch.as_tensor(
        normalization_scalars[std_key], device=reference.device, dtype=reference.dtype
    )
    expected_shape = (reference.shape[-1],)
    if tuple(mean.shape) != expected_shape or tuple(std.shape) != expected_shape:
        raise ValueError(
            f"Normalization shape mismatch: mean={tuple(mean.shape)}, "
            f"std={tuple(std.shape)}, expected={expected_shape}"
        )
    return mean, std


def denormalize_output(normalized, normalization_scalars, predicted_feature_name="p_and_v"):
    mean, std = _output_statistics(
        normalization_scalars, normalized, predicted_feature_name
    )
    return normalized * std + mean


def _relative_l2(predicted, target):
    denominator = torch.linalg.vector_norm(target).clamp_min(1e-12)
    return (torch.linalg.vector_norm(predicted - target) / denominator).item()


def _empty_metrics():
    return {
        "samples": 0,
        "velocity_relative_l2": 0.0,
        "pressure_relative_l2": 0.0,
        "cd_relative_error": 0.0,
        "velocity_rmse": 0.0,
        "pressure_rmse": 0.0,
        "velocity_samples": 0,
        "pressure_samples": 0,
        "cd_samples": 0,
    }


def _accumulate_physics_metrics(
    totals,
    output,
    target,
    surface_mask,
    metadata,
    normalization_scalars,
    predicted_feature_name,
):
    task = canonical_task_name(predicted_feature_name)
    output = denormalize_output(
        output.float(), normalization_scalars, predicted_feature_name
    )
    target = denormalize_output(
        target.float(), normalization_scalars, predicted_feature_name
    )
    for batch_index in range(output.shape[0]):
        pred_velocity = true_velocity = None
        pred_pressure = true_pressure = None
        surface_velocity_pred = surface_velocity_true = None
        if task == "combined":
            mask = surface_mask[batch_index]
            volume_mask = ~mask
            if not mask.any() or not volume_mask.any():
                raise ValueError("Combined task requires both volume and surface nodes")
            pred_velocity = output[batch_index, volume_mask, :3]
            true_velocity = target[batch_index, volume_mask, :3]
            pred_pressure = output[batch_index, mask, 3]
            true_pressure = target[batch_index, mask, 3]
            surface_velocity_pred = output[batch_index, mask, :3]
            surface_velocity_true = target[batch_index, mask, :3]
        elif task == "surface_pressure":
            pred_pressure = output[batch_index, :, 0]
            true_pressure = target[batch_index, :, 0]
            surface_velocity_pred = torch.zeros(
                (len(pred_pressure), 3), device=output.device, dtype=output.dtype
            )
            surface_velocity_true = torch.zeros_like(surface_velocity_pred)
        else:
            pred_velocity = output[batch_index, :, :3]
            true_velocity = target[batch_index, :, :3]

        if pred_velocity is not None:
            totals["velocity_relative_l2"] += _relative_l2(pred_velocity, true_velocity)
            totals["velocity_rmse"] += torch.sqrt(
                nn.functional.mse_loss(pred_velocity, true_velocity)
            ).item()
            totals["velocity_samples"] += 1
        if pred_pressure is not None:
            totals["pressure_relative_l2"] += _relative_l2(pred_pressure, true_pressure)
            totals["pressure_rmse"] += torch.sqrt(
                nn.functional.mse_loss(pred_pressure, true_pressure)
            ).item()
            totals["pressure_samples"] += 1
            pressure_path = metadata[batch_index].get("pressure_path")
            if pressure_path:
                pred_cd = calculate_cd(
                    pressure_path,
                    pred_pressure.detach().cpu().numpy(),
                    surface_velocity_pred.detach().cpu().numpy(),
                )
                true_cd = calculate_cd(
                    pressure_path,
                    true_pressure.detach().cpu().numpy(),
                    surface_velocity_true.detach().cpu().numpy(),
                )
                totals["cd_relative_error"] += abs(pred_cd - true_cd) / max(
                    abs(true_cd), 1e-12
                )
                totals["cd_samples"] += 1
        totals["samples"] += 1


def _average_metrics(totals):
    samples = totals["samples"]
    if samples == 0:
        raise ValueError("No samples were evaluated")
    velocity_samples = totals["velocity_samples"]
    pressure_samples = totals["pressure_samples"]
    cd_samples = totals["cd_samples"]
    return {
        "velocity_relative_l2": (
            totals["velocity_relative_l2"] / velocity_samples
            if velocity_samples else float("nan")
        ),
        "pressure_relative_l2": (
            totals["pressure_relative_l2"] / pressure_samples
            if pressure_samples else float("nan")
        ),
        "cd_relative_error": (
            totals["cd_relative_error"] / cd_samples if cd_samples else float("nan")
        ),
        "velocity_rmse": (
            totals["velocity_rmse"] / velocity_samples
            if velocity_samples else float("nan")
        ),
        "pressure_rmse": (
            totals["pressure_rmse"] / pressure_samples
            if pressure_samples else float("nan")
        ),
    }


@torch.no_grad()
def validate(
    model_name,
    model,
    data_loader,
    normalization_scalars,
    device,
    pressure_weight=0.5,
    description="Validation",
    collect_outputs=False,
    predicted_feature_name="p_and_v",
    coordinate_scale=1000.0,
    normalize=True,
    use_coordinate_scale=True,
    amp_enabled=False,
):
    model.eval()
    amp_enabled, amp_dtype, _ = configure_amp(device, amp_enabled=amp_enabled)
    coords_min, coords_range = coords_min_range(
        normalization_scalars, predicted_feature_name
    )
    loss_totals = {"loss": 0.0, "velocity_loss": 0.0, "pressure_loss": 0.0}
    physics_totals = _empty_metrics()
    predictions = {}
    targets = {}

    progress = tqdm(
        data_loader,
        desc=description,
        unit="batch",
        leave=False,
        dynamic_ncols=True,
        mininterval=0.5,
    )
    for batch_data in progress:
        model_input, seg_matrix, target, surface_mask, sim_ids, metadata = _unpack_batch(batch_data)
        model_input = model_input.to(device)
        model_input, order, inverse = prepare_model_input(
            model_name,
            model_input,
            coordinate_scale,
            normalize=normalize,
            use_coordinate_scale=use_coordinate_scale,
            coords_min=coords_min,
            coords_range=coords_range,
        )
        target = target.to(device)
        surface_mask = surface_mask.to(device)
        if model_name in SEGMENTED_MODELS:
            seg_matrix = seg_matrix.to(device)
        with autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            output = _forward_model(
                model_name, model, model_input, seg_matrix, order, inverse
            )
            loss, velocity_loss, pressure_loss = _physics_loss(
                output, target, surface_mask, pressure_weight
            )
        loss_totals["loss"] += loss.item()
        loss_totals["velocity_loss"] += velocity_loss.item()
        loss_totals["pressure_loss"] += pressure_loss.item()
        _accumulate_physics_metrics(
            physics_totals,
            output,
            target,
            surface_mask,
            metadata,
            normalization_scalars,
            predicted_feature_name,
        )
        if collect_outputs:
            output_denormalized = denormalize_output(
                output.float(), normalization_scalars, predicted_feature_name
            ).cpu()
            target_denormalized = denormalize_output(
                target.float(), normalization_scalars, predicted_feature_name
            ).cpu()
            for index, sim_id in enumerate(sim_ids):
                predictions[sim_id] = output_denormalized[index]
                targets[sim_id] = target_denormalized[index]
        progress.set_postfix(loss=f"{loss.item():.4e}")
    batch_count = len(data_loader)
    if batch_count == 0:
        raise ValueError(f"{description} loader is empty")
    results = {key: value / batch_count for key, value in loss_totals.items()}
    results.update(_average_metrics(physics_totals))
    if collect_outputs:
        results["predictions"] = predictions
        results["targets"] = targets
    return results


def _print_metrics(prefix, results):
    print(f"  {prefix} normalized loss: {results['loss']:.6e}")
    if not torch.isnan(torch.tensor(results["velocity_relative_l2"])):
        print(f"  {prefix} velocity relative L2: {results['velocity_relative_l2']:.6f}")
        print(f"  {prefix} velocity RMSE: {results['velocity_rmse']:.6e}")
    if not torch.isnan(torch.tensor(results["pressure_relative_l2"])):
        print(f"  {prefix} pressure relative L2: {results['pressure_relative_l2']:.6f}")
        print(f"  {prefix} pressure RMSE: {results['pressure_rmse']:.6e}")
    if not torch.isnan(torch.tensor(results["cd_relative_error"])):
        print(f"  {prefix} Cd relative error: {results['cd_relative_error']:.6f}")


def train(
    model_name,
    model,
    train_loader,
    val_loader,
    normalization_scalars,
    args,
    num_epochs=100,
    eval_freq=10,
    save_path="models/best_model.pth",
    predicted_feature_name="output",
):
    device = get_device()
    pressure_weight = getattr(args, "pressure_weight", 0.5)
    print(f"Using device: {device}")
    amp_enabled, amp_dtype, scaler = configure_amp(
        device, amp_enabled=getattr(args, "amp", False)
    )
    if amp_enabled:
        print(f"AMP enabled with dtype={amp_dtype}")
    else:
        print("AMP disabled (float32)")
    model = model.float().to(device)
    optimizer, lr_scheduler, scheduler_step_mode = build_training_protocol(
        model, args, train_loader, num_epochs
    )
    coordinate_scale = float(args.coordinate_scale)
    normalize = getattr(args, "normalize", True)
    use_coordinate_scale = getattr(args, "use_coordinate_scale", True)
    coords_min, coords_range = coords_min_range(
        normalization_scalars, predicted_feature_name
    )
    print(
        f"Coordinate scale: XYZ x {coordinate_scale:g}; "
        "SDF/normals unchanged; SATO serialization uses unscaled XYZ"
    )
    print(
        f"Training protocol: {args.training_protocol} "
        f"(optimizer={optimizer.__class__.__name__}, "
        f"scheduler={lr_scheduler.__class__.__name__}, "
        f"scheduler_step={scheduler_step_mode})"
    )
    os.makedirs(os.path.dirname(str(save_path)) or ".", exist_ok=True)
    history = {
        "train_loss": [],
        "train_velocity_loss": [],
        "train_pressure_loss": [],
        "val_loss": [],
        "val_velocity_relative_l2": [],
        "val_pressure_relative_l2": [],
        "val_cd_relative_error": [],
        "best_val_error": float("inf"),
    }
    memory_report_pending = device.type == "cuda"

    for epoch in range(num_epochs):
        model.train()
        train_totals = {"loss": 0.0, "velocity_loss": 0.0, "pressure_loss": 0.0}
        progress = tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{num_epochs} - Train",
            unit="batch",
            leave=False,
            dynamic_ncols=True,
            mininterval=0.5,
        )
        for batch_data in progress:
            model_input, seg_matrix, target, surface_mask, _, _ = _unpack_batch(batch_data)
            model_input = model_input.to(device)
            model_input, order, inverse = prepare_model_input(
                model_name,
                model_input,
                coordinate_scale,
                normalize=normalize,
                use_coordinate_scale=use_coordinate_scale,
                coords_min=coords_min,
                coords_range=coords_range,
            )
            target = target.to(device)
            surface_mask = surface_mask.to(device)
            if model_name in SEGMENTED_MODELS:
                seg_matrix = seg_matrix.to(device)
            optimizer.zero_grad(set_to_none=True)

            memory_hooks, memory_stats = [], []
            if memory_report_pending:
                torch.cuda.reset_peak_memory_stats(device)
                memory_hooks, memory_stats = register_mem_hooks(model)
            try:
                with autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    output = _forward_model(
                        model_name,
                        model,
                        model_input,
                        seg_matrix,
                        order,
                        inverse,
                    )
                    loss, velocity_loss, pressure_loss = _physics_loss(
                        output, target, surface_mask, pressure_weight
                    )
            except torch.OutOfMemoryError:
                if memory_report_pending:
                    print_mem_report(memory_stats)
                    remove_mem_hooks(memory_hooks)
                raise
            if memory_report_pending:
                print_mem_report(memory_stats)
                remove_mem_hooks(memory_hooks)
                memory_report_pending = False

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if scheduler_step_mode == "batch":
                lr_scheduler.step()
            train_totals["loss"] += loss.item()
            train_totals["velocity_loss"] += velocity_loss.item()
            train_totals["pressure_loss"] += pressure_loss.item()
            progress.set_postfix(
                loss=f"{loss.item():.3e}",
                velocity=f"{velocity_loss.item():.3e}",
                pressure=f"{pressure_loss.item():.3e}",
            )
        batch_count = len(train_loader)
        if batch_count == 0:
            raise ValueError("Training loader is empty")
        train_results = {key: value / batch_count for key, value in train_totals.items()}
        history["train_loss"].append(train_results["loss"])
        history["train_velocity_loss"].append(train_results["velocity_loss"])
        history["train_pressure_loss"].append(train_results["pressure_loss"])

        print(f"Epoch {epoch + 1}/{num_epochs} | LR={optimizer.param_groups[0]['lr']:.3e}")
        print(
            f"  Train normalized loss: {train_results['loss']:.6e} "
            f"(velocity={train_results['velocity_loss']:.6e}, "
            f"pressure={train_results['pressure_loss']:.6e})"
        )

        if epoch % eval_freq == 0 or epoch == num_epochs - 1:
            val_results = validate(
                model_name,
                model,
                val_loader,
                normalization_scalars,
                device,
                pressure_weight=pressure_weight,
                description=f"Epoch {epoch + 1}/{num_epochs} - Val",
                predicted_feature_name=predicted_feature_name,
                coordinate_scale=coordinate_scale,
                normalize=normalize,
                use_coordinate_scale=use_coordinate_scale,
                amp_enabled=amp_enabled,
            )
            history["val_loss"].append(val_results["loss"])
            history["val_velocity_relative_l2"].append(val_results["velocity_relative_l2"])
            history["val_pressure_relative_l2"].append(val_results["pressure_relative_l2"])
            history["val_cd_relative_error"].append(val_results["cd_relative_error"])
            task = canonical_task_name(predicted_feature_name)
            if task == "combined":
                selection_error = (
                    val_results["velocity_relative_l2"]
                    + val_results["pressure_relative_l2"]
                )
            elif task == "surface_pressure":
                selection_error = val_results["pressure_relative_l2"]
            else:
                selection_error = val_results["velocity_relative_l2"]
            _print_metrics("Val", val_results)
            if selection_error < history["best_val_error"]:
                history["best_val_error"] = selection_error
                torch.save(model.state_dict(), save_path)
                print(f"  New best model saved: {save_path}")
            if scheduler_step_mode == "validation":
                lr_scheduler.step(val_results["loss"])
        if scheduler_step_mode == "epoch":
            lr_scheduler.step()

    print(
        f"Training completed. Best physical relative L2 selection score: "
        f"{history['best_val_error']:.6f}"
    )
    return history


def test(
    model_name,
    model,
    test_loader,
    normalization_scalars,
    model_path="models/best_model.pth",
    predicted_feature_name="output",
    pressure_weight=0.5,
    coordinate_scale=1000.0,
    normalize=True,
    use_coordinate_scale=True,
    amp_enabled=False,
):
    device = get_device()
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        print(f"Loaded model from {model_path}")
    else:
        print(f"Warning: model file not found at {model_path}; testing current weights")
    model = model.float().to(device)
    results = validate(
        model_name,
        model,
        test_loader,
        normalization_scalars,
        device,
        pressure_weight=pressure_weight,
        description="Testing",
        collect_outputs=True,
        predicted_feature_name=predicted_feature_name,
        coordinate_scale=coordinate_scale,
        normalize=normalize,
        use_coordinate_scale=use_coordinate_scale,
        amp_enabled=amp_enabled,
    )
    print("Test Results (relative errors use denormalized physical values):")
    _print_metrics("Test", results)
    return results
