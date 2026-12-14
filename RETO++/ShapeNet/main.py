from dataloader import canonical_task_name, create_data_loaders, task_shapes
from models.transolver_model import Model as Transolver_Model
from models.CANO import Model as CANO
from models.LinearAttnNeuralOperator import LinearAttentionNeuralOperator as LinearNO
from models.RETO_plus import Model as RETO_plus
from models.RETO_plus_v2 import Model as RETO_plus_v2
from models.RETO import Model as RETO
from models.SATO import Model as SATO


# from models.mlp import MLP as MLP_Model
# from models.figconv import FigConv_Model
# from models.figconv import Multi_grid_model

from utils.ml import train, test
from datetime import datetime

import os
import random
import torch
import argparse
import pickle
import numpy as np
import yaml
from pathlib import Path

# Load YAML defaults first. Explicit command-line arguments override them.
config_parser = argparse.ArgumentParser(add_help=False)
config_parser.add_argument('--config', type=str, default=None)
config_args, _ = config_parser.parse_known_args()
config = {}
if config_args.config:
    with open(config_args.config, 'r', encoding='utf-8') as config_file:
        config = yaml.safe_load(config_file) or {}


CONFIG_SECTIONS = (
    "experiment",
    "model",
    "attention",
    "position_encoding",
    "serialization",
    "checkpoint",
    "training",
    "data",
)


def flatten_config(raw_config):
    """Support categorized YAML while remaining compatible with flat files."""
    flat = {key: value for key, value in raw_config.items() if not isinstance(value, dict)}
    for section in CONFIG_SECTIONS:
        values = raw_config.get(section, {})
        if values is None:
            continue
        if not isinstance(values, dict):
            raise TypeError(f"YAML section {section!r} must be a mapping")
        flat.update(values)
    return flat


grouped_config = config
config = flatten_config(grouped_config)

parser = argparse.ArgumentParser(parents=[config_parser])
parser.set_defaults(**config)
parser.add_argument('--model_name', type=str, default=config.get('model_name', "transolver"))
parser.add_argument('--predicted_feature_name', type=str, default=config.get('predicted_feature_name', "pressure"))
parser.add_argument('--phase', type=str, default=config.get('phase', "train"), choices=["train", "restart_train", "test"])
parser.add_argument('--num_epochs', type=int, default=config.get('num_epochs', 500))
parser.add_argument('--eval_freq', type=int, default=config.get('eval_freq', 10))
parser.add_argument('--learning_rate', type=float, default=config.get('learning_rate', 2e-5))
parser.add_argument(
    '--training_protocol',
    type=str,
    default=config.get('training_protocol', 'adamw_cosine_warmup'),
    choices=[
        'adam_onecycle',
        'adamw_onecycle',
        'adamw_cosine_warmup',
        'adamw_plateau',
        'adamw_step',
    ],
)
parser.add_argument('--weight_decay', type=float, default=config.get('weight_decay', 1e-4))
parser.add_argument('--min_learning_rate', type=float, default=config.get('min_learning_rate', 1e-6))
parser.add_argument('--warmup_epochs', type=int, default=config.get('warmup_epochs', 10))
parser.add_argument('--warmup_start_factor', type=float, default=config.get('warmup_start_factor', 0.1))
parser.add_argument('--onecycle_pct_start', type=float, default=config.get('onecycle_pct_start', 0.3))
parser.add_argument('--onecycle_div_factor', type=float, default=config.get('onecycle_div_factor', 25.0))
parser.add_argument('--onecycle_final_div_factor', type=float, default=config.get('onecycle_final_div_factor', 1000.0))
parser.add_argument('--plateau_factor', type=float, default=config.get('plateau_factor', 0.5))
parser.add_argument('--plateau_patience', type=int, default=config.get('plateau_patience', 10))
parser.add_argument('--scheduler_step', type=int, default=config.get('scheduler_step', 30))
parser.add_argument('--scheduler_gamma', type=float, default=config.get('scheduler_gamma', 0.5))
parser.add_argument('--coordinate_scale', type=float, default=config.get('coordinate_scale', 1000.0))
parser.add_argument('--normalize', action=argparse.BooleanOptionalAction, default=config.get('normalize', True))
parser.add_argument('--use_coordinate_scale', action=argparse.BooleanOptionalAction, default=config.get('use_coordinate_scale', True))
parser.add_argument('--amp', action=argparse.BooleanOptionalAction, default=config.get('amp', False))
parser.add_argument('--pressure_weight', type=float, default=config.get('pressure_weight', 0.5))
parser.add_argument('--data_path', type=str, default=config.get('data_path', ""))
parser.add_argument('--vtk_data_path', type=str, default=config.get('vtk_data_path', ""))
parser.add_argument(
    '--selection_mode',
    type=str,
    choices=['first', 'random'],
    default=config.get('selection_mode', 'random'),
)
parser.add_argument('--selection_seed', type=int, default=config.get('selection_seed', 42))
parser.add_argument('--train_ratio', type=float, default=config.get('train_ratio', 0.8))
parser.add_argument('--val_ratio', type=float, default=config.get('val_ratio', 0.1))
parser.add_argument('--test_ratio', type=float, default=config.get('test_ratio', 0.1))
parser.add_argument('--batch_size', type=int, default=config.get('batch_size', 1))
parser.add_argument('--shuffle', action=argparse.BooleanOptionalAction, default=config.get('shuffle', True))
parser.add_argument('--exp', type=str, default=config.get('exp', "ShapeNet"))
parser.add_argument('--space_dim', type=int, default=config.get('space_dim', 7))
parser.add_argument('--out_dim', type=int, default=config.get('out_dim', 4))
parser.add_argument('--n_layers', type=int, default=config.get('n_layers', 8))
parser.add_argument('--n_hidden', type=int, default=config.get('n_hidden', 256))
parser.add_argument('--dropout', type=float, default=config.get('dropout', 0.0))
parser.add_argument('--n_head', type=int, default=config.get('n_head', 8))
parser.add_argument('--act', type=str, default=config.get('act', 'gelu'))
parser.add_argument('--mlp_ratio', type=float, default=config.get('mlp_ratio', 2.0))
parser.add_argument('--fun_dim', type=int, default=config.get('fun_dim', 0))
parser.add_argument('--key_ratio', type=int, default=config.get('key_ratio', 1))
parser.add_argument('--slice_num', type=int, default=config.get('slice_num', 64))
parser.add_argument('--ref', type=int, default=config.get('ref', 8))
parser.add_argument('--H', type=int, default=config.get('H', 85))
parser.add_argument('--W', type=int, default=config.get('W', 85))
parser.add_argument('--unified_pos', action=argparse.BooleanOptionalAction, default=config.get('unified_pos', False))
parser.add_argument('--isregular', action=argparse.BooleanOptionalAction, default=config.get('isregular', False))
parser.add_argument('--time_input', action=argparse.BooleanOptionalAction, default=config.get('time_input', False))
parser.add_argument('--patch_size', type=int, default=config.get('patch_size', 20))
parser.add_argument('--shift', type=int, default=config.get('shift', 2))
parser.add_argument('--n_iter', type=int, default=config.get('n_iter', 1))
parser.add_argument('--cluster_num', type=int, default=config.get('cluster_num', 64))
parser.add_argument('--cluster_temperature_init', type=float, default=config.get('cluster_temperature_init', 1.0))
parser.add_argument('--num_position_frequencies', type=int, default=config.get('num_position_frequencies', 6))
parser.add_argument('--sincos_max_wavelength', type=int, default=config.get('sincos_max_wavelength', 10000))
parser.add_argument('--rope_max_wavelength', type=int, default=config.get('rope_max_wavelength', 10000))
parser.add_argument('--checkpoint_segment_size', type=int, default=config.get('checkpoint_segment_size', 2))
parser.add_argument('--checkpoint_num_blocks', type=int, default=config.get('checkpoint_num_blocks', None))
parser.add_argument('--layer_scale_init', type=float, default=config.get('layer_scale_init', 0.1))
args = parser.parse_args()

# set the experiment settings
model_name = args.model_name
predicted_feature_name = args.predicted_feature_name
phase = args.phase

ts = datetime.now().strftime('%Y%m%d_%H%M')  # 整个实验共用一个时间戳
model_flag = (
    f"{model_name}_{predicted_feature_name}_{args.training_protocol}_{ts}"
)
num_epochs = args.num_epochs

save_path = Path(f"experiment_{args.exp}") / f"best_model_{model_flag}.pth"

def main():
    """
    Main function to run training and testing.
    """
    print("🚀 Starting VTK Data Processing Pipeline")
    if config_args.config:
        print(f"\n📋 Configuration: {config_args.config}")
        print(yaml.safe_dump(grouped_config, sort_keys=False, allow_unicode=True))

    # Create data loaders
    print("\n🔄 Creating data loaders...")

    DATA_PATH = args.data_path
    if not DATA_PATH.endswith(os.sep):
        DATA_PATH += os.sep

    # 动态扫描 DATA_PATH 下的样本文件，生成索引列表
    # 假设样本文件为 .pkl 格式，文件名（不含扩展名）即为索引
    sample_files = [f for f in os.listdir(DATA_PATH) if f.endswith('.pkl')]
    # 提取索引，假设文件名是纯数字
    ALL_INDEX = sorted([int(os.path.splitext(f)[0]) for f in sample_files
                        if os.path.splitext(f)[0].isdigit()])

    num_samples = len(ALL_INDEX)
    print(f"Total samples found in {DATA_PATH}: {num_samples}")
    if num_samples == 0:
        raise ValueError(f"No numbered sample pkl files found in {DATA_PATH}")

    ratios = (args.train_ratio, args.val_ratio, args.test_ratio)
    if any(ratio < 0.0 for ratio in ratios) or not np.isclose(sum(ratios), 1.0):
        raise ValueError(
            "train_ratio, val_ratio and test_ratio must be non-negative and "
            f"sum to 1, got {ratios}"
        )

    selected_indices = ALL_INDEX.copy()
    if args.selection_mode == 'random':
        random.Random(args.selection_seed).shuffle(selected_indices)

    train_count = int(num_samples * args.train_ratio)
    val_count = int(num_samples * args.val_ratio)
    TRAIN_index = selected_indices[:train_count]
    VAL_index = selected_indices[train_count:train_count + val_count]
    TEST_index = selected_indices[train_count + val_count:]
    if not TRAIN_index or not VAL_index or not TEST_index:
        raise ValueError(
            "Train, validation and test splits must all be non-empty; "
            f"got train={len(TRAIN_index)}, val={len(VAL_index)}, "
            f"test={len(TEST_index)} from {num_samples} samples"
        )
    print(
        f"Data split: mode={args.selection_mode}, seed={args.selection_seed}, "
        f"ratios={ratios}"
    )
    print(
        f"Train: {len(TRAIN_index)}, Val: {len(VAL_index)}, "
        f"Test: {len(TEST_index)}"
    )

    with open(DATA_PATH + "normalization_scalars.pkl", "rb") as f:
        normalization_scalars = pickle.load(f)
    with open(os.path.join(DATA_PATH, f"{ALL_INDEX[0]}.pkl"), "rb") as f:
        first_sample = pickle.load(f)
    task_name = canonical_task_name(predicted_feature_name)
    input_shape, target_shape = task_shapes(first_sample, predicted_feature_name)
    input_dim = int(input_shape[-1])
    output_dim = int(target_shape[-1])
    if args.space_dim != input_dim:
        raise ValueError(
            f"Task {task_name!r} provides {input_dim} input channels, but "
            f"YAML model.space_dim={args.space_dim}."
        )
    if args.out_dim != output_dim:
        raise ValueError(
            f"Task {task_name!r} provides {output_dim} target channels, but "
            f"YAML model.out_dim={args.out_dim}."
        )
    scalar_keys = {
        "combined": ("output_mean", "output_std", 4),
        "surface_pressure": ("y_spressure_mean", "y_spressure_std", 1),
        "volume_velocity": ("y_velocity_mean", "y_velocity_std", 3),
    }
    mean_key, std_key, components = scalar_keys[task_name]
    mean_shape = tuple(np.asarray(normalization_scalars.get(mean_key, [])).shape)
    std_shape = tuple(np.asarray(normalization_scalars.get(std_key, [])).shape)
    if mean_shape != (components,) or std_shape != (components,):
        raise ValueError(
            f"Task {task_name!r} requires {mean_key}/{std_key} with shape "
            f"({components},), got {mean_shape}/{std_shape}. Run "
            "preprocess/process_mlcfd_split.py first."
        )
    print(
        f"Task: {task_name} | input={input_shape} | target={target_shape} | "
        f"normalization={mean_key}/{std_key}"
    )
    if model_name in {"transolver_seg", "transolver_seg_v2", "SegLinearNO", "SegLinearNO_v2"}:
        if "seg_matrix" not in first_sample:
            raise ValueError(
                f"{model_name} requires seg_matrix, but the sample pickle does not contain it. "
                "Use LinearNO/transolver/RopeLinearNO or preprocess geometric partitions first."
            )
    train_loader, val_loader, test_loader, _ = create_data_loaders(
        DATA_PATH,
        batch_size=args.batch_size,
        train_index=TRAIN_index,
        val_index=VAL_index,
        test_index=TEST_index,
        shuffle=args.shuffle,
        predicted_feature_name=predicted_feature_name,
        vtk_data_path=args.vtk_data_path or None,
    )

    # Create model
    print("\n🏗️  Creating model...")
    if model_name == 'Transolver':
        model = Transolver_Model(
            space_dim=args.space_dim,
            out_dim=args.out_dim,
            n_layers=args.n_layers,
            n_hidden=args.n_hidden,
            dropout=args.dropout,
            n_head=args.n_head,
            act=args.act,
            mlp_ratio=args.mlp_ratio,
            fun_dim=args.fun_dim,
            slice_num=args.slice_num,
            ref=args.ref,
            unified_pos=args.unified_pos,
        )
    elif model_name == 'LinearNO':
        model = LinearNO(
            space_dim=args.space_dim,
            n_layers=args.n_layers,
            n_hidden=args.n_hidden,
            dropout=args.dropout,
            n_head=args.n_head,
            Time_Input=args.time_input,
            act=args.act,
            mlp_ratio=args.mlp_ratio,
            fun_dim=args.fun_dim,
            out_dim=args.out_dim,
            key_ratio=args.key_ratio,
            ref=args.ref,
            unified_pos=args.unified_pos,
            H=args.H,
            W=args.W,
            isregular=args.isregular,
        )
    elif model_name == 'CANO':
        model = CANO(
            space_dim=args.space_dim,
            n_layers=args.n_layers,
            n_hidden=args.n_hidden,
            dropout=args.dropout,
            n_head=args.n_head,
            Time_Input=args.time_input,
            act=args.act,
            mlp_ratio=args.mlp_ratio,
            fun_dim=args.fun_dim,
            out_dim=args.out_dim,
            key_ratio=args.key_ratio,
            ref=args.ref,
            unified_pos=args.unified_pos,
            H=args.H,
            W=args.W,
            isregular=args.isregular,
            cluster_num=args.cluster_num,
            checkpoint_segment_size=args.checkpoint_segment_size,
            layer_scale_init=args.layer_scale_init,
            cluster_temperature_init=args.cluster_temperature_init,
        )
    elif model_name == 'RETO_plus':
        model = RETO_plus(
            space_dim=args.space_dim,
            n_layers=args.n_layers,
            n_hidden=args.n_hidden,
            dropout=args.dropout,
            n_head=args.n_head,
            Time_Input=args.time_input,
            act=args.act,
            mlp_ratio=args.mlp_ratio,
            fun_dim=args.fun_dim,
            out_dim=args.out_dim,
            key_ratio=args.key_ratio,
            unified_pos=args.unified_pos,
            isregular=args.isregular,
            cluster_num=args.cluster_num,
            num_position_frequencies=args.num_position_frequencies,
            checkpoint_segment_size=args.checkpoint_segment_size,
            checkpoint_num_blocks=args.checkpoint_num_blocks,
            layer_scale_init=args.layer_scale_init,
            cluster_temperature_init=args.cluster_temperature_init,
        )
    elif model_name == 'RETO_plus_v2':
        model = RETO_plus_v2(
            space_dim=args.space_dim,
            n_layers=args.n_layers,
            n_hidden=args.n_hidden,
            dropout=args.dropout,
            n_head=args.n_head,
            Time_Input=args.time_input,
            act=args.act,
            mlp_ratio=args.mlp_ratio,
            fun_dim=args.fun_dim,
            out_dim=args.out_dim,
            key_ratio=args.key_ratio,
            ref=args.ref,
            unified_pos=args.unified_pos,
            isregular=args.isregular,
            cluster_num=args.cluster_num,
            num_position_frequencies=args.num_position_frequencies,
            checkpoint_segment_size=args.checkpoint_segment_size,
            checkpoint_num_blocks=args.checkpoint_num_blocks,
            layer_scale_init=args.layer_scale_init,
            cluster_temperature_init=args.cluster_temperature_init,
            sincos_max_wavelength=args.sincos_max_wavelength,
        )
    elif model_name == 'RETO':
        model = RETO(
            space_dim=args.space_dim,
            n_layers=args.n_layers,
            n_hidden=args.n_hidden,
            dropout=args.dropout,
            n_head=args.n_head,
            act=args.act,
            mlp_ratio=args.mlp_ratio,
            out_dim=args.out_dim,
            sincos_max_wavelength=args.sincos_max_wavelength,
            rope_max_wavelength=args.rope_max_wavelength,
            checkpoint_segment_size=args.checkpoint_segment_size,
            checkpoint_num_blocks=args.checkpoint_num_blocks,
        )
    elif model_name == 'SATO':
        model = SATO(
            space_dim=args.space_dim,
            n_layers=args.n_layers,
            n_hidden=args.n_hidden,
            dropout=args.dropout,
            n_head=args.n_head,
            act=args.act,
            mlp_ratio=args.mlp_ratio,
            fun_dim=args.fun_dim,
            slice_num=args.slice_num,
            patch_size=args.patch_size,
            shift=args.shift,
            n_iter=args.n_iter,
            out_dim=args.out_dim,
        )
    else:
        raise ValueError(f"Model name {model_name} not supported")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

    # load the pre-trained model if it exists
    if phase != 'restart_train':
        try:
            if os.path.exists("trained_models/best_model_{}.pth".format(model_flag)):
                # weights_only=False is safe here since we're loading our own trained models
                model.load_state_dict(
                    torch.load(
                        "trained_models/best_model_{}.pth".format(model_flag),
                        map_location=torch.device('cpu'),
                        weights_only=False
                    )
                )
                print("Loaded pre-trained model")
        except:
            print("No compatible pre-trained model found")

    # Training
    if phase == 'train' or phase == 'restart_train':
        print("\n🎯 Starting training...")
        history = train(
            model_name=model_name,
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            normalization_scalars=normalization_scalars,
            args = args,
            num_epochs=num_epochs,        # Increased epochs
            eval_freq=args.eval_freq,
            save_path=save_path,
            predicted_feature_name=predicted_feature_name
        )

    # Testing
    print("\n🧪 Starting testing...")
    print("\n Testing on test dataset...")
    _ = test(
        model_name=model_name,
        model=model,
        test_loader=test_loader,
        normalization_scalars=normalization_scalars,
        model_path=save_path,
        predicted_feature_name=predicted_feature_name,
        pressure_weight=args.pressure_weight,
        coordinate_scale=args.coordinate_scale,
        normalize=args.normalize,
        use_coordinate_scale=args.use_coordinate_scale,
        amp_enabled=args.amp,
    )
    print("\n✅ Pipeline completed!")


if __name__ == "__main__":
    main()
