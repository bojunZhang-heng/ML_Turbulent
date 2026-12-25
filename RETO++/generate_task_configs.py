#!/usr/bin/env python3
"""Generate one training YAML per dataset, model, and supported field task."""

from __future__ import annotations

import copy
import argparse
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parent

DRIVAERSTAR_TRAINING_PROTOCOL_GUIDE = """\
  # 稳态场推荐测试顺序（从优先到补充）：
  # adamw_cosine_warmup -> adam_onecycle -> adamw_step -> adamw_plateau -> adamw_onecycle
  # 只需修改 training_protocol；未被选中协议的专用参数不会参与训练。
  #
  # 1. adamw_cosine_warmup（推荐默认）：
  #    learning_rate=1e-3，weight_decay=1e-4，min_learning_rate=1e-6。
  #    warmup_epochs 建议为总 epoch 的 2.5%-10%（200 epoch 可取 5-20，默认 10）；
  #    初期不稳定时增加 warmup_epochs 或降低 warmup_start_factor（默认 0.1）。
  # 2. adam_onecycle（Transolver/LinearNO 官方风格基线）：
  #    learning_rate 是峰值，建议搜索 3e-4、5e-4、1e-3；weight_decay 通常取 0。
  #    onecycle_pct_start 建议 0.1-0.3，onecycle_div_factor=25，
  #    onecycle_final_div_factor 建议 1e3-1e4。
  # 3. adamw_step（RETO/SATO 风格基线）：
  #    learning_rate=1e-3，weight_decay=1e-4；scheduler_step 按 epoch 计，
  #    200 epoch 建议 30-50，scheduler_gamma 建议 0.5-0.7。
  # 4. adamw_plateau（平台期明显时）：
  #    learning_rate=1e-3，weight_decay=1e-4，plateau_factor 建议 0.5-0.7；
  #    plateau_patience 按验证次数计，eval_freq=1 时建议 10-20，min_learning_rate=1e-6。
  # 5. adamw_onecycle（检验 AdamW 正则化）：
  #    OneCycle 参数与 adam_onecycle 相同；weight_decay 建议搜索 1e-5、1e-4、5e-4。
"""

DATASETS = {
    "DrivAerStar": {
        "models": (
            "Transolver",
            "LinearNO",
            "CANO",
            "RETO_plus",
            "RETO_plus_v2",
            "RETO",
            "SATO",
        ),
        "tasks": {
            "surface_pressure": 1,
            "volume_velocity": 3,
            "surface_wss": 3,
        },
    },
    "DrivAerML": {
        "models": (
            "Transolver",
            "LinearNO",
            "CANO",
            "RETO_plus",
            "RETO_plus_v2",
            "RETO",
            "LinearNO_se",
            "SATO",
        ),
        "tasks": {
            "surface_pressure": 1,
            "volume_velocity": 3,
            "surface_wss": 3,
        },
    },
    "DrivAerNet": {
        "models": (
            "Transolver",
            "LinearNO",
            "CANO",
            "RETO_plus",
            "RETO_plus_v2",
            "RETO",
            "SATO",
        ),
        "tasks": {"pressure": 1},
    },
    "ShapeNet": {
        "models": (
            "Transolver",
            "LinearNO",
            "CANO",
            "RETO_plus",
            "RETO_plus_v2",
            "RETO",
        ),
        "tasks": {
            "surface_pressure": 1,
            "volume_velocity": 3,
        },
    },
}


def load_base(dataset: str, model: str) -> dict:
    path = ROOT / dataset / f"config_{model}.yml"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing base configuration for a registered training model: {path}"
        )
    config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    for section in ("experiment", "model", "training", "data"):
        if not isinstance(config.get(section), dict):
            raise TypeError(f"{path}: section {section!r} must be a mapping")
    configured_name = str(config["experiment"].get("model_name", ""))
    if configured_name != model:
        raise ValueError(
            f"{path}: model_name={configured_name!r}, expected {model!r}"
        )
    return config


def task_config(dataset: str, model: str, task: str, out_dim: int) -> dict:
    config = copy.deepcopy(load_base(dataset, model))
    experiment = config["experiment"]
    model_config = config["model"]
    base_exp = str(experiment.get("exp", dataset))
    for suffix in ("surface_pressure", "volume_velocity", "surface_wss", "pressure"):
        if base_exp.endswith(f"_{suffix}"):
            base_exp = base_exp[: -(len(suffix) + 1)]
            break
    experiment["exp"] = f"{base_exp}_{task}"
    experiment["model_name"] = model
    experiment["predicted_feature_name"] = task
    model_config["space_dim"] = 3
    model_config["out_dim"] = out_dim
    return config


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate task YAML files from dataset base configurations."
    )
    parser.add_argument(
        "--dataset",
        action="append",
        choices=sorted(DATASETS),
        help="Generate only this dataset; repeat for multiple datasets.",
    )
    args = parser.parse_args()
    selected_datasets = args.dataset or list(DATASETS)

    generated = []
    for dataset in selected_datasets:
        spec = DATASETS[dataset]
        for model in spec["models"]:
            for task, out_dim in spec["tasks"].items():
                destination = ROOT / dataset / f"config_{model}_{task}.yml"
                header = (
                    f"# Auto-generated task configuration for {dataset}.\n"
                    f"# Model: {model}; task: {task}; input XYZ -> {out_dim} output channel(s).\n"
                    f"# Run from RETO++/{dataset}: python main.py --config {destination.name}\n\n"
                )
                body = yaml.safe_dump(
                    task_config(dataset, model, task, out_dim),
                    sort_keys=False,
                    allow_unicode=True,
                    default_flow_style=False,
                )
                if dataset == "DrivAerStar":
                    marker = "training:\n  training_protocol:"
                    if marker not in body:
                        raise ValueError(
                            f"{destination}: missing training_protocol in generated YAML"
                        )
                    body = body.replace(
                        marker,
                        "training:\n"
                        + DRIVAERSTAR_TRAINING_PROTOCOL_GUIDE
                        + "  training_protocol:",
                        1,
                    )
                destination.write_text(header + body, encoding="utf-8")
                generated.append(destination)
                print(f"[write] {destination.relative_to(ROOT)}")
    print(f"Generated {len(generated)} task configuration files.")


if __name__ == "__main__":
    main()
