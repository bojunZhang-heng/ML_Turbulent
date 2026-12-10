#!/usr/bin/env python3
"""DrivAerML ``run_<id>/*.npy`` dataset and loaders (RETO paper format).

This module mirrors ``RETO/preprocessors_DrivAerML`` and reads the raw NPY
files directly, applying the RETO paper's normalization on the fly:

  * coordinates -- the paper's shared scalar ``[-40, 80]`` range, stored as
    ``(raw + 40) / 120`` in ``[0, 1]``. RETO++ then multiplies by
    ``coordinate_scale=1000`` at model input (utils/ml_SATO.py), reproducing
    the paper's ``[0, 1000]`` scale.
  * physical fields -- the fixed ``DrivAerMLStats`` moments, per component
    ``(x - mean) / std``.

The official train/val/test split (``DrivAerMLDefaultSplitIDs``) is ported
verbatim from the RETO reference.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from dataloader import custom_collate_fn


# ---------------------------------------------------------------------------
# Fixed DrivAerML statistics (RETO/preprocessors_DrivAerML/drivaerml_dataset.py)
# ---------------------------------------------------------------------------
PAPER_POS_MIN = -40.0
PAPER_POS_MAX = 80.0
PAPER_POS_RANGE = PAPER_POS_MAX - PAPER_POS_MIN  # 120.0

PAPER_STATS: dict[str, dict[str, tuple[float, ...]]] = {
    "y_spressure": {"mean": (-229.772,), "std": (269.345,)},
    "y_wss": {
        "mean": (-1.20054, 0.00149358, -0.0720107),
        "std": (2.07670, 1.35628, 1.11426),
    },
    "y_velocity": {
        "mean": (16.7909, -0.0382238, 0.407968),
        "std": (16.4115, 8.63614, 6.64996),
    },
    # The paper's DrivAerMLStats carries `volume_pMeanTrim` moments, a different
    # physical field. Our data stores `volume_cell_totalpcoeff`, so we use its
    # own dataset moments here.
    "volume_cell_totalpcoeff": {"mean": (-0.27169785,), "std": (0.3380842,)},
}

# Official split (RETO DrivAerMLDefaultSplitIDs, ported verbatim).
DEFAULT_SPLIT_IDS: dict[str, set[int]] = {
    "train": {
        1, 2, 3, 5, 6, 7, 8, 9, 10, 13, 14, 15, 16, 17, 18, 21, 23, 25, 27, 28, 30, 31, 32, 33, 34, 35,
        36, 37, 39, 40, 42, 43, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 57, 58, 60, 61, 62, 63, 64, 65,
        67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90,
        91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 110, 111, 112, 113,
        114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 125, 126, 128, 129, 130, 131, 132, 134, 136,
        137, 138, 139, 140, 141, 143, 144, 145, 146, 147, 148, 149, 151, 152, 153, 154, 155, 156, 159,
        160, 161, 162, 163, 164, 166, 168, 169, 170, 171, 172, 174, 175, 176, 178, 179, 181, 182, 183,
        185, 186, 189, 190, 192, 193, 194, 195, 196, 198, 200, 201, 202, 204, 206, 209, 212, 213, 214,
        216, 217, 219, 220, 223, 224, 225, 227, 229, 230, 231, 232, 233, 235, 236, 237, 238, 239, 240,
        242, 243, 245, 246, 250, 251, 254, 255, 256, 257, 261, 262, 264, 265, 266, 267, 268, 269, 270,
        272, 273, 274, 276, 277, 278, 279, 281, 283, 285, 286, 287, 288, 289, 292, 293, 294, 296, 297,
        299, 300, 301, 302, 304, 305, 306, 307, 308, 309, 312, 313, 314, 315, 317, 318, 319, 320, 323,
        326, 327, 330, 331, 332, 333, 334, 335, 336, 338, 339, 340, 342, 343, 344, 345, 346, 347, 348,
        349, 351, 353, 355, 356, 357, 358, 359, 360, 361, 362, 363, 365, 366, 367, 368, 369, 371, 373,
        374, 375, 377, 379, 381, 383, 384, 385, 386, 388, 389, 391, 392, 393, 394, 395, 396, 397, 398,
        399, 402, 404, 406, 407, 408, 409, 411, 412, 414, 415, 417, 418, 419, 420, 421, 422, 425, 426,
        427, 430, 431, 432, 433, 434, 435, 437, 438, 439, 440, 443, 444, 445, 446, 448, 449, 450, 451,
        452, 453, 455, 456, 457, 458, 459, 460, 461, 462, 463, 464, 465, 466, 467, 468, 469, 470, 471,
        474, 475, 481, 482, 483, 485, 486, 488, 489, 490, 491, 492, 493, 494, 495, 496, 497, 498, 499,
    },
    "val": {
        4, 22, 56, 109, 150, 165, 177, 191, 228, 234, 241, 247, 252, 253, 260, 271, 275, 298, 303, 311,
        321, 324, 328, 341, 352, 380, 390, 401, 423, 441, 447, 454, 487,
    },
    "test": {
        11, 12, 19, 20, 24, 26, 29, 41, 55, 59, 108, 124, 127, 142, 173, 180, 187, 188, 197, 199, 205,
        207, 208, 210, 215, 222, 263, 280, 284, 290, 322, 337, 350, 354, 372, 382, 387, 405, 410, 424,
        428, 429, 436, 472,
    },
}

# source npy filename -> (output key, kind, components)
FIELD_SPECS: dict[str, tuple[str, str, int]] = {
    "surface_position_vtp.npy": ("x_surface", "coordinate", 3),
    "surface_pressure.npy": ("y_spressure", "physical", 1),
    "surface_wallshearstress.npy": ("y_wss", "physical", 3),
    "volume_cell_position.npy": ("x_volume", "coordinate", 3),
    "volume_cell_velocity.npy": ("y_velocity", "physical", 3),
    "volume_cell_totalpcoeff.npy": ("volume_cell_totalpcoeff", "physical", 1),
}

TASK_SPECS = {
    "surface_pressure": ("x_surface", "y_spressure"),
    "pressure": ("x_surface", "y_spressure"),
    "y_spressure": ("x_surface", "y_spressure"),
    "surface_wss": ("x_surface", "y_wss"),
    "wss": ("x_surface", "y_wss"),
    "y_wss": ("x_surface", "y_wss"),
    "volume_velocity": ("x_volume", "y_velocity"),
    "velocity": ("x_volume", "y_velocity"),
    "y_velocity": ("x_volume", "y_velocity"),
    "volume_totalpcoeff": ("x_volume", "volume_cell_totalpcoeff"),
    "totalpcoeff": ("x_volume", "volume_cell_totalpcoeff"),
    "volume_cell_totalpcoeff": ("x_volume", "volume_cell_totalpcoeff"),
}

# output key -> source npy filename
KEY_TO_FILE = {v[0]: k for k, v in FIELD_SPECS.items()}


def resolve_task(predicted_feature_name: str) -> tuple[str, str, str]:
    task = str(predicted_feature_name).strip().lower()
    if task not in TASK_SPECS:
        choices = ", ".join(sorted(TASK_SPECS))
        raise ValueError(f"Unknown DrivAerML task {predicted_feature_name!r}; choose one of: {choices}")
    input_key, target_key = TASK_SPECS[task]
    return task, input_key, target_key


def discover_npy_runs(root: str) -> list[int]:
    """Return sorted run ids that contain at least one NPY file."""
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"DrivAerML npy directory not found: {root}")
    runs = [
        int(d.name.split("_")[-1])
        for d in sorted(root.glob("run_*"))
        if d.is_dir() and any(d.glob("*.npy"))
    ]
    if not runs:
        raise FileNotFoundError(f"No run_* directories with NPY files found in {root}")
    return runs


def official_split(runs: list[int]) -> tuple[list[int], list[int], list[int]]:
    """Filter the official DrivAerMLDefaultSplitIDs to the available runs."""
    available = set(runs)
    train = sorted(DEFAULT_SPLIT_IDS["train"] & available)
    val = sorted(DEFAULT_SPLIT_IDS["val"] & available)
    test = sorted(DEFAULT_SPLIT_IDS["test"] & available)
    return train, val, test


def build_normalization_scalars() -> dict:
    """Return the metric-denormalization scalars for RETO++ (utils/metric.py)."""
    scalars: dict = {}
    for field, stats in PAPER_STATS.items():
        scalars[f"{field}_mean"] = np.asarray(stats["mean"], dtype=np.float32)
        scalars[f"{field}_std"] = np.asarray(stats["std"], dtype=np.float32)
    pos_min = np.full(3, PAPER_POS_MIN, dtype=np.float32)
    pos_range = np.full(3, PAPER_POS_RANGE, dtype=np.float32)
    for prefix in ("coords", "surface_coords", "volume_coords"):
        scalars[f"{prefix}_min"] = pos_min
        scalars[f"{prefix}_max"] = np.full(3, PAPER_POS_MAX, dtype=np.float32)
        scalars[f"{prefix}_range"] = pos_range
    return scalars


def load_coordinate(run_dir: Path, key: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (normalized_coords in [0,1], raw_coords) for a coordinate field."""
    values = np.load(run_dir / KEY_TO_FILE[key]).astype(np.float32)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or values.shape[1] != 3:
        raise ValueError(f"{key}: expected (N,3), got {values.shape}")
    raw = torch.from_numpy(values).contiguous()
    normalized = ((values - PAPER_POS_MIN) / PAPER_POS_RANGE).astype(np.float32)
    return torch.from_numpy(normalized).contiguous(), raw


def load_target(run_dir: Path, key: str) -> torch.Tensor:
    """Return a normalized physical field tensor."""
    values = np.load(run_dir / KEY_TO_FILE[key]).astype(np.float32)
    if values.ndim == 1:
        values = values[:, None]
    stats = PAPER_STATS[key]
    mean = np.asarray(stats["mean"], dtype=np.float32)
    std = np.asarray(stats["std"], dtype=np.float32)
    values = (values - mean) / std
    return torch.from_numpy(values).contiguous()


class DrivAerMLNpyDataset(Dataset):
    """Dataset reading ``run_<id>/*.npy`` and returning the RETO++ batch tuple."""

    def __init__(self, root: str, ids: list[int], predicted_feature_name: str = "surface_pressure"):
        self.root = Path(root).expanduser().resolve()
        self.ids = sorted(ids)
        self.task, self.input_key, self.target_key = resolve_task(predicted_feature_name)

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        run_id = self.ids[idx]
        run_dir = self.root / f"run_{run_id}"
        if not run_dir.is_dir():
            raise FileNotFoundError(f"Run directory not found: {run_dir}")

        input_file = run_dir / KEY_TO_FILE[self.input_key]
        target_file = run_dir / KEY_TO_FILE[self.target_key]
        if not input_file.is_file() or not target_file.is_file():
            raise FileNotFoundError(
                f"{run_dir.name} is missing {self.input_key!r} or {self.target_key!r}"
            )

        coorf, raw_coords = load_coordinate(run_dir, self.input_key)
        target = load_target(run_dir, self.target_key)
        seg_matrix = torch.zeros((1, coorf.shape[0]), dtype=torch.float32)
        return coorf, raw_coords, seg_matrix, target, run_id


def create_npy_data_loaders(
    root: str,
    predicted_feature_name: str,
    batch_size: int = 1,
    shuffle: bool = True,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    test_ids: list[int] | None = None,
):
    """Create train/val/test loaders reading ``run_<id>/*.npy`` directly."""
    runs = discover_npy_runs(root)
    if train_ids is None or val_ids is None or test_ids is None:
        train_ids, val_ids, test_ids = official_split(runs)

    def _make(ids):
        dataset = DrivAerMLNpyDataset(root, ids, predicted_feature_name)
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle if len(ids) > 1 else False,
                          collate_fn=custom_collate_fn)

    train_loader = _make(train_ids)
    val_loader = DataLoader(
        DrivAerMLNpyDataset(root, val_ids, predicted_feature_name),
        batch_size=batch_size, shuffle=False, collate_fn=custom_collate_fn,
    )
    test_loader = DataLoader(
        DrivAerMLNpyDataset(root, test_ids, predicted_feature_name),
        batch_size=batch_size, shuffle=False, collate_fn=custom_collate_fn,
    )
    scalars = build_normalization_scalars()
    return train_loader, val_loader, test_loader, scalars
