from torch.utils.data import Dataset

from collators import ConcatSparseTensorCollator, FieldDecoderCollator, MultiStageCollator
from .point_sampling_preprocessor import PointSamplingPreprocessor
from .moment_normalization_preprocessor import MomentNormalizationPreprocessor
from .position_normalization_preprocessor import PositionNormalizationPreprocessor
from .supernode_sampling_preprocessor import SupernodeSamplingPreprocessor
from .anchor_point_sampling_preprocessor import AnchorPointSamplingPreprocessor
from .replace_key_preprocessor import ReplaceKeyPreprocessor

def to_prefix_and_postfix(item: str) -> tuple[str, str]:
    """将 item 拆分为前缀和后缀"""
    parts = item.split("_")
    if len(parts) >= 2:
        return parts[0], "_".join(parts[1:])
    else:
        return item, ""

def to_prefix_midfix_postfix(item: str) -> tuple[str, str, str]:
    """将 item 拆分为前缀、中间和后缀"""
    parts = item.split("_")
    if len(parts) == 3:
        return parts[0], parts[1], parts[2]
    else:
        return None, None, None

class AbuptCollator(MultiStageCollator):
    def __init__(
        self,
        num_geometry_points: int,
        num_surface_anchor_points: int,
        num_volume_anchor_points: int,
        num_geometry_supernodes: int,
        dataset: Dataset,
        use_query_positions: bool = False,
        seed: int | None = None,
        task: str = "surface",
    ):
        stats = dataset.get_normalization_stats()
        self.task = task

        if task == "volume":
            preprocessors = [
                # normalize volume positions
                PositionNormalizationPreprocessor(
                    items={"volume_position"},
                    raw_pos_min=stats.raw_pos_min,
                    raw_pos_max=stats.raw_pos_max,
                    scale=1000,
                ),
                # normalize volume velocity
                MomentNormalizationPreprocessor(
                    item="volume_velocity",
                    mean=stats.volume_velocity_mean,
                    std=stats.volume_velocity_std,
                ),
                # subsample volume data
                AnchorPointSamplingPreprocessor(
                    items={"volume_position", "volume_velocity"},
                    num_points=num_volume_anchor_points,
                    keep_queries=use_query_positions,
                    to_prefix_and_postfix=to_prefix_and_postfix,  # 使用定义的函数
                    to_prefix_midfix_postfix=to_prefix_midfix_postfix,  # 使用定义的函数
                    seed=None if seed is None else seed + 4,
                ),
            ]
            collators = [
                # collate volume data
                FieldDecoderCollator(
                    position_item="volume_anchor_position",
                    target_items=["volume_anchor_velocity"],
                ),
                FieldDecoderCollator(
                    position_item="volume_query_position",
                    target_items=["volume_query_velocity"],
                    optional=True,
                ),
            ]
        else:  # surface
            preprocessors = [
                # normalize surface positions
                PositionNormalizationPreprocessor(
                    items={"surface_position_vtp"},
                    raw_pos_min=stats.raw_pos_min,
                    raw_pos_max=stats.raw_pos_max,
                    scale=1000,
                ),
                # normalize surface pressures
                MomentNormalizationPreprocessor(
                    item="surface_pressure",
                    mean=stats.surface_pressure_mean,
                    std=stats.surface_pressure_std,
                ),
                # duplicate surface positions for geometry/surface
                ReplaceKeyPreprocessor(
                    source_key="surface_position_vtp",
                    target_keys={"geometry_position", "surface_position"},
                ),
                # preprocess geometry data
                PointSamplingPreprocessor(
                    items={"geometry_position"},
                    num_points=num_geometry_points,
                    seed=None if seed is None else seed + 1,
                ),
                SupernodeSamplingPreprocessor(
                    item="geometry_position",
                    num_supernodes=num_geometry_supernodes,
                    supernode_idx_key="geometry_supernode_idx",
                    seed=None if seed is None else seed + 2,
                ),
                # subsample surface data
                AnchorPointSamplingPreprocessor(
                    items={"surface_position", "surface_pressure"},
                    num_points=num_surface_anchor_points,
                    keep_queries=use_query_positions,
                    to_prefix_and_postfix=to_prefix_and_postfix,  # 使用定义的函数
                    to_prefix_midfix_postfix=to_prefix_midfix_postfix,  # 使用定义的函数
                    seed=None if seed is None else seed + 3,
                ),
            ]
            collators = [
                # collate geometry positions (remains sparse for supernode_pooling)
                ConcatSparseTensorCollator(
                    items=["geometry_position"],
                    create_batch_idx=True,
                    batch_idx_key="geometry_batch_idx",
                ),
                ConcatSparseTensorCollator(items=["geometry_supernode_idx"], create_batch_idx=False),
                # collate surface data
                FieldDecoderCollator(
                    position_item="surface_anchor_position",
                    target_items=["surface_anchor_pressure"],
                ),
                FieldDecoderCollator(
                    position_item="surface_query_position",
                    target_items=["surface_query_pressure"],
                    optional=True,
                ),
            ]

        super().__init__(
            preprocessors=preprocessors,
            collators=collators,
            postprocessors=[],
            dataset=dataset,
        )

    def preprocess_inputs_only(self, samples):
        batch = self(samples)
        for key in list(batch.keys()):
            if "pressure" in key or "wallshear" in key or "pMeanTrim" in key or "velocity" in key or "vorticity" in key:
                batch.pop(key)
        return batch
