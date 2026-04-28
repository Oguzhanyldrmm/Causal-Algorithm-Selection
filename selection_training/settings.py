from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .constants import (
    DEFAULT_DISCRETE_ALGORITHMS,
    DEFAULT_PAIRWISE_LITE_FEATURE_NAMES,
    DEFAULT_POOLED_FEATURE_NAMES,
)


@dataclass
class BaseTrainingConfig:
    registry_path: str = "config/benchmark_registry.json"
    manifest_path: str | None = None
    manual_score_profile: str = "v3_1_combined"
    benchmark_track: str = "discrete"
    selected_benchmarks: Sequence[str] | None = None
    selected_algorithms: Sequence[str] | None = DEFAULT_DISCRETE_ALGORITHMS
    require_complete_algorithm_coverage: bool = True


@dataclass
class ScoreCalibrationConfig(BaseTrainingConfig):
    output_root: str = "runs/score_calibration"
    calibration_mode: str = "pooled_common_subset"
    pooled_feature_names: Sequence[str] | None = DEFAULT_POOLED_FEATURE_NAMES
    elastic_net_alpha: float = 0.05
    elastic_net_l1_ratio: float = 0.20
    elastic_net_max_iter: int = 20_000


@dataclass
class RetrievalTrainingConfig(BaseTrainingConfig):
    output_root: str = "runs/retrieval_training"
    pooled_feature_names: Sequence[str] | None = DEFAULT_POOLED_FEATURE_NAMES
    pairwise_lite_feature_names: Sequence[str] | None = DEFAULT_PAIRWISE_LITE_FEATURE_NAMES
    elastic_net_alpha: float = 0.05
    elastic_net_l1_ratio: float = 0.20
    elastic_net_max_iter: int = 20_000
    logistic_c: float = 1.0
    pairwise_lite_c: float = 0.25
    logistic_max_iter: int = 20_000


@dataclass
class PredictionConfig:
    data_path: str
    model_path: str
    output_root: str = "runs/predictions"
    dataset_name: str | None = None
    selected_algorithms: Sequence[str] | None = None
    manual_score_profile: str = "v3_1_combined"
    score_profiles_path: str = "config/algorithm_score_profiles.json"
    max_rows: int | None = None
    top_k: int = 3
    correlation_threshold: float = 0.30


@dataclass
class BenchmarkRunConfig:
    registry_path: str = "config/benchmark_registry.json"
    output_root: str = "runs/benchmark_runs"
    algorithm_catalog_path: str = "config/algorithms_catalog.json"
    oct_grid_path: str = "config/oct_grid.json"
    score_profiles_path: str = "config/algorithm_score_profiles.json"
    score_profile_name: str = "v3_1_combined"
    selected_benchmarks: Sequence[str] | None = None
    selected_algorithms: Sequence[str] | None = DEFAULT_DISCRETE_ALGORITHMS
    max_rows: int | None = None
    oct_k: int = 5
    oct_seed: int = 42
    oct_predictor_c: float = 1.0
    oct_predictor_max_iter: int = 200
    oct_parallelism: int | None = None
    oct_sparsity_lambda: float = 0.0
