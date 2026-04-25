from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .constants import DEFAULT_FEATURE_NORMALIZATION_CONFIG


def _clip01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def _safe_divide(numerator: float, denominator: float) -> float:
    if denominator <= 0:
        return 0.0
    return float(numerator / denominator)


def _normalize_from_config(
    feature_name: str,
    feature_value: float,
    normalization_config: Mapping[str, Mapping[str, float | str]],
) -> float:
    if math.isnan(feature_value):
        return 0.0
    config = normalization_config.get(feature_name)
    if not config:
        return float(feature_value)
    mode = str(config.get("mode", "minmax"))
    min_value = float(config.get("min", 0.0))
    max_value = float(config.get("max", 1.0))
    if max_value <= min_value:
        return 0.0
    if mode == "log_minmax":
        safe_value = max(float(feature_value), 1e-9)
        min_log = math.log10(max(min_value, 1e-9))
        max_log = math.log10(max(max_value, 1e-9))
        if max_log <= min_log:
            return 0.0
        normalized = (math.log10(safe_value) - min_log) / (max_log - min_log)
        return _clip01(normalized)
    normalized = (float(feature_value) - min_value) / (max_value - min_value)
    return _clip01(normalized)


def normalize_feature_value(
    feature_name: str,
    feature_value: float,
    all_features: Mapping[str, float],
    normalization_config: Mapping[str, Mapping[str, float | str]] | None = None,
) -> float:
    normalization_config = normalization_config or DEFAULT_FEATURE_NORMALIZATION_CONFIG
    if math.isnan(feature_value):
        return 0.0

    if feature_name in {
        "continuous_ratio",
        "categorical_ratio",
        "missing_ratio",
        "cardinality_entropy",
        "mean_abs_correlation",
        "max_abs_correlation",
        "feature_sparsity_ratio",
        "graph_density",
        "degree_gini",
        "avg_clustering_coefficient",
        "max_degree_centrality",
        "mean_betweenness_centrality",
        "max_betweenness_centrality",
        "mean_eigenvector_centrality",
        "max_eigenvector_centrality",
        "community_size_entropy",
        "modularity",
    }:
        return _clip01(float(feature_value))

    if feature_name == "avg_degree":
        max_degree = max(1.0, float(all_features.get("n_features", 1.0)) - 1.0)
        return _clip01(_safe_divide(float(feature_value), max_degree))

    if feature_name in {"graph_diameter", "avg_shortest_path_length"}:
        max_path = max(1.0, float(all_features.get("n_features", 1.0)) - 1.0)
        return _clip01(_safe_divide(float(feature_value), max_path))

    if feature_name in {"num_connected_components", "num_communities"}:
        max_components = max(1.0, float(all_features.get("n_features", 1.0)))
        return _clip01(_safe_divide(float(feature_value), max_components))

    return _normalize_from_config(feature_name, float(feature_value), normalization_config)


def compute_algorithm_scores(
    feature_values: Mapping[str, float],
    algorithm_score_config: Mapping[str, Mapping[str, Any]],
    normalization_config: Mapping[str, Mapping[str, float | str]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    normalization_config = normalization_config or DEFAULT_FEATURE_NORMALIZATION_CONFIG
    normalized_features = {
        feature_name: normalize_feature_value(
            feature_name,
            float(feature_value),
            feature_values,
            normalization_config,
        )
        for feature_name, feature_value in feature_values.items()
    }

    score_rows: list[dict[str, Any]] = []
    contribution_rows: list[dict[str, Any]] = []
    feature_names = list(feature_values.keys())

    for algorithm_name, config in algorithm_score_config.items():
        bias = float(config.get("bias", 0.0))
        weights = dict(config.get("weights", {}) or {})
        score = bias
        contribution_rows.append(
            {
                "algorithm_name": algorithm_name,
                "feature_name": "__bias__",
                "feature_value": np.nan,
                "normalized_feature_value": 1.0,
                "feature_weight": np.nan,
                "weighted_contribution": bias,
            }
        )

        for feature_name in feature_names:
            raw_value = float(feature_values.get(feature_name, 0.0))
            normalized_value = float(normalized_features.get(feature_name, 0.0))
            weight = float(weights.get(feature_name, 0.0))
            contribution = weight * normalized_value
            score += contribution
            contribution_rows.append(
                {
                    "algorithm_name": algorithm_name,
                    "feature_name": feature_name,
                    "feature_value": raw_value,
                    "normalized_feature_value": normalized_value,
                    "feature_weight": weight,
                    "weighted_contribution": contribution,
                }
            )

        score_rows.append({"algorithm_name": algorithm_name, "pre_run_score": score})

    pre_run_scores_table = pd.DataFrame(score_rows).sort_values(
        ["pre_run_score", "algorithm_name"],
        ascending=[False, True],
        kind="mergesort",
    ).reset_index(drop=True)
    pre_run_scores_table["predicted_rank_by_score"] = np.arange(1, len(pre_run_scores_table) + 1)
    pre_run_scores_table = pre_run_scores_table[
        ["algorithm_name", "pre_run_score", "predicted_rank_by_score"]
    ]

    contribution_table = pd.DataFrame(contribution_rows).sort_values(
        ["algorithm_name", "feature_name"],
        kind="mergesort",
    ).reset_index(drop=True)
    return pre_run_scores_table, contribution_table, normalized_features
