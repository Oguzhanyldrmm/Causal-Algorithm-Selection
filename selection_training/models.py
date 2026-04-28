from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet, LogisticRegression

from .constants import ALL_FEATURE_NAMES
from .metrics import rank_scores
from .scoring import compute_algorithm_scores


NORMALIZED_FEATURE_NAMES: tuple[str, ...] = tuple(
    f"normalized__{feature_name}" for feature_name in ALL_FEATURE_NAMES
)


def _sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values.astype(float), -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def feature_dict_from_rows(dataset_rows: pd.DataFrame) -> dict[str, float]:
    first_row = dataset_rows.iloc[0]
    feature_values: dict[str, float] = {}
    for feature_name in ALL_FEATURE_NAMES:
        value = first_row.get(feature_name, 0.0)
        feature_values[feature_name] = 0.0 if pd.isna(value) else float(value)
    return feature_values


def fit_algorithm_models(
    training_frame: pd.DataFrame,
    *,
    algorithm_names: Sequence[str],
    alpha: float,
    l1_ratio: float,
    max_iter: int,
) -> dict[str, dict[str, Any]]:
    learned_config: dict[str, dict[str, Any]] = {}

    for algorithm_name in algorithm_names:
        algorithm_frame = training_frame[
            (training_frame["algorithm_name"] == algorithm_name)
            & training_frame["combined_score"].notna()
        ].copy()
        algorithm_frame = algorithm_frame.dropna(subset=list(NORMALIZED_FEATURE_NAMES))

        if algorithm_frame.empty:
            learned_config[algorithm_name] = {
                "bias": 0.0,
                "weights": {feature_name: 0.0 for feature_name in ALL_FEATURE_NAMES},
            }
            continue

        y = algorithm_frame["combined_score"].to_numpy(dtype=float)
        if algorithm_frame.shape[0] < 2 or np.allclose(y, y[0]):
            learned_config[algorithm_name] = {
                "bias": float(np.nanmean(y)),
                "weights": {feature_name: 0.0 for feature_name in ALL_FEATURE_NAMES},
            }
            continue

        x = algorithm_frame[list(NORMALIZED_FEATURE_NAMES)].to_numpy(dtype=float)
        model = ElasticNet(
            alpha=float(alpha),
            l1_ratio=float(l1_ratio),
            fit_intercept=True,
            random_state=42,
            max_iter=int(max_iter),
        )
        model.fit(x, y)
        learned_config[algorithm_name] = {
            "bias": float(model.intercept_),
            "weights": {
                feature_name: float(coefficient)
                for feature_name, coefficient in zip(ALL_FEATURE_NAMES, model.coef_, strict=True)
            },
        }

    return learned_config


def pooled_design_matrix(
    frame: pd.DataFrame,
    *,
    feature_names: Sequence[str],
    algorithm_names: Sequence[str],
) -> tuple[np.ndarray, list[str]]:
    matrices: list[np.ndarray] = []
    column_names: list[str] = []

    if feature_names:
        matrices.append(
            frame[[f"normalized__{feature_name}" for feature_name in feature_names]].to_numpy(dtype=float)
        )
        column_names.extend([f"normalized__{feature_name}" for feature_name in feature_names])

    baseline_algorithm = algorithm_names[0]
    for algorithm_name in algorithm_names[1:]:
        matrices.append(
            (frame["algorithm_name"].to_numpy(dtype=str) == algorithm_name).astype(float).reshape(-1, 1)
        )
        column_names.append(f"algorithm__{algorithm_name}")

    if not matrices:
        return np.empty((len(frame), 0), dtype=float), column_names
    return np.hstack(matrices), column_names


def fit_pooled_model(
    training_frame: pd.DataFrame,
    *,
    algorithm_names: Sequence[str],
    feature_names: Sequence[str],
    alpha: float,
    l1_ratio: float,
    max_iter: int,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    normalized_feature_names = [f"normalized__{feature_name}" for feature_name in feature_names]
    required_columns = ["combined_score", "algorithm_name", *normalized_feature_names]
    training = training_frame.dropna(subset=required_columns).copy()

    shared_weights = {feature_name: 0.0 for feature_name in ALL_FEATURE_NAMES}
    baseline_algorithm = algorithm_names[0]
    algorithm_biases = {algorithm_name: 0.0 for algorithm_name in algorithm_names}
    algorithm_offsets = {
        algorithm_name: 0.0 for algorithm_name in algorithm_names if algorithm_name != baseline_algorithm
    }

    if training.empty:
        config = {
            algorithm_name: {"bias": 0.0, "weights": dict(shared_weights)}
            for algorithm_name in algorithm_names
        }
        payload = {
            "model_variant": "pooled_common_subset",
            "baseline_algorithm": baseline_algorithm,
            "feature_names": list(feature_names),
            "intercept": 0.0,
            "shared_weights": {feature_name: 0.0 for feature_name in feature_names},
            "algorithm_offsets": algorithm_offsets,
            "algorithm_biases": algorithm_biases,
        }
        return config, payload

    y = training["combined_score"].to_numpy(dtype=float)
    if training.shape[0] < 2 or np.allclose(y, y[0]):
        intercept = float(np.nanmean(y))
        config = {
            algorithm_name: {"bias": intercept, "weights": dict(shared_weights)}
            for algorithm_name in algorithm_names
        }
        payload = {
            "model_variant": "pooled_common_subset",
            "baseline_algorithm": baseline_algorithm,
            "feature_names": list(feature_names),
            "intercept": intercept,
            "shared_weights": {feature_name: 0.0 for feature_name in feature_names},
            "algorithm_offsets": algorithm_offsets,
            "algorithm_biases": {algorithm_name: intercept for algorithm_name in algorithm_names},
        }
        return config, payload

    x, column_names = pooled_design_matrix(
        training,
        feature_names=feature_names,
        algorithm_names=algorithm_names,
    )
    model = ElasticNet(
        alpha=float(alpha),
        l1_ratio=float(l1_ratio),
        fit_intercept=True,
        random_state=42,
        max_iter=int(max_iter),
    )
    model.fit(x, y)

    intercept = float(model.intercept_)
    coefficients = dict(zip(column_names, model.coef_, strict=True))

    for feature_name in feature_names:
        shared_weights[feature_name] = float(coefficients.get(f"normalized__{feature_name}", 0.0))

    for algorithm_name in algorithm_names[1:]:
        algorithm_offsets[algorithm_name] = float(coefficients.get(f"algorithm__{algorithm_name}", 0.0))

    algorithm_biases[baseline_algorithm] = intercept
    for algorithm_name in algorithm_names[1:]:
        algorithm_biases[algorithm_name] = intercept + algorithm_offsets[algorithm_name]

    config = {
        algorithm_name: {
            "bias": float(algorithm_biases[algorithm_name]),
            "weights": dict(shared_weights),
        }
        for algorithm_name in algorithm_names
    }
    payload = {
        "model_variant": "pooled_common_subset",
        "baseline_algorithm": baseline_algorithm,
        "feature_names": list(feature_names),
        "intercept": intercept,
        "shared_weights": {
            feature_name: float(shared_weights[feature_name]) for feature_name in feature_names
        },
        "algorithm_offsets": algorithm_offsets,
        "algorithm_biases": algorithm_biases,
    }
    return config, payload


def predict_dataset_with_config(
    dataset_rows: pd.DataFrame,
    *,
    learned_config: Mapping[str, Mapping[str, Any]],
    score_column_name: str,
    rank_column_name: str,
) -> pd.DataFrame:
    feature_values = feature_dict_from_rows(dataset_rows)
    scores_table, _, _ = compute_algorithm_scores(
        feature_values,
        algorithm_score_config=learned_config,
    )
    scores_table = scores_table.rename(
        columns={
            "pre_run_score": score_column_name,
            "predicted_rank_by_score": rank_column_name,
        }
    )
    merged = dataset_rows.merge(scores_table, on="algorithm_name", how="left")
    return rank_scores(merged, score_column=score_column_name, rank_column=rank_column_name)


def algorithm_block_design(
    frame: pd.DataFrame,
    *,
    feature_names: Sequence[str],
    algorithm_names: Sequence[str],
) -> tuple[np.ndarray, list[str]]:
    matrices: list[np.ndarray] = []
    column_names: list[str] = []

    for algorithm_name in algorithm_names:
        indicator = (
            frame["algorithm_name"].astype(str).to_numpy() == str(algorithm_name)
        ).astype(float).reshape(-1, 1)
        matrices.append(indicator)
        column_names.append(f"bias__{algorithm_name}")
        for feature_name in feature_names:
            feature_values = frame[f"normalized__{feature_name}"].to_numpy(dtype=float).reshape(-1, 1)
            matrices.append(indicator * feature_values)
            column_names.append(f"{algorithm_name}__{feature_name}")

    return np.hstack(matrices), column_names


def fit_top3_classifier(
    training_frame: pd.DataFrame,
    *,
    algorithm_names: Sequence[str],
    feature_names: Sequence[str],
    c_value: float,
    max_iter: int,
) -> tuple[LogisticRegression | None, dict[str, Any]]:
    required_columns = [
        "actual_top3_member",
        "algorithm_name",
        *[f"normalized__{feature_name}" for feature_name in feature_names],
    ]
    training = training_frame.dropna(subset=required_columns).copy()
    if training.empty:
        return None, {
            "model_variant": "top3_classification",
            "algorithm_names": list(algorithm_names),
            "feature_names": list(feature_names),
            "status": "empty_training_frame",
        }

    y = training["actual_top3_member"].to_numpy(dtype=int)
    if np.unique(y).size < 2:
        return None, {
            "model_variant": "top3_classification",
            "algorithm_names": list(algorithm_names),
            "feature_names": list(feature_names),
            "status": "single_class",
            "constant_prediction": int(y[0]),
        }

    x, column_names = algorithm_block_design(
        training,
        feature_names=feature_names,
        algorithm_names=algorithm_names,
    )
    model = LogisticRegression(
        C=float(c_value),
        solver="liblinear",
        fit_intercept=False,
        max_iter=int(max_iter),
        random_state=42,
    )
    model.fit(x, y)
    payload = {
        "model_variant": "top3_classification",
        "algorithm_names": list(algorithm_names),
        "feature_names": list(feature_names),
        "status": "fitted",
        "coefficients": {
            column_name: float(coefficient)
            for column_name, coefficient in zip(column_names, model.coef_[0], strict=True)
        },
    }
    return model, payload


def predict_top3_classifier(
    dataset_rows: pd.DataFrame,
    *,
    model: LogisticRegression | None,
    model_payload: Mapping[str, Any],
    algorithm_names: Sequence[str],
    feature_names: Sequence[str],
) -> pd.DataFrame:
    x, column_names = algorithm_block_design(
        dataset_rows,
        feature_names=feature_names,
        algorithm_names=algorithm_names,
    )
    predicted = dataset_rows.copy()
    if model is not None:
        predicted["top3_classifier_score"] = model.predict_proba(x)[:, 1]
    else:
        coefficient_map = dict(model_payload.get("coefficients", {}))
        if coefficient_map:
            coefficients = np.asarray(
                [float(coefficient_map.get(column_name, 0.0)) for column_name in column_names],
                dtype=float,
            )
            predicted["top3_classifier_score"] = _sigmoid(x @ coefficients)
        else:
            constant_prediction = float(model_payload.get("constant_prediction", 1.0))
            predicted["top3_classifier_score"] = constant_prediction
    return rank_scores(
        predicted,
        score_column="top3_classifier_score",
        rank_column="top3_classifier_rank",
    )


def pairwise_design_from_frame(
    frame: pd.DataFrame,
    *,
    algorithm_names: Sequence[str],
    feature_names: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    bias_columns = [f"bias__{algorithm_name}" for algorithm_name in algorithm_names]
    feature_columns = [
        f"{algorithm_name}__{feature_name}"
        for algorithm_name in algorithm_names
        for feature_name in feature_names
    ]
    column_names = bias_columns + feature_columns
    column_index = {name: idx for idx, name in enumerate(column_names)}

    rows: list[np.ndarray] = []
    labels: list[int] = []
    dataset_names: list[str] = []

    for dataset_name, dataset_rows in frame.groupby("dataset_name", sort=True):
        clean_rows = dataset_rows.dropna(
            subset=[
                "actual_combined_rank",
                *[f"normalized__{feature_name}" for feature_name in feature_names],
            ]
        ).copy()
        if clean_rows.shape[0] < 2:
            continue

        by_algorithm = {str(row["algorithm_name"]): row for _, row in clean_rows.iterrows()}
        available_algorithms = [name for name in algorithm_names if name in by_algorithm]
        if len(available_algorithms) < 2:
            continue

        for left_algorithm in available_algorithms:
            for right_algorithm in available_algorithms:
                if left_algorithm == right_algorithm:
                    continue
                left_row = by_algorithm[left_algorithm]
                right_row = by_algorithm[right_algorithm]
                feature_vector = np.zeros(len(column_names), dtype=float)
                feature_vector[column_index[f"bias__{left_algorithm}"]] += 1.0
                feature_vector[column_index[f"bias__{right_algorithm}"]] -= 1.0
                for feature_name in feature_names:
                    feature_vector[column_index[f"{left_algorithm}__{feature_name}"]] += float(
                        left_row[f"normalized__{feature_name}"]
                    )
                    feature_vector[column_index[f"{right_algorithm}__{feature_name}"]] -= float(
                        right_row[f"normalized__{feature_name}"]
                    )
                left_rank = float(left_row["actual_combined_rank"])
                right_rank = float(right_row["actual_combined_rank"])
                rows.append(feature_vector)
                labels.append(int(left_rank < right_rank))
                dataset_names.append(str(dataset_name))

    if not rows:
        return (
            np.empty((0, len(column_names)), dtype=float),
            np.empty((0,), dtype=int),
            column_names,
            dataset_names,
        )
    return np.vstack(rows), np.asarray(labels, dtype=int), column_names, dataset_names


def fit_pairwise_linear_ranking(
    training_frame: pd.DataFrame,
    *,
    algorithm_names: Sequence[str],
    feature_names: Sequence[str],
    c_value: float,
    max_iter: int,
    model_variant: str = "pairwise_linear_ranking",
) -> tuple[LogisticRegression | None, dict[str, Any]]:
    x, y, column_names, _ = pairwise_design_from_frame(
        training_frame,
        algorithm_names=algorithm_names,
        feature_names=feature_names,
    )
    if x.shape[0] == 0:
        return None, {
            "model_variant": model_variant,
            "algorithm_names": list(algorithm_names),
            "feature_names": list(feature_names),
            "status": "empty_training_frame",
        }
    if np.unique(y).size < 2:
        return None, {
            "model_variant": model_variant,
            "algorithm_names": list(algorithm_names),
            "feature_names": list(feature_names),
            "status": "single_class",
            "constant_prediction": int(y[0]),
        }

    model = LogisticRegression(
        C=float(c_value),
        solver="liblinear",
        fit_intercept=False,
        max_iter=int(max_iter),
        random_state=42,
    )
    model.fit(x, y)
    payload = {
        "model_variant": model_variant,
        "algorithm_names": list(algorithm_names),
        "feature_names": list(feature_names),
        "status": "fitted",
        "coefficients": {
            column_name: float(coefficient)
            for column_name, coefficient in zip(column_names, model.coef_[0], strict=True)
        },
    }
    return model, payload


def predict_pairwise_linear_ranking(
    dataset_rows: pd.DataFrame,
    *,
    model: LogisticRegression | None,
    model_payload: Mapping[str, Any],
    algorithm_names: Sequence[str],
    feature_names: Sequence[str],
    score_column: str = "pairwise_ranking_score",
    rank_column: str = "pairwise_ranking_rank",
) -> pd.DataFrame:
    predicted = dataset_rows.copy()
    if model is None:
        coefficient_map = dict(model_payload.get("coefficients", {}))
        if not coefficient_map:
            predicted[score_column] = float(model_payload.get("constant_prediction", 0.0))
            return rank_scores(predicted, score_column=score_column, rank_column=rank_column)
    else:
        bias_columns = [f"bias__{algorithm_name}" for algorithm_name in algorithm_names]
        feature_columns = [
            f"{algorithm_name}__{feature_name}"
            for algorithm_name in algorithm_names
            for feature_name in feature_names
        ]
        column_names = bias_columns + feature_columns
        coefficient_map = {
            column_name: float(coefficient)
            for column_name, coefficient in zip(column_names, model.coef_[0], strict=True)
        }

    scores: list[float] = []
    for _, row in predicted.iterrows():
        algorithm_name = str(row["algorithm_name"])
        score = float(coefficient_map.get(f"bias__{algorithm_name}", 0.0))
        for feature_name in feature_names:
            score += float(coefficient_map.get(f"{algorithm_name}__{feature_name}", 0.0)) * float(
                row[f"normalized__{feature_name}"]
            )
        scores.append(score)

    predicted[score_column] = np.asarray(scores, dtype=float)
    return rank_scores(predicted, score_column=score_column, rank_column=rank_column)
