from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from .benchmarking import load_dataset
from .constants import ALL_FEATURE_NAMES
from .feature_engineering import (
    build_proxy_graph,
    extract_graph_metrics,
    extract_metadata_features,
    split_feature_tables,
)
from .models import (
    predict_dataset_with_config,
    predict_pairwise_linear_ranking,
    predict_top3_classifier,
)
from .profiles import resolve_score_profile
from .scoring import compute_algorithm_scores
from .settings import PredictionConfig


def _timestamped_output_dir(output_root: str) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = Path(output_root) / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _load_model_payload(model_path: str) -> Mapping[str, Any]:
    payload = json.loads(Path(model_path).read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"Prediction model must be a JSON object: {model_path}")
    return payload


def _infer_model_variant(model_payload: Mapping[str, Any]) -> str:
    variant = model_payload.get("model_variant")
    if variant:
        return str(variant)
    if model_payload and all(
        isinstance(value, dict) and "bias" in value and "weights" in value
        for value in model_payload.values()
    ):
        return "algorithm_score_config"
    raise ValueError(
        "Unsupported model payload format. Expected a retrieval/score-calibration JSON artifact."
    )


def _algorithm_names_for_prediction(
    model_payload: Mapping[str, Any],
    *,
    model_variant: str,
    selected_algorithms: Sequence[str] | None,
) -> tuple[str, ...]:
    if model_variant == "algorithm_score_config":
        available_algorithms = tuple(str(name) for name in model_payload.keys())
    elif model_variant == "pooled_common_subset":
        available_algorithms = tuple(str(name) for name in model_payload.get("algorithm_biases", {}).keys())
    else:
        available_algorithms = tuple(str(name) for name in model_payload.get("algorithm_names", []))

    if not available_algorithms:
        raise ValueError(f"No algorithms found in model payload for variant {model_variant!r}.")

    if selected_algorithms is None:
        return available_algorithms

    selected = tuple(str(name) for name in selected_algorithms)
    unknown = sorted(set(selected) - set(available_algorithms))
    if unknown:
        raise ValueError(
            f"Selected algorithms are missing from the model payload: {', '.join(unknown)}"
        )
    return selected


def _score_config_from_payload(
    model_payload: Mapping[str, Any],
    *,
    model_variant: str,
    algorithm_names: Sequence[str],
) -> dict[str, dict[str, Any]]:
    if model_variant == "algorithm_score_config":
        resolved: dict[str, dict[str, Any]] = {}
        for algorithm_name in algorithm_names:
            config = dict(model_payload.get(algorithm_name, {}) or {})
            weights = dict(config.get("weights", {}) or {})
            resolved[algorithm_name] = {
                "bias": float(config.get("bias", 0.0)),
                "weights": {
                    feature_name: float(weights.get(feature_name, 0.0)) for feature_name in ALL_FEATURE_NAMES
                },
            }
        return resolved

    shared_weights = {feature_name: 0.0 for feature_name in ALL_FEATURE_NAMES}
    for feature_name, value in dict(model_payload.get("shared_weights", {}) or {}).items():
        if feature_name in shared_weights:
            shared_weights[feature_name] = float(value)

    algorithm_biases = {
        str(name): float(value)
        for name, value in dict(model_payload.get("algorithm_biases", {}) or {}).items()
    }
    return {
        algorithm_name: {
            "bias": float(algorithm_biases.get(algorithm_name, 0.0)),
            "weights": dict(shared_weights),
        }
        for algorithm_name in algorithm_names
    }


def _prediction_frame(
    *,
    dataset_name: str,
    algorithm_names: Sequence[str],
    raw_features: Mapping[str, float],
    normalized_features: Mapping[str, float],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for algorithm_name in algorithm_names:
        row: dict[str, Any] = {
            "dataset_name": dataset_name,
            "algorithm_name": str(algorithm_name),
        }
        for feature_name in ALL_FEATURE_NAMES:
            row[feature_name] = float(raw_features.get(feature_name, 0.0))
            row[f"normalized__{feature_name}"] = float(normalized_features.get(feature_name, 0.0))
        rows.append(row)
    return pd.DataFrame(rows)


def _run_model_prediction(
    *,
    dataset_rows: pd.DataFrame,
    model_payload: Mapping[str, Any],
    model_variant: str,
    algorithm_names: Sequence[str],
) -> tuple[pd.DataFrame, str]:
    if model_variant in {"algorithm_score_config", "pooled_common_subset"}:
        learned_config = _score_config_from_payload(
            model_payload,
            model_variant=model_variant,
            algorithm_names=algorithm_names,
        )
        predicted = predict_dataset_with_config(
            dataset_rows,
            learned_config=learned_config,
            score_column_name="predicted_score",
            rank_column_name="predicted_rank",
        )
        return predicted, "learned_elastic_net"

    if model_variant == "top3_classification":
        feature_names = tuple(str(name) for name in model_payload.get("feature_names", []))
        predicted = predict_top3_classifier(
            dataset_rows,
            model=None,
            model_payload=model_payload,
            algorithm_names=algorithm_names,
            feature_names=feature_names,
        ).rename(
            columns={
                "top3_classifier_score": "predicted_score",
                "top3_classifier_rank": "predicted_rank",
            }
        )
        return predicted, "top3_classification"

    if model_variant in {"pairwise_linear_ranking", "pairwise_lite_ranking"}:
        feature_names = tuple(str(name) for name in model_payload.get("feature_names", []))
        predicted = predict_pairwise_linear_ranking(
            dataset_rows,
            model=None,
            model_payload=model_payload,
            algorithm_names=algorithm_names,
            feature_names=feature_names,
            score_column="predicted_score",
            rank_column="predicted_rank",
        )
        return predicted, model_variant

    raise ValueError(f"Unsupported prediction model variant: {model_variant}")


def _build_summary_text(
    *,
    dataset_name: str,
    model_path: str,
    model_variant: str,
    prediction_method: str,
    prediction_table: pd.DataFrame,
    top_k: int,
    raw_features: Mapping[str, float],
) -> str:
    top_k = max(1, min(int(top_k), int(prediction_table.shape[0])))
    lines = [
        f"Dataset: {dataset_name}",
        f"Model path: {Path(model_path).resolve()}",
        f"Model variant: {model_variant}",
        f"Prediction method: {prediction_method}",
        f"Top-{top_k} recommendation:",
    ]
    ranked = prediction_table.sort_values(["predicted_rank", "algorithm_name"], kind="mergesort").head(top_k)
    for _, row in ranked.iterrows():
        lines.append(
            f"- {row['algorithm_name']}: predicted_score={float(row['predicted_score']):.6f}, "
            f"predicted_rank={int(row['predicted_rank'])}"
        )

    if {"manual_pre_run_score", "manual_predicted_rank"}.issubset(prediction_table.columns):
        lines.append("Manual baseline top recommendations:")
        manual_ranked = prediction_table.sort_values(
            ["manual_predicted_rank", "algorithm_name"],
            kind="mergesort",
        ).head(top_k)
        for _, row in manual_ranked.iterrows():
            lines.append(
                f"- {row['algorithm_name']}: manual_score={float(row['manual_pre_run_score']):.6f}, "
                f"manual_rank={int(row['manual_predicted_rank'])}"
            )

    lines.append("Key dataset features:")
    for feature_name in (
        "n_samples",
        "n_features",
        "sample_to_feature_ratio",
        "continuous_ratio",
        "categorical_ratio",
        "max_abs_correlation",
        "graph_density",
        "avg_clustering_coefficient",
        "modularity",
        "num_connected_components",
    ):
        lines.append(f"- {feature_name}: {float(raw_features.get(feature_name, 0.0)):.6f}")
    return "\n".join(lines) + "\n"


def run_prediction(
    config: PredictionConfig,
) -> dict[str, Any]:
    model_payload = _load_model_payload(config.model_path)
    model_variant = _infer_model_variant(model_payload)
    algorithm_names = _algorithm_names_for_prediction(
        model_payload,
        model_variant=model_variant,
        selected_algorithms=config.selected_algorithms,
    )

    df = load_dataset(config.data_path, max_rows=config.max_rows)
    dataset_name = config.dataset_name or Path(config.data_path).stem
    metadata_features = extract_metadata_features(df)
    proxy_graph, _ = build_proxy_graph(df, correlation_threshold=float(config.correlation_threshold))
    graph_metrics = extract_graph_metrics(proxy_graph)
    raw_features = {**metadata_features, **graph_metrics}

    manual_score_config = resolve_score_profile(
        profile_name=config.manual_score_profile,
        selected_algorithms=algorithm_names,
        score_profiles_path=config.score_profiles_path,
    )
    manual_scores_table, manual_contributions_table, normalized_features = compute_algorithm_scores(
        raw_features,
        algorithm_score_config=manual_score_config,
    )
    dataset_rows = _prediction_frame(
        dataset_name=dataset_name,
        algorithm_names=algorithm_names,
        raw_features=raw_features,
        normalized_features=normalized_features,
    )
    predicted, prediction_method = _run_model_prediction(
        dataset_rows=dataset_rows,
        model_payload=model_payload,
        model_variant=model_variant,
        algorithm_names=algorithm_names,
    )

    prediction_table = predicted[
        ["algorithm_name", "predicted_score", "predicted_rank"]
    ].copy()
    prediction_table.insert(0, "dataset_name", dataset_name)
    prediction_table["prediction_method"] = prediction_method
    prediction_table = prediction_table.merge(
        manual_scores_table.rename(
            columns={
                "pre_run_score": "manual_pre_run_score",
                "predicted_rank_by_score": "manual_predicted_rank",
            }
        ),
        on="algorithm_name",
        how="left",
    )
    prediction_table = prediction_table.sort_values(
        ["predicted_rank", "algorithm_name"],
        kind="mergesort",
    ).reset_index(drop=True)

    output_dir = _timestamped_output_dir(config.output_root)
    metadata_table, graph_table = split_feature_tables(raw_features)
    pd.DataFrame([metadata_table]).to_csv(output_dir / "metadata_features_table.csv", index=False)
    pd.DataFrame([graph_table]).to_csv(output_dir / "graph_metrics_table.csv", index=False)
    manual_scores_table.to_csv(output_dir / "manual_pre_run_scores_table.csv", index=False)
    manual_contributions_table.to_csv(output_dir / "manual_score_contributions_table.csv", index=False)
    prediction_table.to_csv(output_dir / "predictions.csv", index=False)
    (output_dir / "normalized_features.json").write_text(json.dumps(normalized_features, indent=2))
    (output_dir / "resolved_model_info.json").write_text(
        json.dumps(
            {
                "model_path": str(Path(config.model_path).resolve()),
                "model_variant": model_variant,
                "prediction_method": prediction_method,
                "algorithm_names": list(algorithm_names),
            },
            indent=2,
        )
    )
    (output_dir / "prediction_config.json").write_text(json.dumps(asdict(config), indent=2))
    (output_dir / "summary.txt").write_text(
        _build_summary_text(
            dataset_name=dataset_name,
            model_path=config.model_path,
            model_variant=model_variant,
            prediction_method=prediction_method,
            prediction_table=prediction_table,
            top_k=config.top_k,
            raw_features=raw_features,
        )
    )
    return {
        "output_dir": str(output_dir),
        "prediction_method": prediction_method,
        "model_variant": model_variant,
    }
