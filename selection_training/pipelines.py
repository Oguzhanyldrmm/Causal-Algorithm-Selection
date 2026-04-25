from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from .artifacts import build_calibration_table_from_existing_outputs
from .constants import (
    ALL_FEATURE_NAMES,
    DEFAULT_PAIRWISE_LITE_FEATURE_NAMES,
    DEFAULT_POOLED_FEATURE_NAMES,
)
from .metrics import (
    aggregate_metric_rows,
    build_summary_text,
    dataset_metric_row,
    filter_complete_datasets,
    rank_scores,
    split_calibration_frames,
    wide_method_comparison,
)
from .models import (
    fit_algorithm_models,
    fit_pairwise_linear_ranking,
    fit_pooled_model,
    fit_top3_classifier,
    predict_dataset_with_config,
    predict_pairwise_linear_ranking,
    predict_top3_classifier,
)
from .registry import filter_registry, load_benchmark_registry
from .settings import RetrievalTrainingConfig, ScoreCalibrationConfig


def _timestamped_output_dir(output_root: str) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = Path(output_root) / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _require_existing_manifest(manifest_path: str | None) -> str:
    if not manifest_path:
        raise ValueError(
            "Manifest path is required. Run `python -m selection_training.cli benchmark-run` "
            "first and pass the resulting output_manifest.json with `--manifest`."
        )
    if not Path(manifest_path).exists():
        raise FileNotFoundError(
            f"Manifest not found at {manifest_path}. Run `benchmark-run` first or pass a valid "
            "`--manifest` path."
        )
    return manifest_path


def _config_to_yaml(config: Mapping[str, Mapping[str, Any]]) -> str:
    lines: list[str] = []
    for algorithm_name in sorted(config):
        algorithm_config = config[algorithm_name]
        lines.append(f"{algorithm_name}:")
        lines.append(f"  bias: {float(algorithm_config.get('bias', 0.0)):.10f}")
        lines.append("  weights:")
        weights = algorithm_config.get("weights", {}) or {}
        for feature_name in ALL_FEATURE_NAMES:
            lines.append(f"    {feature_name}: {float(weights.get(feature_name, 0.0)):.10f}")
    return "\n".join(lines) + "\n"


def _selected_algorithm_names(
    calibration_table: pd.DataFrame,
    selected_algorithms: Sequence[str] | None,
) -> tuple[str, ...]:
    if selected_algorithms:
        return tuple(selected_algorithms)
    return tuple(sorted(calibration_table["algorithm_name"].dropna().unique().tolist()))


def _method_metric_rows(
    frame: pd.DataFrame,
    *,
    dataset_name: str,
    split_name: str,
) -> list[dict[str, Any]]:
    manual_frame = rank_scores(
        frame.copy(),
        score_column="manual_pre_run_score",
        rank_column="manual_predicted_rank_by_score_rescored",
    )
    learned_frame = rank_scores(
        frame.copy(),
        score_column="learned_predicted_score",
        rank_column="learned_predicted_rank",
    )
    return [
        dataset_metric_row(
            manual_frame,
            dataset_name=dataset_name,
            split_name=split_name,
            method_name="manual",
            predicted_score_column="manual_pre_run_score",
            predicted_rank_column="manual_predicted_rank_by_score_rescored",
        ),
        dataset_metric_row(
            learned_frame,
            dataset_name=dataset_name,
            split_name=split_name,
            method_name="learned_elastic_net",
            predicted_score_column="learned_predicted_score",
            predicted_rank_column="learned_predicted_rank",
        ),
    ]


def _retrieval_dataset_metrics_for_methods(
    frame: pd.DataFrame,
    *,
    dataset_name: str,
    split_name: str,
) -> list[dict[str, Any]]:
    method_specs = [
        ("manual", "manual_pre_run_score", "manual_predicted_rank_by_score_rescored"),
        ("learned_elastic_net", "learned_predicted_score", "learned_predicted_rank"),
        ("top3_classification", "top3_classifier_score", "top3_classifier_rank"),
        ("pairwise_linear_ranking", "pairwise_ranking_score", "pairwise_ranking_rank"),
        ("pairwise_lite_ranking", "pairwise_lite_score", "pairwise_lite_rank"),
    ]
    rows: list[dict[str, Any]] = []
    for method_name, score_column, rank_column in method_specs:
        method_frame = rank_scores(frame.copy(), score_column=score_column, rank_column=rank_column)
        rows.append(
            dataset_metric_row(
                method_frame,
                dataset_name=dataset_name,
                split_name=split_name,
                method_name=method_name,
                predicted_score_column=score_column,
                predicted_rank_column=rank_column,
            )
        )
    return rows


def run_score_calibration(
    config: ScoreCalibrationConfig | None = None,
) -> dict[str, Any]:
    config = config or ScoreCalibrationConfig()
    manifest_path = _require_existing_manifest(config.manifest_path)
    registry = load_benchmark_registry(config.registry_path)
    data_modalities = (config.benchmark_track,) if config.benchmark_track == "discrete" else None
    registry = filter_registry(
        registry,
        dataset_names=config.selected_benchmarks,
        data_modalities=data_modalities,
    )

    calibration_table, per_dataset_runs = build_calibration_table_from_existing_outputs(
        registry=registry,
        manifest_path=manifest_path,
        manual_score_profile=config.manual_score_profile,
        selected_algorithms=config.selected_algorithms,
    )
    algorithm_names = _selected_algorithm_names(calibration_table, config.selected_algorithms)
    calibration_table = calibration_table[
        calibration_table["algorithm_name"].isin(set(algorithm_names))
    ].copy()

    exact_train_frame, exact_eval_frame, external_frame = split_calibration_frames(
        calibration_table,
        benchmark_track=config.benchmark_track,
    )

    complete_exact_train_datasets: list[str] = []
    complete_exact_eval_datasets: list[str] = []
    complete_external_datasets: list[str] = []
    if config.require_complete_algorithm_coverage:
        exact_train_frame, complete_exact_train_datasets = filter_complete_datasets(
            exact_train_frame,
            algorithm_names=algorithm_names,
        )
        exact_eval_frame, complete_exact_eval_datasets = filter_complete_datasets(
            exact_eval_frame,
            algorithm_names=algorithm_names,
        )
        external_frame, complete_external_datasets = filter_complete_datasets(
            external_frame,
            algorithm_names=algorithm_names,
        )
        allowed_dataset_names = (
            set(complete_exact_train_datasets)
            | set(complete_exact_eval_datasets)
            | set(complete_external_datasets)
        )
        calibration_table = calibration_table[
            calibration_table["dataset_name"].isin(allowed_dataset_names)
        ].copy()

    if exact_train_frame.empty:
        raise ValueError("No exact training rows are available after filtering.")

    pooled_feature_names = tuple(config.pooled_feature_names or DEFAULT_POOLED_FEATURE_NAMES)
    final_model_payload: dict[str, Any] = {}
    fold_prediction_frames: list[pd.DataFrame] = []
    dataset_metric_rows: list[dict[str, Any]] = []

    for held_out_dataset in sorted(exact_train_frame["dataset_name"].dropna().unique()):
        training_frame = exact_train_frame[
            exact_train_frame["dataset_name"] != held_out_dataset
        ].copy()
        held_out_rows = exact_train_frame[
            exact_train_frame["dataset_name"] == held_out_dataset
        ].copy()

        if config.calibration_mode == "pooled_common_subset":
            learned_config, _ = fit_pooled_model(
                training_frame,
                algorithm_names=algorithm_names,
                feature_names=pooled_feature_names,
                alpha=config.elastic_net_alpha,
                l1_ratio=config.elastic_net_l1_ratio,
                max_iter=config.elastic_net_max_iter,
            )
        else:
            learned_config = fit_algorithm_models(
                training_frame,
                algorithm_names=algorithm_names,
                alpha=config.elastic_net_alpha,
                l1_ratio=config.elastic_net_l1_ratio,
                max_iter=config.elastic_net_max_iter,
            )

        predicted_frame = predict_dataset_with_config(
            held_out_rows,
            learned_config=learned_config,
            score_column_name="learned_predicted_score",
            rank_column_name="learned_predicted_rank",
        )
        predicted_frame["split_name"] = "exact_lodo_train"
        predicted_frame["held_out_dataset"] = held_out_dataset
        fold_prediction_frames.append(predicted_frame)
        dataset_metric_rows.extend(
            _method_metric_rows(
                predicted_frame,
                dataset_name=held_out_dataset,
                split_name="exact_lodo_train",
            )
        )

    if config.calibration_mode == "pooled_common_subset":
        final_learned_config, final_model_payload = fit_pooled_model(
            exact_train_frame,
            algorithm_names=algorithm_names,
            feature_names=pooled_feature_names,
            alpha=config.elastic_net_alpha,
            l1_ratio=config.elastic_net_l1_ratio,
            max_iter=config.elastic_net_max_iter,
        )
    else:
        final_learned_config = fit_algorithm_models(
            exact_train_frame,
            algorithm_names=algorithm_names,
            alpha=config.elastic_net_alpha,
            l1_ratio=config.elastic_net_l1_ratio,
            max_iter=config.elastic_net_max_iter,
        )

    exact_eval_prediction_frames: list[pd.DataFrame] = []
    for dataset_name in sorted(exact_eval_frame["dataset_name"].dropna().unique()):
        dataset_rows = exact_eval_frame[exact_eval_frame["dataset_name"] == dataset_name].copy()
        predicted_frame = predict_dataset_with_config(
            dataset_rows,
            learned_config=final_learned_config,
            score_column_name="learned_predicted_score",
            rank_column_name="learned_predicted_rank",
        )
        predicted_frame["split_name"] = "exact_eval"
        exact_eval_prediction_frames.append(predicted_frame)
        dataset_metric_rows.extend(
            _method_metric_rows(
                predicted_frame,
                dataset_name=dataset_name,
                split_name="exact_eval",
            )
        )

    external_prediction_frames: list[pd.DataFrame] = []
    for dataset_name in sorted(external_frame["dataset_name"].dropna().unique()):
        dataset_rows = external_frame[external_frame["dataset_name"] == dataset_name].copy()
        predicted_frame = predict_dataset_with_config(
            dataset_rows,
            learned_config=final_learned_config,
            score_column_name="learned_predicted_score",
            rank_column_name="learned_predicted_rank",
        )
        predicted_frame["split_name"] = "external_eval"
        external_prediction_frames.append(predicted_frame)
        dataset_metric_rows.extend(
            _method_metric_rows(
                predicted_frame,
                dataset_name=dataset_name,
                split_name="external_eval",
            )
        )

    fold_predictions_table = (
        pd.concat(fold_prediction_frames, ignore_index=True)
        if fold_prediction_frames
        else pd.DataFrame()
    )
    exact_eval_predictions_table = (
        pd.concat(exact_eval_prediction_frames, ignore_index=True)
        if exact_eval_prediction_frames
        else pd.DataFrame()
    )
    external_predictions_table = (
        pd.concat(external_prediction_frames, ignore_index=True)
        if external_prediction_frames
        else pd.DataFrame()
    )
    dataset_metrics_table = pd.DataFrame(dataset_metric_rows).sort_values(
        ["split_name", "dataset_name", "method"],
        kind="mergesort",
    )
    exact_train_average_metrics = aggregate_metric_rows(
        dataset_metrics_table,
        split_name="exact_lodo_train",
    )
    exact_eval_average_metrics = aggregate_metric_rows(
        dataset_metrics_table,
        split_name="exact_eval",
    )
    external_average_metrics = aggregate_metric_rows(
        dataset_metrics_table,
        split_name="external_eval",
    )
    method_comparison_table = wide_method_comparison(dataset_metrics_table)

    output_dir = _timestamped_output_dir(config.output_root)
    calibration_table.to_csv(output_dir / "aggregated_calibration_table.csv", index=False)
    if config.selected_algorithms:
        calibration_table.to_csv(output_dir / "common_subset_calibration_table.csv", index=False)
    fold_predictions_table.to_csv(output_dir / "leave_one_dataset_out_fold_results.csv", index=False)
    exact_eval_predictions_table.to_csv(output_dir / "exact_eval_predictions.csv", index=False)
    external_predictions_table.to_csv(output_dir / "external_eval_predictions.csv", index=False)
    dataset_metrics_table.to_csv(output_dir / "dataset_level_metrics.csv", index=False)
    exact_train_average_metrics.to_csv(output_dir / "exact_calibration_average_metrics.csv", index=False)
    exact_train_average_metrics.to_csv(output_dir / "exact_train_average_metrics.csv", index=False)
    exact_eval_average_metrics.to_csv(output_dir / "exact_eval_average_metrics.csv", index=False)
    external_average_metrics.to_csv(output_dir / "external_eval_average_metrics.csv", index=False)
    method_comparison_table.to_csv(output_dir / "method_comparison_by_dataset.csv", index=False)
    (output_dir / "learned_score_config.json").write_text(json.dumps(final_learned_config, indent=2))
    (output_dir / "learned_score_config.yaml").write_text(_config_to_yaml(final_learned_config))
    if final_model_payload:
        (output_dir / "learned_pooled_model.json").write_text(json.dumps(final_model_payload, indent=2))
    (output_dir / "complete_exact_datasets.json").write_text(
        json.dumps(sorted(complete_exact_train_datasets), indent=2)
    )
    (output_dir / "complete_exact_train_datasets.json").write_text(
        json.dumps(sorted(complete_exact_train_datasets), indent=2)
    )
    (output_dir / "complete_exact_eval_datasets.json").write_text(
        json.dumps(sorted(complete_exact_eval_datasets), indent=2)
    )
    (output_dir / "complete_external_datasets.json").write_text(
        json.dumps(sorted(complete_external_datasets), indent=2)
    )
    (output_dir / "per_dataset_runs.json").write_text(json.dumps(per_dataset_runs, indent=2))
    (output_dir / "calibration_config.json").write_text(json.dumps(asdict(config), indent=2))
    summary_text = build_summary_text(
        benchmark_track=config.benchmark_track,
        calibration_mode=config.calibration_mode,
        exact_train_average_metrics=exact_train_average_metrics,
        exact_eval_average_metrics=exact_eval_average_metrics,
        external_average_metrics=external_average_metrics,
        algorithm_names=algorithm_names,
        pooled_feature_names=pooled_feature_names,
    )
    (output_dir / "summary.txt").write_text(summary_text)

    return {
        "output_dir": str(output_dir),
        "final_learned_config": final_learned_config,
        "dataset_metrics_table": dataset_metrics_table,
        "exact_train_average_metrics": exact_train_average_metrics,
        "exact_eval_average_metrics": exact_eval_average_metrics,
        "external_average_metrics": external_average_metrics,
        "summary_text": summary_text,
    }


def run_retrieval_training(
    config: RetrievalTrainingConfig | None = None,
) -> dict[str, Any]:
    config = config or RetrievalTrainingConfig()
    manifest_path = _require_existing_manifest(config.manifest_path)
    registry = load_benchmark_registry(config.registry_path)
    registry = filter_registry(
        registry,
        dataset_names=config.selected_benchmarks,
        data_modalities=(config.benchmark_track,),
    )
    calibration_table, per_dataset_runs = build_calibration_table_from_existing_outputs(
        registry=registry,
        manifest_path=manifest_path,
        manual_score_profile=config.manual_score_profile,
        selected_algorithms=config.selected_algorithms,
    )

    algorithm_names = _selected_algorithm_names(calibration_table, config.selected_algorithms)
    calibration_table = calibration_table[
        calibration_table["algorithm_name"].isin(set(algorithm_names))
    ].copy()

    exact_train_frame, exact_eval_frame, external_frame = split_calibration_frames(
        calibration_table,
        benchmark_track=config.benchmark_track,
    )

    complete_exact_train_datasets: list[str] = []
    complete_exact_eval_datasets: list[str] = []
    complete_external_datasets: list[str] = []
    if config.require_complete_algorithm_coverage:
        exact_train_frame, complete_exact_train_datasets = filter_complete_datasets(
            exact_train_frame,
            algorithm_names=algorithm_names,
        )
        exact_eval_frame, complete_exact_eval_datasets = filter_complete_datasets(
            exact_eval_frame,
            algorithm_names=algorithm_names,
        )
        external_frame, complete_external_datasets = filter_complete_datasets(
            external_frame,
            algorithm_names=algorithm_names,
        )
        allowed_dataset_names = (
            set(complete_exact_train_datasets)
            | set(complete_exact_eval_datasets)
            | set(complete_external_datasets)
        )
        calibration_table = calibration_table[
            calibration_table["dataset_name"].isin(allowed_dataset_names)
        ].copy()

    if exact_train_frame.empty:
        raise ValueError("No exact training rows are available after filtering.")

    feature_names = tuple(config.pooled_feature_names or DEFAULT_POOLED_FEATURE_NAMES)
    pairwise_lite_feature_names = tuple(
        config.pairwise_lite_feature_names or DEFAULT_PAIRWISE_LITE_FEATURE_NAMES
    )
    dataset_metric_rows: list[dict[str, Any]] = []
    fold_prediction_frames: list[pd.DataFrame] = []

    for held_out_dataset in sorted(exact_train_frame["dataset_name"].dropna().unique()):
        training_frame = exact_train_frame[
            exact_train_frame["dataset_name"] != held_out_dataset
        ].copy()
        held_out_rows = exact_train_frame[
            exact_train_frame["dataset_name"] == held_out_dataset
        ].copy()

        elastic_config, _ = fit_pooled_model(
            training_frame,
            algorithm_names=algorithm_names,
            feature_names=feature_names,
            alpha=config.elastic_net_alpha,
            l1_ratio=config.elastic_net_l1_ratio,
            max_iter=config.elastic_net_max_iter,
        )
        top3_model, top3_payload = fit_top3_classifier(
            training_frame,
            algorithm_names=algorithm_names,
            feature_names=feature_names,
            c_value=config.logistic_c,
            max_iter=config.logistic_max_iter,
        )
        pairwise_model, pairwise_payload = fit_pairwise_linear_ranking(
            training_frame,
            algorithm_names=algorithm_names,
            feature_names=feature_names,
            c_value=config.logistic_c,
            max_iter=config.logistic_max_iter,
        )
        pairwise_lite_model, pairwise_lite_payload = fit_pairwise_linear_ranking(
            training_frame,
            algorithm_names=algorithm_names,
            feature_names=pairwise_lite_feature_names,
            c_value=config.pairwise_lite_c,
            max_iter=config.logistic_max_iter,
            model_variant="pairwise_lite_ranking",
        )

        predicted = predict_dataset_with_config(
            held_out_rows,
            learned_config=elastic_config,
            score_column_name="learned_predicted_score",
            rank_column_name="learned_predicted_rank",
        )
        predicted = predict_top3_classifier(
            predicted,
            model=top3_model,
            model_payload=top3_payload,
            algorithm_names=algorithm_names,
            feature_names=feature_names,
        )
        predicted = predict_pairwise_linear_ranking(
            predicted,
            model=pairwise_model,
            model_payload=pairwise_payload,
            algorithm_names=algorithm_names,
            feature_names=feature_names,
        )
        predicted = predict_pairwise_linear_ranking(
            predicted,
            model=pairwise_lite_model,
            model_payload=pairwise_lite_payload,
            algorithm_names=algorithm_names,
            feature_names=pairwise_lite_feature_names,
            score_column="pairwise_lite_score",
            rank_column="pairwise_lite_rank",
        )
        predicted["split_name"] = "exact_lodo_train"
        predicted["held_out_dataset"] = held_out_dataset
        fold_prediction_frames.append(predicted)
        dataset_metric_rows.extend(
            _retrieval_dataset_metrics_for_methods(
                predicted,
                dataset_name=held_out_dataset,
                split_name="exact_lodo_train",
            )
        )

    final_elastic_config, final_elastic_payload = fit_pooled_model(
        exact_train_frame,
        algorithm_names=algorithm_names,
        feature_names=feature_names,
        alpha=config.elastic_net_alpha,
        l1_ratio=config.elastic_net_l1_ratio,
        max_iter=config.elastic_net_max_iter,
    )
    final_top3_model, final_top3_payload = fit_top3_classifier(
        exact_train_frame,
        algorithm_names=algorithm_names,
        feature_names=feature_names,
        c_value=config.logistic_c,
        max_iter=config.logistic_max_iter,
    )
    final_pairwise_model, final_pairwise_payload = fit_pairwise_linear_ranking(
        exact_train_frame,
        algorithm_names=algorithm_names,
        feature_names=feature_names,
        c_value=config.logistic_c,
        max_iter=config.logistic_max_iter,
    )
    final_pairwise_lite_model, final_pairwise_lite_payload = fit_pairwise_linear_ranking(
        exact_train_frame,
        algorithm_names=algorithm_names,
        feature_names=pairwise_lite_feature_names,
        c_value=config.pairwise_lite_c,
        max_iter=config.logistic_max_iter,
        model_variant="pairwise_lite_ranking",
    )

    def predict_split(frame: pd.DataFrame, split_name: str) -> pd.DataFrame:
        outputs: list[pd.DataFrame] = []
        for dataset_name in sorted(frame["dataset_name"].dropna().unique()):
            dataset_rows = frame[frame["dataset_name"] == dataset_name].copy()
            predicted = predict_dataset_with_config(
                dataset_rows,
                learned_config=final_elastic_config,
                score_column_name="learned_predicted_score",
                rank_column_name="learned_predicted_rank",
            )
            predicted = predict_top3_classifier(
                predicted,
                model=final_top3_model,
                model_payload=final_top3_payload,
                algorithm_names=algorithm_names,
                feature_names=feature_names,
            )
            predicted = predict_pairwise_linear_ranking(
                predicted,
                model=final_pairwise_model,
                model_payload=final_pairwise_payload,
                algorithm_names=algorithm_names,
                feature_names=feature_names,
            )
            predicted = predict_pairwise_linear_ranking(
                predicted,
                model=final_pairwise_lite_model,
                model_payload=final_pairwise_lite_payload,
                algorithm_names=algorithm_names,
                feature_names=pairwise_lite_feature_names,
                score_column="pairwise_lite_score",
                rank_column="pairwise_lite_rank",
            )
            predicted["split_name"] = split_name
            outputs.append(predicted)
            dataset_metric_rows.extend(
                _retrieval_dataset_metrics_for_methods(
                    predicted,
                    dataset_name=dataset_name,
                    split_name=split_name,
                )
            )
        return pd.concat(outputs, ignore_index=True) if outputs else pd.DataFrame()

    fold_predictions_table = (
        pd.concat(fold_prediction_frames, ignore_index=True)
        if fold_prediction_frames
        else pd.DataFrame()
    )
    exact_eval_predictions = predict_split(exact_eval_frame, "exact_eval")
    external_predictions = predict_split(external_frame, "external_eval")

    dataset_metrics_table = pd.DataFrame(dataset_metric_rows).sort_values(
        ["split_name", "dataset_name", "method"],
        kind="mergesort",
    )
    exact_train_average_metrics = aggregate_metric_rows(
        dataset_metrics_table,
        split_name="exact_lodo_train",
    )
    exact_eval_average_metrics = aggregate_metric_rows(
        dataset_metrics_table,
        split_name="exact_eval",
    )
    external_average_metrics = aggregate_metric_rows(
        dataset_metrics_table,
        split_name="external_eval",
    )
    method_comparison_table = wide_method_comparison(dataset_metrics_table)

    output_dir = _timestamped_output_dir(config.output_root)
    calibration_table.to_csv(output_dir / "aggregated_calibration_table.csv", index=False)
    fold_predictions_table.to_csv(output_dir / "leave_one_dataset_out_fold_results.csv", index=False)
    exact_eval_predictions.to_csv(output_dir / "exact_eval_predictions.csv", index=False)
    external_predictions.to_csv(output_dir / "external_eval_predictions.csv", index=False)
    dataset_metrics_table.to_csv(output_dir / "dataset_level_metrics.csv", index=False)
    exact_train_average_metrics.to_csv(output_dir / "exact_train_average_metrics.csv", index=False)
    exact_eval_average_metrics.to_csv(output_dir / "exact_eval_average_metrics.csv", index=False)
    external_average_metrics.to_csv(output_dir / "external_eval_average_metrics.csv", index=False)
    method_comparison_table.to_csv(output_dir / "method_comparison_by_dataset.csv", index=False)
    (output_dir / "elastic_net_model.json").write_text(json.dumps(final_elastic_payload, indent=2))
    (output_dir / "top3_classifier_model.json").write_text(json.dumps(final_top3_payload, indent=2))
    (output_dir / "pairwise_ranking_model.json").write_text(
        json.dumps(final_pairwise_payload, indent=2)
    )
    (output_dir / "pairwise_lite_model.json").write_text(
        json.dumps(final_pairwise_lite_payload, indent=2)
    )
    (output_dir / "complete_exact_train_datasets.json").write_text(
        json.dumps(sorted(complete_exact_train_datasets), indent=2)
    )
    (output_dir / "complete_exact_eval_datasets.json").write_text(
        json.dumps(sorted(complete_exact_eval_datasets), indent=2)
    )
    (output_dir / "complete_external_datasets.json").write_text(
        json.dumps(sorted(complete_external_datasets), indent=2)
    )
    (output_dir / "per_dataset_runs.json").write_text(json.dumps(per_dataset_runs, indent=2))
    (output_dir / "retrieval_training_config.json").write_text(
        json.dumps(asdict(config), indent=2)
    )
    summary_text = build_summary_text(
        benchmark_track=config.benchmark_track,
        calibration_mode="retrieval_comparison",
        exact_train_average_metrics=exact_train_average_metrics,
        exact_eval_average_metrics=exact_eval_average_metrics,
        external_average_metrics=external_average_metrics,
        algorithm_names=algorithm_names,
        pooled_feature_names=feature_names,
    )
    (output_dir / "summary.txt").write_text(summary_text)

    return {
        "output_dir": str(output_dir),
        "dataset_metrics_table": dataset_metrics_table,
        "exact_train_average_metrics": exact_train_average_metrics,
        "exact_eval_average_metrics": exact_eval_average_metrics,
        "external_average_metrics": external_average_metrics,
        "summary_text": summary_text,
    }
