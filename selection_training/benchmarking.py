from __future__ import annotations

import json
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .constants import ALL_FEATURE_NAMES, DEFAULT_DISCRETE_ALGORITHMS, GRAPH_FEATURE_NAMES, METADATA_FEATURE_NAMES
from .contracts import AlgorithmRunRecord
from .discovery.base import AlgorithmConfig
from .discovery.factory import build_algorithm_from_config, load_algorithm_catalog
from .feature_engineering import build_proxy_graph, extract_graph_metrics, extract_metadata_features, split_feature_tables
from .oct.grid import build_oct_grid
from .oct.orchestrator import run_oct_sweep
from .profiles import resolve_score_profile
from .registry import filter_registry, load_benchmark_registry
from .scoring import compute_algorithm_scores
from .settings import BenchmarkRunConfig
from .truth import evaluate_graph_against_ground_truth, load_ground_truth_graph


STRUCTURAL_TARGET_WEIGHTS: tuple[float, float] = (0.6, 0.4)
DIRECTED_TARGET_WEIGHTS: tuple[float, float] = (0.7, 0.3)
COMBINED_TARGET_WEIGHTS: tuple[float, float] = (0.7, 0.3)


def load_dataset(path: str, *, max_rows: int | None = None) -> pd.DataFrame:
    df = pd.read_csv(path)
    if max_rows is not None:
        return df.head(int(max_rows)).copy()
    return df


def _algorithm_family(algorithm_name: str) -> str:
    if algorithm_name in {"PC_discrete", "FCI"}:
        return "constraint_based"
    if algorithm_name in {"MMHC"}:
        return "hybrid"
    if algorithm_name in {"BOSS", "GRaSP"}:
        return "permutation_based"
    if algorithm_name in {"GES", "HC", "Tabu", "K2"}:
        return "score_based"
    return "other"


def _compute_run_metrics(graph_result) -> dict[str, Any]:
    adj = graph_result.adj_matrix
    n = len(graph_result.nodes)
    possible_pairs = max(1, n * (n - 1) // 2)
    pair_count = 0
    directed_pairs = 0
    partially_oriented_pairs = 0
    for i in range(n):
        for j in range(i + 1, n):
            if adj[i][j] != 0 or adj[j][i] != 0:
                pair_count += 1
                if adj[i][j] > 0 or adj[j][i] > 0:
                    directed_pairs += 1
                if adj[i][j] < 0 or adj[j][i] < 0:
                    partially_oriented_pairs += 1
    return {
        "node_count": n,
        "edge_count": pair_count,
        "density": round(pair_count / possible_pairs, 4),
        "directed_pair_count": directed_pairs,
        "partially_oriented_pair_count": partially_oriented_pairs,
        "graph_type": graph_result.graph_type,
    }


def _run_selected_config(
    *,
    df: pd.DataFrame,
    algorithm_name: str,
    hyperparams: dict[str, Any],
    catalog: dict[str, Any],
) -> AlgorithmRunRecord:
    start = time.perf_counter()
    try:
        algo = build_algorithm_from_config(
            AlgorithmConfig(name=algorithm_name, hyperparams=dict(hyperparams)),
            catalog,
        )
    except Exception as exc:
        return AlgorithmRunRecord(
            algorithm_name=algorithm_name,
            status="build_failed",
            runtime_seconds=time.perf_counter() - start,
            hyperparams=dict(hyperparams),
            error=str(exc),
        )

    try:
        graph_result = algo.run(df)
    except Exception as exc:
        return AlgorithmRunRecord(
            algorithm_name=algorithm_name,
            status="run_failed",
            runtime_seconds=time.perf_counter() - start,
            hyperparams=dict(hyperparams),
            error=str(exc),
        )

    return AlgorithmRunRecord(
        algorithm_name=algorithm_name,
        status="success",
        runtime_seconds=time.perf_counter() - start,
        hyperparams=dict(hyperparams),
        graph_result=graph_result,
        metrics=_compute_run_metrics(graph_result),
    )


def _inverse_minmax_series(values: pd.Series) -> pd.Series:
    result = pd.Series(np.nan, index=values.index, dtype=float)
    valid = values.dropna().astype(float)
    if valid.empty:
        return result
    min_value = float(valid.min())
    max_value = float(valid.max())
    if np.isclose(min_value, max_value):
        result.loc[valid.index] = 1.0
        return result
    result.loc[valid.index] = 1.0 - ((valid - min_value) / (max_value - min_value))
    return result


def _rank_by_columns(
    frame: pd.DataFrame,
    *,
    sort_columns: Sequence[str],
    ascending: Sequence[bool],
    rank_column: str,
) -> pd.DataFrame:
    ranked = frame.sort_values(
        list(sort_columns),
        ascending=list(ascending),
        kind="mergesort",
    ).reset_index(drop=True)
    ranked[rank_column] = np.arange(1, len(ranked) + 1)
    return ranked


def evaluate_run_records(
    run_records: Sequence[AlgorithmRunRecord],
    truth,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for record in run_records:
        row: dict[str, Any] = {
            "algorithm_name": record.algorithm_name,
            "algorithm_family": _algorithm_family(record.algorithm_name),
            "run_status": record.status,
            "runtime_seconds": float(record.runtime_seconds),
            "shd": np.nan,
            "normalized_inverse_shd": np.nan,
            "adjacency_precision": np.nan,
            "adjacency_recall": np.nan,
            "adjacency_f1": np.nan,
            "directed_precision": np.nan,
            "directed_recall": np.nan,
            "directed_f1": np.nan,
            "orientation_accuracy_on_recovered_edges": np.nan,
            "structural_score": np.nan,
            "directed_score": np.nan,
            "combined_score": np.nan,
            "actual_rank_by_shd": np.nan,
            "actual_structural_rank": np.nan,
            "actual_directed_rank": np.nan,
            "actual_combined_rank": np.nan,
            "error_message": record.error,
            "selected_hyperparams": json.dumps(record.hyperparams, sort_keys=True),
        }
        if record.succeeded and record.graph_result is not None:
            evaluation = evaluate_graph_against_ground_truth(record.graph_result, truth)
            if evaluation.get("status") == "evaluated":
                row.update(
                    {
                        "shd": float(evaluation["shd"]),
                        "adjacency_precision": float(evaluation["adjacency_precision"]),
                        "adjacency_recall": float(evaluation["adjacency_recall"]),
                        "adjacency_f1": float(evaluation["adjacency_f1"]),
                        "directed_precision": float(evaluation["directed_precision"]),
                        "directed_recall": float(evaluation["directed_recall"]),
                        "directed_f1": float(evaluation["directed_f1"]),
                        "orientation_accuracy_on_recovered_edges": float(
                            evaluation["orientation_accuracy_on_recovered_edges"]
                        ),
                    }
                )
            else:
                row["error_message"] = evaluation.get("status", "evaluation_failed")
        rows.append(row)

    performance_table = pd.DataFrame(rows)
    rankable = performance_table[performance_table["shd"].notna()].copy()
    if not rankable.empty:
        rankable["normalized_inverse_shd"] = _inverse_minmax_series(rankable["shd"])
        structural_shd_weight, structural_adj_weight = STRUCTURAL_TARGET_WEIGHTS
        directed_f1_weight, directed_orientation_weight = DIRECTED_TARGET_WEIGHTS
        combined_structural_weight, combined_directed_weight = COMBINED_TARGET_WEIGHTS
        rankable["structural_score"] = (
            structural_shd_weight * rankable["normalized_inverse_shd"]
            + structural_adj_weight * rankable["adjacency_f1"]
        )
        rankable["directed_score"] = (
            directed_f1_weight * rankable["directed_f1"]
            + directed_orientation_weight * rankable["orientation_accuracy_on_recovered_edges"]
        )
        rankable["combined_score"] = (
            combined_structural_weight * rankable["structural_score"]
            + combined_directed_weight * rankable["directed_score"]
        )

        shd_ranked = _rank_by_columns(
            rankable,
            sort_columns=["shd", "adjacency_f1", "algorithm_name"],
            ascending=[True, False, True],
            rank_column="actual_rank_by_shd",
        )
        structural_ranked = _rank_by_columns(
            rankable,
            sort_columns=["structural_score", "shd", "adjacency_f1", "algorithm_name"],
            ascending=[False, True, False, True],
            rank_column="actual_structural_rank",
        )
        directed_ranked = _rank_by_columns(
            rankable,
            sort_columns=["directed_score", "directed_f1", "orientation_accuracy_on_recovered_edges", "algorithm_name"],
            ascending=[False, False, False, True],
            rank_column="actual_directed_rank",
        )
        combined_ranked = _rank_by_columns(
            rankable,
            sort_columns=["combined_score", "structural_score", "directed_score", "algorithm_name"],
            ascending=[False, False, False, True],
            rank_column="actual_combined_rank",
        )
        for column_name, ranked in {
            "normalized_inverse_shd": rankable,
            "structural_score": rankable,
            "directed_score": rankable,
            "combined_score": rankable,
            "actual_rank_by_shd": shd_ranked,
            "actual_structural_rank": structural_ranked,
            "actual_directed_rank": directed_ranked,
            "actual_combined_rank": combined_ranked,
        }.items():
            mapping = ranked.set_index("algorithm_name")[column_name].to_dict()
            performance_table[column_name] = performance_table["algorithm_name"].map(mapping)

    return performance_table.sort_values(["algorithm_name"], kind="mergesort").reset_index(drop=True)


def _build_dataset_artifacts(
    *,
    df: pd.DataFrame,
    algorithm_names: Sequence[str],
    score_config: Mapping[str, Mapping[str, Any]],
    correlation_threshold: float = 0.30,
) -> tuple[dict[str, float], dict[str, float], dict[str, float], pd.DataFrame, pd.DataFrame]:
    metadata_features = extract_metadata_features(df)
    proxy_graph, _ = build_proxy_graph(df, correlation_threshold=correlation_threshold)
    graph_metrics = extract_graph_metrics(proxy_graph)
    combined_features = {**metadata_features, **graph_metrics}
    pre_run_scores_table, score_contributions_table, normalized_features = compute_algorithm_scores(
        combined_features,
        algorithm_score_config={name: score_config[name] for name in algorithm_names},
    )
    return (
        metadata_features,
        graph_metrics,
        normalized_features,
        pre_run_scores_table,
        score_contributions_table,
    )


def _build_comparison_table(
    *,
    pre_run_scores_table: pd.DataFrame,
    performance_table: pd.DataFrame,
) -> pd.DataFrame:
    comparison_table = pre_run_scores_table.merge(
        performance_table,
        on="algorithm_name",
        how="left",
    )
    comparison_table["shd_rank_difference"] = (
        comparison_table["predicted_rank_by_score"] - comparison_table["actual_rank_by_shd"]
    )
    comparison_table["structural_rank_difference"] = (
        comparison_table["predicted_rank_by_score"] - comparison_table["actual_structural_rank"]
    )
    comparison_table["directed_rank_difference"] = (
        comparison_table["predicted_rank_by_score"] - comparison_table["actual_directed_rank"]
    )
    comparison_table["combined_rank_difference"] = (
        comparison_table["predicted_rank_by_score"] - comparison_table["actual_combined_rank"]
    )
    comparison_table = comparison_table.rename(
        columns={
            "predicted_rank_by_score": "manual_predicted_rank_by_score_rescored",
            "pre_run_score": "pre_run_score",
        }
    )
    return comparison_table.sort_values(["algorithm_name"], kind="mergesort").reset_index(drop=True)


def _build_calibration_rows(
    *,
    registry_record,
    comparison_table: pd.DataFrame,
    metadata_features: Mapping[str, float],
    graph_metrics: Mapping[str, float],
    normalized_features: Mapping[str, float],
    score_profile_name: str,
    output_dir: str,
) -> list[dict[str, Any]]:
    raw_features = {**metadata_features, **graph_metrics}
    rows: list[dict[str, Any]] = []
    for _, row in comparison_table.iterrows():
        output_row: dict[str, Any] = {
            "dataset_name": registry_record.dataset_name,
            "data_modality": registry_record.data_modality,
            "truth_type": registry_record.truth_type,
            "observational_only": int(registry_record.observational_only),
            "enabled_for_calibration": int(registry_record.enabled_for_calibration),
            "enabled_for_external_eval": int(registry_record.enabled_for_external_eval),
            "enabled_for_discrete_train": int(registry_record.enabled_for_discrete_train),
            "enabled_for_discrete_eval": int(registry_record.enabled_for_discrete_eval),
            "manual_score_profile": score_profile_name,
            "algorithm_name": str(row["algorithm_name"]),
            "algorithm_family": str(row.get("algorithm_family", _algorithm_family(str(row["algorithm_name"])))),
            "run_status": row.get("run_status"),
            "runtime_seconds": row.get("runtime_seconds"),
            "manual_pre_run_score": row.get("pre_run_score"),
            "manual_predicted_rank_by_score": row.get("manual_predicted_rank_by_score_rescored"),
            "shd": row.get("shd"),
            "normalized_inverse_shd": row.get("normalized_inverse_shd"),
            "adjacency_f1": row.get("adjacency_f1"),
            "directed_f1": row.get("directed_f1"),
            "orientation_accuracy_on_recovered_edges": row.get("orientation_accuracy_on_recovered_edges"),
            "structural_score": row.get("structural_score"),
            "directed_score": row.get("directed_score"),
            "combined_score": row.get("combined_score"),
            "actual_rank_by_shd": row.get("actual_rank_by_shd"),
            "actual_structural_rank": row.get("actual_structural_rank"),
            "actual_directed_rank": row.get("actual_directed_rank"),
            "actual_combined_rank": row.get("actual_combined_rank"),
            "actual_top3_member": (
                float(int(float(row["actual_combined_rank"]) <= 3.0))
                if pd.notna(row.get("actual_combined_rank"))
                else np.nan
            ),
            "actual_top4_member": (
                float(int(float(row["actual_combined_rank"]) <= 4.0))
                if pd.notna(row.get("actual_combined_rank"))
                else np.nan
            ),
            "source_run_dir": output_dir,
        }
        for feature_name in ALL_FEATURE_NAMES:
            output_row[feature_name] = raw_features.get(feature_name, np.nan)
            output_row[f"normalized__{feature_name}"] = normalized_features.get(feature_name, np.nan)
        rows.append(output_row)
    return rows


def _build_summary_text(dataset_name: str, comparison_table: pd.DataFrame, selected_configs: dict[str, dict[str, Any]]) -> str:
    lines = [f"Dataset: {dataset_name}", "Selected OCT configs:"]
    for algorithm_name in sorted(selected_configs):
        payload = selected_configs[algorithm_name]
        lines.append(
            f"- {algorithm_name}: oct_score={payload.get('oct_score')}, "
            f"adjusted={payload.get('adjusted_oct_score')}, hyperparams={payload.get('hyperparams')}"
        )
    rankable = comparison_table[comparison_table["combined_score"].notna()].copy()
    if not rankable.empty:
        lines.append("Combined ranking:")
        for _, row in rankable.sort_values(["actual_combined_rank", "algorithm_name"]).iterrows():
            lines.append(
                f"- {row['algorithm_name']}: combined={float(row['combined_score']):.4f}, "
                f"manual_score={float(row['pre_run_score']):.4f}"
            )
    return "\n".join(lines)


def run_benchmark_suite_with_oct(
    config: BenchmarkRunConfig | None = None,
) -> dict[str, Any]:
    config = config or BenchmarkRunConfig()
    registry = load_benchmark_registry(config.registry_path)
    selected_registry = filter_registry(registry, dataset_names=config.selected_benchmarks)
    selected_algorithms = tuple(config.selected_algorithms or DEFAULT_DISCRETE_ALGORITHMS)
    catalog = load_algorithm_catalog(config.algorithm_catalog_path)
    score_config = resolve_score_profile(
        profile_name=config.score_profile_name,
        selected_algorithms=selected_algorithms,
        score_profiles_path=config.score_profiles_path,
    )

    batch_timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    batch_output_dir = Path(config.output_root) / batch_timestamp
    batch_output_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, str] = {}
    calibration_rows: list[dict[str, Any]] = []
    benchmark_summary_rows: list[dict[str, Any]] = []
    per_dataset_runs: list[dict[str, Any]] = []

    for registry_record in selected_registry:
        df = load_dataset(registry_record.data_path, max_rows=config.max_rows)
        truth = load_ground_truth_graph(
            registry_record.dataset_name,
            catalog_path=str(Path(registry_record.ground_truth_path).parent),
        )
        (
            metadata_features,
            graph_metrics,
            normalized_features,
            pre_run_scores_table,
            score_contributions_table,
        ) = _build_dataset_artifacts(
            df=df,
            algorithm_names=selected_algorithms,
            score_config=score_config,
        )

        oct_grid = build_oct_grid(
            algorithm_names=selected_algorithms,
            catalog=catalog,
            grid_spec_path=config.oct_grid_path,
        )
        oct_results = run_oct_sweep(
            df,
            oct_grid,
            catalog,
            k=int(config.oct_k),
            seed=int(config.oct_seed),
            predictor_C=float(config.oct_predictor_c),
            predictor_max_iter=int(config.oct_predictor_max_iter),
            parallelism=config.oct_parallelism,
            sparsity_lambda=float(config.oct_sparsity_lambda),
        )

        best_by_algorithm: dict[str, Any] = {}
        for result in oct_results:
            if result.effective_score is None:
                continue
            if result.config.algorithm_name not in best_by_algorithm:
                best_by_algorithm[result.config.algorithm_name] = result

        run_records: list[AlgorithmRunRecord] = []
        selected_configs_payload: dict[str, dict[str, Any]] = {}
        for algorithm_name in selected_algorithms:
            best_result = best_by_algorithm.get(algorithm_name)
            if best_result is None:
                run_records.append(
                    AlgorithmRunRecord(
                        algorithm_name=algorithm_name,
                        status="oct_failed",
                        runtime_seconds=0.0,
                        hyperparams=dict(catalog.get(algorithm_name, {}).get("hyperparams", {}) or {}),
                        error="No successful OCT configuration.",
                    )
                )
                continue

            selected_configs_payload[algorithm_name] = {
                "config_id": best_result.config.config_id,
                "hyperparams": dict(best_result.config.hyperparams),
                "oct_score": best_result.oct_score,
                "adjusted_oct_score": best_result.adjusted_oct_score,
                "mean_log_loss": best_result.mean_log_loss,
                "mean_edge_density": best_result.mean_edge_density,
                "successful_folds": best_result.successful_folds,
                "total_folds": best_result.total_folds,
            }
            run_records.append(
                _run_selected_config(
                    df=df,
                    algorithm_name=algorithm_name,
                    hyperparams=dict(best_result.config.hyperparams),
                    catalog=catalog,
                )
            )

        performance_table = evaluate_run_records(run_records, truth)
        comparison_table = _build_comparison_table(
            pre_run_scores_table=pre_run_scores_table,
            performance_table=performance_table,
        )

        dataset_output_dir = batch_output_dir / registry_record.dataset_name / batch_timestamp
        dataset_output_dir.mkdir(parents=True, exist_ok=True)
        manifest[registry_record.dataset_name] = str(dataset_output_dir)
        metadata_table, graph_table = split_feature_tables({**metadata_features, **graph_metrics})

        pd.DataFrame([metadata_table]).to_csv(dataset_output_dir / "metadata_features_table.csv", index=False)
        pd.DataFrame([graph_table]).to_csv(dataset_output_dir / "graph_metrics_table.csv", index=False)
        pre_run_scores_table.to_csv(dataset_output_dir / "pre_run_scores_table.csv", index=False)
        score_contributions_table.to_csv(dataset_output_dir / "score_contributions_table.csv", index=False)
        comparison_table.to_csv(dataset_output_dir / "comparison_table.csv", index=False)
        (dataset_output_dir / "normalized_features.json").write_text(json.dumps(normalized_features, indent=2))
        (dataset_output_dir / "selected_oct_configs.json").write_text(
            json.dumps(selected_configs_payload, indent=2)
        )
        (dataset_output_dir / "oct_ranked_results.json").write_text(
            json.dumps([result.to_dict() for result in oct_results], indent=2)
        )
        (dataset_output_dir / "run_records.json").write_text(
            json.dumps([record.to_dict() for record in run_records], indent=2)
        )
        summary_text = _build_summary_text(
            registry_record.dataset_name,
            comparison_table,
            selected_configs_payload,
        )
        (dataset_output_dir / "summary.txt").write_text(summary_text)

        calibration_rows.extend(
            _build_calibration_rows(
                registry_record=registry_record,
                comparison_table=comparison_table,
                metadata_features=metadata_features,
                graph_metrics=graph_metrics,
                normalized_features=normalized_features,
                score_profile_name=config.score_profile_name,
                output_dir=str(dataset_output_dir),
            )
        )
        benchmark_summary_rows.append(
            {
                "dataset_name": registry_record.dataset_name,
                "data_modality": registry_record.data_modality,
                "truth_type": registry_record.truth_type,
                "output_dir": str(dataset_output_dir),
                "n_samples": metadata_features["n_samples"],
                "n_features": metadata_features["n_features"],
                "score_profile_name": config.score_profile_name,
                "selected_algorithms": json.dumps(list(selected_algorithms)),
            }
        )
        per_dataset_runs.append(
            {
                "dataset_name": registry_record.dataset_name,
                "output_dir": str(dataset_output_dir),
                "summary_text": summary_text,
            }
        )

    calibration_table = pd.DataFrame(calibration_rows)
    benchmark_summary_table = pd.DataFrame(benchmark_summary_rows)
    calibration_table.to_csv(batch_output_dir / "aggregated_calibration_table.csv", index=False)
    benchmark_summary_table.to_csv(batch_output_dir / "benchmark_summary_table.csv", index=False)
    (batch_output_dir / "output_manifest.json").write_text(json.dumps(manifest, indent=2))
    (batch_output_dir / "per_dataset_runs.json").write_text(json.dumps(per_dataset_runs, indent=2))
    (batch_output_dir / "batch_config.json").write_text(json.dumps(asdict(config), indent=2))
    (batch_output_dir / "algorithm_catalog_snapshot.json").write_text(json.dumps(catalog, indent=2))

    return {
        "output_dir": str(batch_output_dir),
        "manifest_path": str(batch_output_dir / "output_manifest.json"),
        "calibration_table": calibration_table,
        "benchmark_summary_table": benchmark_summary_table,
        "per_dataset_runs": per_dataset_runs,
    }
