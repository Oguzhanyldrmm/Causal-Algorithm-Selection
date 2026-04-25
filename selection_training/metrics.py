from __future__ import annotations

import json
from typing import Any, Sequence

import numpy as np
import pandas as pd


def safe_correlation(
    frame: pd.DataFrame,
    left_col: str,
    right_col: str,
    *,
    method: str,
) -> float:
    valid = frame[[left_col, right_col]].dropna()
    if valid.shape[0] < 2:
        return np.nan
    if valid[left_col].nunique() <= 1 or valid[right_col].nunique() <= 1:
        return np.nan
    return float(valid[left_col].corr(valid[right_col], method=method))


def rank_scores(
    frame: pd.DataFrame,
    *,
    score_column: str,
    rank_column: str,
) -> pd.DataFrame:
    ranked = frame.sort_values(
        [score_column, "algorithm_name"],
        ascending=[False, True],
        kind="mergesort",
    ).reset_index(drop=True)
    ranked[rank_column] = np.arange(1, len(ranked) + 1, dtype=float)
    return ranked


def assign_rank_column(
    frame: pd.DataFrame,
    *,
    value_column: str,
    rank_column: str,
    ascending: bool,
) -> pd.DataFrame:
    result = frame.copy()
    result[rank_column] = np.nan
    valid = result[result[value_column].notna()].copy()
    if valid.empty:
        return result
    valid = valid.sort_values(
        [value_column, "algorithm_name"],
        ascending=[ascending, True],
        kind="mergesort",
    )
    valid[rank_column] = np.arange(1, len(valid) + 1, dtype=float)
    result.loc[valid.index, rank_column] = valid[rank_column].to_numpy(dtype=float)
    return result


def top_k_metrics(
    frame: pd.DataFrame,
    *,
    predicted_rank_column: str,
    actual_rank_column: str,
    k: int,
) -> dict[str, Any]:
    valid = frame[
        frame[predicted_rank_column].notna() & frame[actual_rank_column].notna()
    ].copy()
    if valid.empty:
        return {
            f"predicted_top{k}": [],
            f"actual_top{k}": [],
            f"top{k}_overlap_count": np.nan,
            f"precision_at_{k}": np.nan,
            f"recall_at_{k}": np.nan,
            f"jaccard_top{k}": np.nan,
            f"best_algorithm_in_top{k}": np.nan,
        }

    predicted = valid.sort_values(
        [predicted_rank_column, "algorithm_name"],
        ascending=[True, True],
        kind="mergesort",
    ).head(k)["algorithm_name"].tolist()
    actual = valid.sort_values(
        [actual_rank_column, "algorithm_name"],
        ascending=[True, True],
        kind="mergesort",
    ).head(k)["algorithm_name"].tolist()

    predicted_set = set(predicted)
    actual_set = set(actual)
    overlap = len(predicted_set & actual_set)
    union = len(predicted_set | actual_set)
    best_algorithm = valid.sort_values(
        [actual_rank_column, "algorithm_name"],
        ascending=[True, True],
        kind="mergesort",
    ).iloc[0]["algorithm_name"]

    return {
        f"predicted_top{k}": predicted,
        f"actual_top{k}": actual,
        f"top{k}_overlap_count": float(overlap),
        f"precision_at_{k}": float(overlap / max(1, len(predicted_set))),
        f"recall_at_{k}": float(overlap / max(1, len(actual_set))),
        f"jaccard_top{k}": float(overlap / max(1, union)),
        f"best_algorithm_in_top{k}": float(int(best_algorithm in predicted_set)),
    }


def dataset_metric_row(
    frame: pd.DataFrame,
    *,
    dataset_name: str,
    split_name: str,
    method_name: str,
    predicted_score_column: str,
    predicted_rank_column: str,
) -> dict[str, Any]:
    top3 = top_k_metrics(
        frame,
        predicted_rank_column=predicted_rank_column,
        actual_rank_column="actual_combined_rank",
        k=3,
    )
    top4 = top_k_metrics(
        frame,
        predicted_rank_column=predicted_rank_column,
        actual_rank_column="actual_combined_rank",
        k=4,
    )
    valid = frame[frame["actual_combined_rank"].notna()].copy()
    if valid.empty:
        best_actual_rank = np.nan
    else:
        best_actual_rank = float(
            valid.sort_values(
                ["actual_combined_rank", "algorithm_name"],
                ascending=[True, True],
                kind="mergesort",
            ).iloc[0][predicted_rank_column]
        )

    row: dict[str, Any] = {
        "dataset_name": dataset_name,
        "split_name": split_name,
        "method": method_name,
        "score_vs_combined_spearman": safe_correlation(
            frame,
            predicted_score_column,
            "combined_score",
            method="spearman",
        ),
        "score_vs_combined_pearson": safe_correlation(
            frame,
            predicted_score_column,
            "combined_score",
            method="pearson",
        ),
        "score_vs_structural_spearman": safe_correlation(
            frame,
            predicted_score_column,
            "structural_score",
            method="spearman",
        ),
        "score_vs_directed_spearman": safe_correlation(
            frame,
            predicted_score_column,
            "directed_score",
            method="spearman",
        ),
        "top1_match": float(int(best_actual_rank == 1.0)) if pd.notna(best_actual_rank) else np.nan,
        "top2_hit": float(int(best_actual_rank <= 2.0)) if pd.notna(best_actual_rank) else np.nan,
    }
    row.update(
        {
            key: value
            for key, value in top3.items()
            if not key.startswith("predicted_top") and not key.startswith("actual_top")
        }
    )
    row.update(
        {
            key: value
            for key, value in top4.items()
            if not key.startswith("predicted_top") and not key.startswith("actual_top")
        }
    )
    row["predicted_top3"] = json.dumps(top3["predicted_top3"])
    row["actual_top3"] = json.dumps(top3["actual_top3"])
    row["predicted_top4"] = json.dumps(top4["predicted_top4"])
    row["actual_top4"] = json.dumps(top4["actual_top4"])
    return row


def aggregate_metric_rows(metric_rows: pd.DataFrame, *, split_name: str) -> pd.DataFrame:
    subset = metric_rows[metric_rows["split_name"] == split_name].copy()
    if subset.empty:
        return pd.DataFrame()
    numeric_columns = [
        "score_vs_combined_spearman",
        "score_vs_combined_pearson",
        "score_vs_structural_spearman",
        "score_vs_directed_spearman",
        "top1_match",
        "top2_hit",
        "precision_at_3",
        "recall_at_3",
        "precision_at_4",
        "recall_at_4",
        "top3_overlap_count",
        "top4_overlap_count",
        "jaccard_top3",
        "jaccard_top4",
        "best_algorithm_in_top3",
        "best_algorithm_in_top4",
    ]
    aggregated = subset.groupby("method")[numeric_columns].mean(numeric_only=True).reset_index()
    aggregated.insert(0, "split_name", split_name)
    return aggregated


def wide_method_comparison(metric_rows: pd.DataFrame) -> pd.DataFrame:
    if metric_rows.empty:
        return pd.DataFrame()
    wide = metric_rows.pivot_table(
        index=["dataset_name", "split_name"],
        columns="method",
        values=[
            "score_vs_combined_spearman",
            "precision_at_3",
            "recall_at_3",
            "precision_at_4",
            "recall_at_4",
            "jaccard_top3",
            "jaccard_top4",
        ],
        aggfunc="first",
    )
    wide.columns = [f"{metric}_{method}" for metric, method in wide.columns]
    wide = wide.reset_index()
    if {
        "precision_at_3_manual",
        "precision_at_3_learned_elastic_net",
    }.issubset(wide.columns):
        wide["delta_precision_at_3"] = (
            wide["precision_at_3_learned_elastic_net"] - wide["precision_at_3_manual"]
        )
    if {
        "recall_at_4_manual",
        "recall_at_4_learned_elastic_net",
    }.issubset(wide.columns):
        wide["delta_recall_at_4"] = (
            wide["recall_at_4_learned_elastic_net"] - wide["recall_at_4_manual"]
        )
    return wide


def build_summary_text(
    *,
    benchmark_track: str | None,
    calibration_mode: str,
    exact_train_average_metrics: pd.DataFrame,
    exact_eval_average_metrics: pd.DataFrame,
    external_average_metrics: pd.DataFrame,
    algorithm_names: Sequence[str],
    pooled_feature_names: Sequence[str],
) -> str:
    lines: list[str] = [
        f"Benchmark track: {benchmark_track or 'default'}",
        f"Calibration mode: {calibration_mode}",
        f"Algorithms: {', '.join(algorithm_names)}",
    ]
    if pooled_feature_names:
        lines.append(f"Feature set: {', '.join(pooled_feature_names)}")

    if not exact_train_average_metrics.empty:
        lines.append("Exact train benchmark average metrics:")
        for _, row in exact_train_average_metrics.iterrows():
            lines.append(
                f"- {row['method']}: precision@3={row['precision_at_3']:.4f}, "
                f"recall@3={row['recall_at_3']:.4f}, precision@4={row['precision_at_4']:.4f}, "
                f"recall@4={row['recall_at_4']:.4f}, "
                f"score_vs_combined_spearman={row['score_vs_combined_spearman']:.4f}"
            )
    if not exact_eval_average_metrics.empty:
        lines.append("Exact eval benchmark average metrics:")
        for _, row in exact_eval_average_metrics.iterrows():
            lines.append(
                f"- {row['method']}: precision@3={row['precision_at_3']:.4f}, "
                f"recall@3={row['recall_at_3']:.4f}, precision@4={row['precision_at_4']:.4f}, "
                f"recall@4={row['recall_at_4']:.4f}, "
                f"score_vs_combined_spearman={row['score_vs_combined_spearman']:.4f}"
            )
    if not external_average_metrics.empty:
        lines.append("External real-reference benchmark average metrics:")
        for _, row in external_average_metrics.iterrows():
            lines.append(
                f"- {row['method']}: precision@3={row['precision_at_3']:.4f}, "
                f"recall@3={row['recall_at_3']:.4f}, precision@4={row['precision_at_4']:.4f}, "
                f"recall@4={row['recall_at_4']:.4f}, "
                f"score_vs_combined_spearman={row['score_vs_combined_spearman']:.4f}"
            )
    return "\n".join(lines)


def filter_complete_datasets(
    frame: pd.DataFrame,
    *,
    algorithm_names: Sequence[str],
) -> tuple[pd.DataFrame, list[str]]:
    if frame.empty:
        return frame.copy(), []

    required_algorithms = set(algorithm_names)
    complete_dataset_names: list[str] = []
    for dataset_name, dataset_rows in frame.groupby("dataset_name", sort=True):
        successful = dataset_rows[
            dataset_rows["run_status"].astype(str).str.lower().eq("success")
            & dataset_rows["combined_score"].notna()
        ]
        algorithm_set = set(successful["algorithm_name"].astype(str))
        if algorithm_set == required_algorithms and successful.shape[0] == len(required_algorithms):
            complete_dataset_names.append(str(dataset_name))

    filtered = frame[frame["dataset_name"].isin(complete_dataset_names)].copy()
    return filtered, complete_dataset_names


def split_calibration_frames(
    calibration_table: pd.DataFrame,
    *,
    benchmark_track: str | None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if benchmark_track == "discrete":
        discrete_frame = calibration_table[
            calibration_table["data_modality"].astype(str).str.lower().eq("discrete")
        ].copy()
        exact_train_frame = discrete_frame[
            (discrete_frame["enabled_for_discrete_train"] == 1)
            & (discrete_frame["truth_type"] == "exact_bn_sem")
        ].copy()
        exact_eval_frame = discrete_frame[
            (discrete_frame["enabled_for_discrete_eval"] == 1)
            & (discrete_frame["truth_type"] == "exact_bn_sem")
        ].copy()
        external_frame = discrete_frame[
            (discrete_frame["enabled_for_external_eval"] == 1)
            & (discrete_frame["truth_type"] == "real_reference")
        ].copy()
        return exact_train_frame, exact_eval_frame, external_frame

    exact_train_frame = calibration_table[
        (calibration_table["enabled_for_calibration"] == 1)
        & (calibration_table["truth_type"] == "exact_bn_sem")
    ].copy()
    exact_eval_frame = pd.DataFrame(columns=calibration_table.columns)
    external_frame = calibration_table[
        (calibration_table["enabled_for_external_eval"] == 1)
        & (calibration_table["truth_type"] == "real_reference")
    ].copy()
    return exact_train_frame, exact_eval_frame, external_frame
