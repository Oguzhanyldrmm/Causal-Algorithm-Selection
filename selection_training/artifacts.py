from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .constants import ALL_FEATURE_NAMES
from .metrics import assign_rank_column, rank_scores
from .registry import BenchmarkRegistryRecord, infer_project_root, resolve_bundle_path


def _resolve_manifest_run_path(path_value: str, *, manifest_path: str) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path.resolve()

    manifest_file = Path(manifest_path).resolve()
    initial_root = infer_project_root(manifest_path)
    candidate_roots: list[Path] = [initial_root]
    for parent in manifest_file.parents:
        if parent not in candidate_roots:
            candidate_roots.append(parent)

    for candidate_root in candidate_roots:
        candidate = (candidate_root / path).resolve()
        if candidate.exists():
            return candidate

    return resolve_bundle_path(path_value, project_root=initial_root)


def load_existing_output_manifest(manifest_path: str) -> dict[str, str]:
    payload = json.loads(Path(manifest_path).read_text())
    if isinstance(payload, dict):
        return {
            str(key): str(_resolve_manifest_run_path(str(value), manifest_path=manifest_path))
            for key, value in payload.items()
        }
    if isinstance(payload, list):
        manifest: dict[str, str] = {}
        for item in payload:
            record = dict(item)
            run_path = record.get("output_root") or record.get("output_dir")
            manifest[str(record["dataset_name"])] = str(
                _resolve_manifest_run_path(str(run_path), manifest_path=manifest_path)
            )
        return manifest
    raise ValueError(f"Unsupported existing output manifest format: {manifest_path}")


def resolve_existing_run_dir(run_root: str) -> Path:
    root = Path(run_root)
    if (root / "comparison_table.csv").exists():
        return root
    if not root.exists():
        raise FileNotFoundError(f"Existing run root does not exist: {run_root}")

    candidate_dirs = sorted(
        [
            child
            for child in root.iterdir()
            if child.is_dir() and (child / "comparison_table.csv").exists()
        ],
        key=lambda path: path.name,
    )
    if not candidate_dirs:
        raise FileNotFoundError(f"No heuristic run directory found under {run_root}")
    return candidate_dirs[-1]


def load_existing_dataset_artifacts(run_dir: Path) -> dict[str, Any]:
    metadata_features_table = pd.read_csv(run_dir / "metadata_features_table.csv")
    graph_metrics_table = pd.read_csv(run_dir / "graph_metrics_table.csv")
    comparison_table = pd.read_csv(run_dir / "comparison_table.csv")
    normalized_features = json.loads((run_dir / "normalized_features.json").read_text())

    raw_features = metadata_features_table.iloc[0].to_dict()
    raw_features.update(graph_metrics_table.iloc[0].to_dict())
    return {
        "run_dir": str(run_dir),
        "comparison_table": comparison_table,
        "raw_features": raw_features,
        "normalized_features": normalized_features,
    }


def prepare_subset_comparison_table(
    comparison_table: pd.DataFrame,
    *,
    selected_algorithms: Sequence[str] | None,
) -> pd.DataFrame:
    prepared = comparison_table.copy()
    if selected_algorithms is not None:
        prepared = prepared[prepared["algorithm_name"].isin(set(selected_algorithms))].copy()

    prepared = prepared.sort_values(["algorithm_name"], kind="mergesort").reset_index(drop=True)
    prepared = rank_scores(
        prepared,
        score_column="pre_run_score",
        rank_column="manual_predicted_rank_by_score_rescored",
    )
    prepared = assign_rank_column(
        prepared,
        value_column="shd",
        rank_column="actual_rank_by_shd",
        ascending=True,
    )
    prepared = assign_rank_column(
        prepared,
        value_column="structural_score",
        rank_column="actual_structural_rank",
        ascending=False,
    )
    prepared = assign_rank_column(
        prepared,
        value_column="directed_score",
        rank_column="actual_directed_rank",
        ascending=False,
    )
    prepared = assign_rank_column(
        prepared,
        value_column="combined_score",
        rank_column="actual_combined_rank",
        ascending=False,
    )
    prepared["actual_top3_member"] = np.where(
        prepared["actual_combined_rank"].notna(),
        (prepared["actual_combined_rank"] <= 3.0).astype(float),
        np.nan,
    )
    prepared["actual_top4_member"] = np.where(
        prepared["actual_combined_rank"].notna(),
        (prepared["actual_combined_rank"] <= 4.0).astype(float),
        np.nan,
    )
    return prepared


def build_rows_from_existing_output(
    *,
    registry_record: BenchmarkRegistryRecord,
    run_artifacts: Mapping[str, Any],
    manual_score_profile: str,
    selected_algorithms: Sequence[str] | None,
) -> list[dict[str, Any]]:
    comparison_table = prepare_subset_comparison_table(
        run_artifacts["comparison_table"],
        selected_algorithms=selected_algorithms,
    )
    raw_features = dict(run_artifacts["raw_features"])
    normalized_features = dict(run_artifacts["normalized_features"])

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
            "manual_score_profile": manual_score_profile,
            "algorithm_name": str(row["algorithm_name"]),
            "algorithm_family": str(row.get("algorithm_family", "")),
            "run_status": row.get("run_status"),
            "runtime_seconds": row.get("runtime_seconds"),
            "manual_pre_run_score": row.get("pre_run_score"),
            "manual_predicted_rank_by_score": row.get("manual_predicted_rank_by_score_rescored"),
            "shd": row.get("shd"),
            "normalized_inverse_shd": row.get("normalized_inverse_shd"),
            "adjacency_f1": row.get("adjacency_f1"),
            "directed_f1": row.get("directed_f1"),
            "orientation_accuracy_on_recovered_edges": row.get(
                "orientation_accuracy_on_recovered_edges"
            ),
            "structural_score": row.get("structural_score"),
            "directed_score": row.get("directed_score"),
            "combined_score": row.get("combined_score"),
            "actual_rank_by_shd": row.get("actual_rank_by_shd"),
            "actual_structural_rank": row.get("actual_structural_rank"),
            "actual_directed_rank": row.get("actual_directed_rank"),
            "actual_combined_rank": row.get("actual_combined_rank"),
            "actual_top3_member": row.get("actual_top3_member"),
            "actual_top4_member": row.get("actual_top4_member"),
            "source_run_dir": str(run_artifacts["run_dir"]),
        }
        for feature_name in ALL_FEATURE_NAMES:
            output_row[feature_name] = raw_features.get(feature_name, np.nan)
            output_row[f"normalized__{feature_name}"] = normalized_features.get(feature_name, np.nan)
        rows.append(output_row)
    return rows


def build_calibration_table_from_existing_outputs(
    *,
    registry: Sequence[BenchmarkRegistryRecord],
    manifest_path: str,
    manual_score_profile: str,
    selected_algorithms: Sequence[str] | None,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    manifest = load_existing_output_manifest(manifest_path)
    calibration_rows: list[dict[str, Any]] = []
    per_dataset_runs: list[dict[str, Any]] = []

    for registry_record in registry:
        if registry_record.dataset_name not in manifest:
            continue
        run_dir = resolve_existing_run_dir(manifest[registry_record.dataset_name])
        artifacts = load_existing_dataset_artifacts(run_dir)
        calibration_rows.extend(
            build_rows_from_existing_output(
                registry_record=registry_record,
                run_artifacts=artifacts,
                manual_score_profile=manual_score_profile,
                selected_algorithms=selected_algorithms,
            )
        )
        per_dataset_runs.append(
            {
                "dataset_name": registry_record.dataset_name,
                "output_dir": str(run_dir),
            }
        )

    if not calibration_rows:
        raise ValueError(
            f"No benchmark rows could be built from manifest {manifest_path}. "
            "Check registry coverage and bundled output paths."
        )

    return pd.DataFrame(calibration_rows), per_dataset_runs
