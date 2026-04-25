from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


VALID_MODALITIES = {"discrete", "continuous", "clg"}
VALID_TRUTH_TYPES = {"exact_bn_sem", "real_reference"}


def infer_project_root(config_path: str) -> Path:
    return Path(config_path).resolve().parent.parent


def resolve_bundle_path(path_value: str, *, project_root: Path) -> Path:
    path = Path(path_value)
    return path.resolve() if path.is_absolute() else (project_root / path).resolve()


@dataclass(frozen=True)
class BenchmarkRegistryRecord:
    dataset_name: str
    data_path: str
    ground_truth_path: str
    data_modality: str
    truth_type: str
    observational_only: bool
    enabled_for_calibration: bool
    enabled_for_external_eval: bool
    enabled_for_discrete_train: bool = False
    enabled_for_discrete_eval: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_name": self.dataset_name,
            "data_path": self.data_path,
            "ground_truth_path": self.ground_truth_path,
            "data_modality": self.data_modality,
            "truth_type": self.truth_type,
            "observational_only": self.observational_only,
            "enabled_for_calibration": self.enabled_for_calibration,
            "enabled_for_external_eval": self.enabled_for_external_eval,
            "enabled_for_discrete_train": self.enabled_for_discrete_train,
            "enabled_for_discrete_eval": self.enabled_for_discrete_eval,
        }


def _validate_record(payload: dict[str, Any], *, project_root: Path) -> BenchmarkRegistryRecord:
    data_path = resolve_bundle_path(str(payload["data_path"]), project_root=project_root)
    ground_truth_path = resolve_bundle_path(str(payload["ground_truth_path"]), project_root=project_root)
    record = BenchmarkRegistryRecord(
        dataset_name=str(payload["dataset_name"]),
        data_path=str(data_path),
        ground_truth_path=str(ground_truth_path),
        data_modality=str(payload["data_modality"]).lower(),
        truth_type=str(payload["truth_type"]).lower(),
        observational_only=bool(payload["observational_only"]),
        enabled_for_calibration=bool(payload["enabled_for_calibration"]),
        enabled_for_external_eval=bool(payload["enabled_for_external_eval"]),
        enabled_for_discrete_train=bool(payload.get("enabled_for_discrete_train", False)),
        enabled_for_discrete_eval=bool(payload.get("enabled_for_discrete_eval", False)),
    )
    if record.data_modality not in VALID_MODALITIES:
        raise ValueError(
            f"Unsupported data_modality={record.data_modality!r} for benchmark {record.dataset_name}"
        )
    if record.truth_type not in VALID_TRUTH_TYPES:
        raise ValueError(
            f"Unsupported truth_type={record.truth_type!r} for benchmark {record.dataset_name}"
        )
    if not record.observational_only:
        raise ValueError(
            f"Benchmark {record.dataset_name} is not observational_only and cannot be used."
        )
    if not Path(record.data_path).exists():
        raise FileNotFoundError(f"Benchmark data path does not exist: {record.data_path}")
    if not Path(record.ground_truth_path).exists():
        raise FileNotFoundError(
            f"Benchmark ground truth path does not exist: {record.ground_truth_path}"
        )
    return record


def load_benchmark_registry(registry_path: str = "config/benchmark_registry.json") -> list[BenchmarkRegistryRecord]:
    project_root = infer_project_root(registry_path)
    payload = json.loads(Path(registry_path).read_text())
    if not isinstance(payload, list):
        raise ValueError(f"Benchmark registry must be a JSON array: {registry_path}")
    return [_validate_record(dict(item), project_root=project_root) for item in payload]


def filter_registry(
    registry: Iterable[BenchmarkRegistryRecord],
    *,
    dataset_names: Iterable[str] | None = None,
    data_modalities: Iterable[str] | None = None,
    calibration_only: bool = False,
    external_eval_only: bool = False,
    discrete_train_only: bool = False,
    discrete_eval_only: bool = False,
) -> list[BenchmarkRegistryRecord]:
    selected_names = {str(name) for name in dataset_names} if dataset_names is not None else None
    selected_modalities = (
        {str(modality).lower() for modality in data_modalities}
        if data_modalities is not None
        else None
    )
    records: list[BenchmarkRegistryRecord] = []
    for record in registry:
        if selected_names is not None and record.dataset_name not in selected_names:
            continue
        if selected_modalities is not None and record.data_modality not in selected_modalities:
            continue
        if calibration_only and not record.enabled_for_calibration:
            continue
        if external_eval_only and not record.enabled_for_external_eval:
            continue
        if discrete_train_only and not record.enabled_for_discrete_train:
            continue
        if discrete_eval_only and not record.enabled_for_discrete_eval:
            continue
        records.append(record)
    return records
