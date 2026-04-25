from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from selection_training.discovery.base import AlgorithmConfig, CausalGraphResult


@dataclass
class OCTConfig:
    config_id: str
    algorithm_name: str
    hyperparams: Dict[str, Any]
    source: str = "grid"

    def to_algorithm_config(self) -> AlgorithmConfig:
        return AlgorithmConfig(name=self.algorithm_name, hyperparams=dict(self.hyperparams))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "config_id": self.config_id,
            "algorithm_name": self.algorithm_name,
            "hyperparams": dict(self.hyperparams),
            "source": self.source,
        }


@dataclass
class OCTFoldResult:
    fold_index: int
    status: str
    runtime_seconds: float
    per_target_loss: Dict[str, float] = field(default_factory=dict)
    per_target_baseline_loss: Dict[str, float] = field(default_factory=dict)
    per_target_mb_size: Dict[str, int] = field(default_factory=dict)
    mean_log_loss: Optional[float] = None
    mean_skill: Optional[float] = None
    edge_density: Optional[float] = None
    graph_result: Optional[CausalGraphResult] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "fold_index": self.fold_index,
            "status": self.status,
            "runtime_seconds": round(float(self.runtime_seconds), 4),
            "per_target_loss": {k: round(float(v), 6) for k, v in self.per_target_loss.items()},
            "per_target_baseline_loss": {
                k: round(float(v), 6) for k, v in self.per_target_baseline_loss.items()
            },
            "per_target_mb_size": dict(self.per_target_mb_size),
            "mean_log_loss": None if self.mean_log_loss is None else round(float(self.mean_log_loss), 6),
            "mean_skill": None if self.mean_skill is None else round(float(self.mean_skill), 6),
            "edge_density": None if self.edge_density is None else round(float(self.edge_density), 6),
            "error": self.error,
        }


@dataclass
class OCTConfigResult:
    config: OCTConfig
    fold_results: List[OCTFoldResult]
    oct_score: Optional[float] = None
    adjusted_oct_score: Optional[float] = None
    mean_log_loss: Optional[float] = None
    log_loss_std: Optional[float] = None
    mean_edge_density: Optional[float] = None
    sparsity_lambda: float = 0.0
    successful_folds: int = 0
    total_folds: int = 0
    final_graph: Optional[CausalGraphResult] = None
    error: Optional[str] = None

    @property
    def effective_score(self) -> Optional[float]:
        return self.adjusted_oct_score if self.adjusted_oct_score is not None else self.oct_score

    def to_dict(self) -> Dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "oct_score": None if self.oct_score is None else round(float(self.oct_score), 6),
            "adjusted_oct_score": None
            if self.adjusted_oct_score is None
            else round(float(self.adjusted_oct_score), 6),
            "mean_log_loss": None if self.mean_log_loss is None else round(float(self.mean_log_loss), 6),
            "log_loss_std": None if self.log_loss_std is None else round(float(self.log_loss_std), 6),
            "mean_edge_density": None
            if self.mean_edge_density is None
            else round(float(self.mean_edge_density), 6),
            "sparsity_lambda": round(float(self.sparsity_lambda), 6),
            "successful_folds": int(self.successful_folds),
            "total_folds": int(self.total_folds),
            "fold_results": [fold.to_dict() for fold in self.fold_results],
            "error": self.error,
        }
