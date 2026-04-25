from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from selection_training.discovery.base import CausalGraphResult


@dataclass
class AlgorithmRunRecord:
    algorithm_name: str
    status: str
    runtime_seconds: float
    hyperparams: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    graph_result: Optional[CausalGraphResult] = None
    metrics: Dict[str, Any] = field(default_factory=dict)

    @property
    def succeeded(self) -> bool:
        return self.status == "success" and self.graph_result is not None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "algorithm_name": self.algorithm_name,
            "status": self.status,
            "runtime_seconds": round(float(self.runtime_seconds), 4),
            "hyperparams": dict(self.hyperparams),
            "error": self.error,
            "graph_result": None if self.graph_result is None else self.graph_result.to_dict(),
            "metrics": dict(self.metrics),
        }
