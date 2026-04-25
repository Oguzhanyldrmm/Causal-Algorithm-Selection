from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List

import numpy as np
import pandas as pd


@dataclass
class AlgorithmConfig:
    name: str
    hyperparams: Dict[str, Any]


@dataclass
class CausalGraphResult:
    algorithm_name: str
    adj_matrix: np.ndarray
    nodes: List[str]
    graph_type: str
    extra_info: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        def _serialize(obj: Any) -> Any:
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, np.generic):
                return obj.item()
            if isinstance(obj, dict):
                return {key: _serialize(value) for key, value in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [_serialize(value) for value in obj]
            return obj

        return {
            "algorithm_name": self.algorithm_name,
            "adj_matrix": self.adj_matrix.tolist(),
            "nodes": list(self.nodes),
            "graph_type": self.graph_type,
            "extra_info": _serialize(self.extra_info),
        }


class BaseDiscoveryAlgorithm(ABC):
    def __init__(self, name: str, hyperparams: Dict[str, Any]):
        self.name = name
        self.hyperparams = hyperparams or {}

    @abstractmethod
    def run(self, df: pd.DataFrame) -> CausalGraphResult:
        ...
