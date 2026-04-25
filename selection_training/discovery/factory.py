from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any

from .base import AlgorithmConfig, BaseDiscoveryAlgorithm


def load_algorithm_catalog(path: str = "config/algorithms_catalog.json") -> dict[str, Any]:
    payload = json.loads(Path(path).read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"Algorithm catalog must be a JSON object: {path}")
    return payload


def _import_adapter_class(adapter_path: str) -> type[BaseDiscoveryAlgorithm]:
    if ":" not in adapter_path:
        raise ValueError(
            f"Algorithm adapter path must be '<module>:<ClassName>', got {adapter_path!r}"
        )
    module_name, class_name = adapter_path.split(":", 1)
    module = importlib.import_module(module_name)
    adapter_class = getattr(module, class_name)
    if not issubclass(adapter_class, BaseDiscoveryAlgorithm):
        raise TypeError(f"Adapter {adapter_path!r} must inherit from BaseDiscoveryAlgorithm")
    return adapter_class


def build_algorithm_from_config(
    cfg: AlgorithmConfig,
    catalog: dict[str, Any] | None = None,
) -> BaseDiscoveryAlgorithm:
    catalog = catalog or {}
    entry = dict(catalog.get(cfg.name, {}) or {})
    adapter_path = entry.get("adapter")
    if not adapter_path:
        raise ValueError(f"Algorithm {cfg.name!r} has no 'adapter' entry in catalog.")
    adapter_class = _import_adapter_class(str(adapter_path))
    return adapter_class(cfg.name, dict(cfg.hyperparams))
