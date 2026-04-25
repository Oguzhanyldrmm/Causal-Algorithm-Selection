from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any, Iterable, List

from .contracts import OCTConfig


def load_oct_grid_spec(path: str = "config/oct_grid.json") -> dict[str, Any]:
    payload = json.loads(Path(path).read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"OCT grid spec must be a JSON object: {path}")
    return payload


def _stringify_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _make_config_id(algorithm_name: str, hyperparams: dict[str, Any]) -> str:
    if not hyperparams:
        return f"{algorithm_name}__default"
    parts = [f"{key}={_stringify_value(value)}" for key, value in sorted(hyperparams.items())]
    return f"{algorithm_name}__" + "__".join(parts)


def build_oct_grid(
    *,
    algorithm_names: Iterable[str],
    catalog: dict[str, Any],
    grid_spec_path: str = "config/oct_grid.json",
) -> List[OCTConfig]:
    spec = load_oct_grid_spec(grid_spec_path)
    selected = [str(name) for name in algorithm_names]
    configs: List[OCTConfig] = []
    seen_ids: set[str] = set()
    for algorithm_name in selected:
        entry = dict(spec.get(algorithm_name, {}) or {})
        if entry.get("enabled") is False:
            continue
        catalog_defaults = dict(catalog.get(algorithm_name, {}).get("hyperparams", {}) or {})
        grid = dict(entry.get("grid", {}) or {})
        keys = sorted(grid.keys())
        value_lists = [value if isinstance(value, list) else [value] for value in (grid[key] for key in keys)]
        if not value_lists:
            cfg = OCTConfig(
                config_id=_make_config_id(algorithm_name, catalog_defaults),
                algorithm_name=algorithm_name,
                hyperparams=dict(catalog_defaults),
                source="catalog_default",
            )
            if cfg.config_id not in seen_ids:
                seen_ids.add(cfg.config_id)
                configs.append(cfg)
            continue

        for combo in itertools.product(*value_lists):
            hyperparams = dict(catalog_defaults)
            for key, value in zip(keys, combo):
                hyperparams[key] = value
            cfg = OCTConfig(
                config_id=_make_config_id(algorithm_name, hyperparams),
                algorithm_name=algorithm_name,
                hyperparams=hyperparams,
                source="grid",
            )
            if cfg.config_id in seen_ids:
                continue
            seen_ids.add(cfg.config_id)
            configs.append(cfg)
    return configs
