from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from .constants import ALL_FEATURE_NAMES


def load_score_profiles(path: str = "config/algorithm_score_profiles.json") -> dict[str, Any]:
    payload = json.loads(Path(path).read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"Algorithm score profiles must be a JSON object: {path}")
    return payload


def resolve_score_profile(
    *,
    profile_name: str,
    selected_algorithms: Sequence[str],
    score_profiles_path: str = "config/algorithm_score_profiles.json",
) -> dict[str, dict[str, Any]]:
    profiles = load_score_profiles(score_profiles_path)
    if profile_name not in profiles:
        raise ValueError(
            f"Unknown score profile {profile_name!r}. Available: {', '.join(sorted(profiles))}"
        )
    profile = dict(profiles[profile_name] or {})
    resolved: dict[str, dict[str, Any]] = {}
    for algorithm_name in selected_algorithms:
        config = dict(profile.get(algorithm_name, {}) or {})
        weights = dict(config.get("weights", {}) or {})
        resolved[algorithm_name] = {
            "bias": float(config.get("bias", 0.0)),
            "weights": {
                feature_name: float(weights.get(feature_name, 0.0)) for feature_name in ALL_FEATURE_NAMES
            },
        }
    return resolved
