from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder


_SMOOTH_EPS = 1e-6
_MIN_SAMPLES_FOR_FIT = 20


@dataclass
class TargetPrediction:
    target: str
    mb_size: int
    log_loss: float
    baseline_log_loss: float
    skill: float


def _one_hot(train_df: pd.DataFrame, test_df: pd.DataFrame, cols: Sequence[str]):
    if not cols:
        return (
            np.empty((len(train_df), 0), dtype=np.float64),
            np.empty((len(test_df), 0), dtype=np.float64),
        )
    combined = pd.concat([train_df[list(cols)], test_df[list(cols)]], axis=0, ignore_index=True)
    combined = combined.astype("category")
    dummies = pd.get_dummies(combined, columns=list(cols), drop_first=False, dummy_na=False)
    train_n = len(train_df)
    return (
        dummies.iloc[:train_n].to_numpy(dtype=np.float64, copy=True),
        dummies.iloc[train_n:].to_numpy(dtype=np.float64, copy=True),
    )


def _safe_log_loss(y_true: np.ndarray, proba: np.ndarray) -> float:
    if proba.shape[0] == 0:
        return float("nan")
    proba = proba + _SMOOTH_EPS
    proba = proba / proba.sum(axis=1, keepdims=True)
    picked = proba[np.arange(proba.shape[0]), y_true]
    return float(-np.mean(np.log(picked)))


def _baseline_loss(y_train: np.ndarray, y_test: np.ndarray, n_classes: int) -> float:
    counts = np.bincount(y_train, minlength=n_classes).astype(np.float64)
    probs = (counts + 1.0) / (counts.sum() + n_classes)
    return _safe_log_loss(y_test, np.tile(probs, (len(y_test), 1)))


def predict_target(
    target: str,
    mb_vars: Sequence[str],
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    C: float = 1.0,
    max_iter: int = 200,
) -> Optional[TargetPrediction]:
    if len(train_df) < _MIN_SAMPLES_FOR_FIT or len(test_df) == 0:
        return None

    y_train_raw = train_df[target].to_numpy()
    y_test_raw = test_df[target].to_numpy()
    label_encoder = LabelEncoder()
    label_encoder.fit(np.concatenate([y_train_raw, y_test_raw]))
    n_classes = len(label_encoder.classes_)
    if n_classes < 2:
        return None

    y_train = label_encoder.transform(y_train_raw)
    y_test = label_encoder.transform(y_test_raw)
    baseline = _baseline_loss(y_train, y_test, n_classes)
    if not mb_vars:
        return TargetPrediction(target=target, mb_size=0, log_loss=baseline, baseline_log_loss=baseline, skill=0.0)

    x_train, x_test = _one_hot(train_df, test_df, mb_vars)
    if x_train.shape[1] == 0 or x_train.shape[0] < _MIN_SAMPLES_FOR_FIT:
        return TargetPrediction(
            target=target,
            mb_size=len(mb_vars),
            log_loss=baseline,
            baseline_log_loss=baseline,
            skill=0.0,
        )

    if len(np.unique(y_train)) < 2:
        return TargetPrediction(
            target=target,
            mb_size=len(mb_vars),
            log_loss=baseline,
            baseline_log_loss=baseline,
            skill=0.0,
        )

    try:
        model = LogisticRegression(C=C, max_iter=max_iter, solver="lbfgs")
        model.fit(x_train, y_train)
        proba_partial = model.predict_proba(x_test)
    except Exception:
        return TargetPrediction(
            target=target,
            mb_size=len(mb_vars),
            log_loss=baseline,
            baseline_log_loss=baseline,
            skill=0.0,
        )

    proba = np.full((x_test.shape[0], n_classes), 0.0, dtype=np.float64)
    for model_col, class_idx in enumerate(model.classes_):
        proba[:, class_idx] = proba_partial[:, model_col]

    mb_loss = _safe_log_loss(y_test, proba)
    skill = 0.0 if baseline <= 0 else (baseline - mb_loss) / baseline
    return TargetPrediction(
        target=target,
        mb_size=len(mb_vars),
        log_loss=mb_loss,
        baseline_log_loss=baseline,
        skill=skill,
    )


def predict_targets(
    target_to_mb: Dict[str, Sequence[str]],
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    C: float = 1.0,
    max_iter: int = 200,
) -> List[TargetPrediction]:
    out: List[TargetPrediction] = []
    for target, mb in target_to_mb.items():
        pred = predict_target(target, mb, train_df, test_df, C=C, max_iter=max_iter)
        if pred is not None:
            out.append(pred)
    return out
