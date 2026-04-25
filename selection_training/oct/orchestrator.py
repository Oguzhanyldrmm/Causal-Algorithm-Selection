from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from selection_training.discovery.factory import build_algorithm_from_config

from .contracts import OCTConfig, OCTConfigResult, OCTFoldResult
from .folds import make_folds
from .mb import markov_blankets
from .predict import predict_targets
from .scorer import aggregate_fold_results, graph_edge_density


def _mean(values: List[float]) -> Optional[float]:
    return (sum(values) / len(values)) if values else None


def _score_single_fold(
    *,
    fold_index: int,
    config: OCTConfig,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    catalog: Dict[str, Any],
    targets: Sequence[str],
    predictor_C: float,
    predictor_max_iter: int,
) -> OCTFoldResult:
    start = time.perf_counter()
    try:
        algo = build_algorithm_from_config(config.to_algorithm_config(), catalog)
    except Exception as exc:
        return OCTFoldResult(
            fold_index=fold_index,
            status="discovery_failed",
            runtime_seconds=time.perf_counter() - start,
            error=f"build_failed: {exc}",
        )

    try:
        graph = algo.run(train_df)
    except Exception as exc:
        return OCTFoldResult(
            fold_index=fold_index,
            status="discovery_failed",
            runtime_seconds=time.perf_counter() - start,
            error=f"run_failed: {exc}",
        )

    try:
        mb_map = markov_blankets(graph.adj_matrix, list(graph.nodes), targets, graph.graph_type)
        predictions = predict_targets(
            mb_map,
            train_df,
            test_df,
            C=predictor_C,
            max_iter=predictor_max_iter,
        )
    except Exception as exc:
        return OCTFoldResult(
            fold_index=fold_index,
            status="prediction_failed",
            runtime_seconds=time.perf_counter() - start,
            graph_result=graph,
            error=f"prediction_failed: {exc}",
        )

    per_target_loss = {prediction.target: prediction.log_loss for prediction in predictions}
    per_target_baseline = {
        prediction.target: prediction.baseline_log_loss for prediction in predictions
    }
    per_target_mb_size = {prediction.target: prediction.mb_size for prediction in predictions}
    return OCTFoldResult(
        fold_index=fold_index,
        status="success",
        runtime_seconds=time.perf_counter() - start,
        per_target_loss=per_target_loss,
        per_target_baseline_loss=per_target_baseline,
        per_target_mb_size=per_target_mb_size,
        mean_log_loss=_mean([prediction.log_loss for prediction in predictions]),
        mean_skill=_mean([prediction.skill for prediction in predictions]),
        edge_density=graph_edge_density(graph),
        graph_result=graph,
    )


def _score_one_config(
    *,
    config: OCTConfig,
    folds,
    df: pd.DataFrame,
    catalog: Dict[str, Any],
    targets: Sequence[str],
    predictor_C: float,
    predictor_max_iter: int,
    sparsity_lambda: float,
) -> OCTConfigResult:
    fold_results: List[OCTFoldResult] = []
    for fold_index, (train_idx, test_idx) in enumerate(folds):
        fold_results.append(
            _score_single_fold(
                fold_index=fold_index,
                config=config,
                train_df=df.iloc[train_idx].reset_index(drop=True),
                test_df=df.iloc[test_idx].reset_index(drop=True),
                catalog=catalog,
                targets=targets,
                predictor_C=predictor_C,
                predictor_max_iter=predictor_max_iter,
            )
        )
    return aggregate_fold_results(
        config,
        fold_results,
        total_folds=len(folds),
        sparsity_lambda=sparsity_lambda,
    )


def run_oct_sweep(
    df: pd.DataFrame,
    grid: Sequence[OCTConfig],
    catalog: Dict[str, Any],
    *,
    targets: Optional[Sequence[str]] = None,
    k: int = 5,
    seed: int = 42,
    predictor_C: float = 1.0,
    predictor_max_iter: int = 200,
    parallelism: Optional[int] = None,
    sparsity_lambda: float = 0.0,
) -> List[OCTConfigResult]:
    if not grid:
        return []
    target_list = list(targets) if targets is not None else list(df.columns)
    folds = make_folds(df, k=k, seed=seed)
    results: List[OCTConfigResult] = []

    if parallelism and parallelism > 1:
        with ThreadPoolExecutor(max_workers=parallelism) as executor:
            future_to_cfg = {
                executor.submit(
                    _score_one_config,
                    config=cfg,
                    folds=folds,
                    df=df,
                    catalog=catalog,
                    targets=target_list,
                    predictor_C=predictor_C,
                    predictor_max_iter=predictor_max_iter,
                    sparsity_lambda=sparsity_lambda,
                ): cfg
                for cfg in grid
            }
            for future in as_completed(future_to_cfg):
                cfg = future_to_cfg[future]
                try:
                    result = future.result()
                except Exception as exc:
                    result = OCTConfigResult(
                        config=cfg,
                        fold_results=[],
                        total_folds=len(folds),
                        error=str(exc),
                    )
                results.append(result)
    else:
        for cfg in grid:
            results.append(
                _score_one_config(
                    config=cfg,
                    folds=folds,
                    df=df,
                    catalog=catalog,
                    targets=target_list,
                    predictor_C=predictor_C,
                    predictor_max_iter=predictor_max_iter,
                    sparsity_lambda=sparsity_lambda,
                )
            )

    results.sort(
        key=lambda result: (
            result.effective_score is None,
            -(result.effective_score if result.effective_score is not None else float("-inf")),
        )
    )
    return results
