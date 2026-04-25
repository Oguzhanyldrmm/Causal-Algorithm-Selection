from __future__ import annotations

import math
from typing import List, Optional

import numpy as np

from selection_training.discovery.base import CausalGraphResult

from .contracts import OCTConfig, OCTConfigResult, OCTFoldResult


def graph_edge_density(graph: CausalGraphResult) -> Optional[float]:
    if graph is None or graph.adj_matrix is None:
        return None
    adj = np.asarray(graph.adj_matrix)
    if adj.ndim != 2 or adj.shape[0] != adj.shape[1]:
        return None
    n = adj.shape[0]
    if n < 2:
        return 0.0
    present = 0
    for i in range(n):
        for j in range(i + 1, n):
            if adj[i][j] != 0 or adj[j][i] != 0:
                present += 1
    possible = n * (n - 1) // 2
    return float(present) / float(possible) if possible > 0 else 0.0


def aggregate_fold_results(
    config: OCTConfig,
    fold_results: List[OCTFoldResult],
    total_folds: int,
    *,
    sparsity_lambda: float = 0.0,
) -> OCTConfigResult:
    for fold in fold_results:
        if fold.edge_density is None and fold.graph_result is not None:
            fold.edge_density = graph_edge_density(fold.graph_result)

    successful = [f for f in fold_results if f.status == "success" and f.mean_skill is not None]
    if not successful:
        return OCTConfigResult(
            config=config,
            fold_results=list(fold_results),
            oct_score=None,
            adjusted_oct_score=None,
            mean_log_loss=None,
            log_loss_std=None,
            mean_edge_density=None,
            sparsity_lambda=float(sparsity_lambda),
            successful_folds=0,
            total_folds=total_folds,
            error="no_successful_folds",
        )

    skills = [f.mean_skill for f in successful if f.mean_skill is not None]
    losses = [f.mean_log_loss for f in successful if f.mean_log_loss is not None]
    densities = [f.edge_density for f in successful if f.edge_density is not None]

    oct_score = sum(skills) / len(skills) if skills else None
    mean_loss = sum(losses) / len(losses) if losses else None
    if losses and len(losses) > 1:
        mu = mean_loss or 0.0
        var = sum((x - mu) ** 2 for x in losses) / (len(losses) - 1)
        std = math.sqrt(max(var, 0.0))
    else:
        std = 0.0 if losses else None

    mean_density = sum(densities) / len(densities) if densities else None
    adjusted = None
    if oct_score is not None and sparsity_lambda > 0 and mean_density is not None:
        adjusted = float(oct_score) - float(sparsity_lambda) * float(mean_density)

    return OCTConfigResult(
        config=config,
        fold_results=list(fold_results),
        oct_score=oct_score,
        adjusted_oct_score=adjusted,
        mean_log_loss=mean_loss,
        log_loss_std=std,
        mean_edge_density=mean_density,
        sparsity_lambda=float(sparsity_lambda),
        successful_folds=len(successful),
        total_folds=total_folds,
    )
