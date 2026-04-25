from __future__ import annotations

import numpy as np
import pandas as pd

from ..base import BaseDiscoveryAlgorithm, CausalGraphResult

try:
    from causallearn.search.ConstraintBased.FCI import fci
    from causallearn.search.ConstraintBased.PC import pc
except ImportError as exc:  # pragma: no cover - dependency guard
    raise ImportError(
        "causal-learn is required for causal-learn adapters. Install the package 'causal-learn'."
    ) from exc


class PCDiscreteAlgorithm(BaseDiscoveryAlgorithm):
    def run(self, df: pd.DataFrame) -> CausalGraphResult:
        cg = pc(
            df.values,
            alpha=self.hyperparams.get("alpha", 0.01),
            indep_test=self.hyperparams.get("indep_test", "gsq"),
            stable=self.hyperparams.get("stable", True),
            uc_rule=self.hyperparams.get("uc_rule", 0),
            show_progress=False,
            node_names=list(df.columns),
        )
        adj = np.asarray(cg.G.graph, dtype=float)
        return CausalGraphResult(
            algorithm_name=self.name,
            adj_matrix=adj,
            nodes=list(df.columns),
            graph_type="cpdag",
            extra_info=dict(self.hyperparams),
        )


class FCIAlgorithm(BaseDiscoveryAlgorithm):
    def run(self, df: pd.DataFrame) -> CausalGraphResult:
        graph, edges = fci(
            df.values,
            independence_test_method=self.hyperparams.get("indep_test", "fisherz"),
            alpha=self.hyperparams.get("alpha", 0.05),
            depth=self.hyperparams.get("depth", -1),
            verbose=False,
            show_progress=False,
            node_names=list(df.columns),
        )
        return CausalGraphResult(
            algorithm_name=self.name,
            adj_matrix=np.asarray(graph.graph, dtype=float),
            nodes=list(df.columns),
            graph_type="pag",
            extra_info={**dict(self.hyperparams), "edges": [str(edge) for edge in edges]},
        )
