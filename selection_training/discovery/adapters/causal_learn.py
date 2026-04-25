from __future__ import annotations

import numpy as np
import pandas as pd

from ..base import BaseDiscoveryAlgorithm, CausalGraphResult

try:
    from causallearn.search.ConstraintBased.FCI import fci
    from causallearn.search.ConstraintBased.PC import pc
    from causallearn.search.PermutationBased.BOSS import boss
    from causallearn.search.PermutationBased.GRaSP import grasp
except ImportError as exc:  # pragma: no cover - dependency guard
    raise ImportError(
        "causal-learn is required for causal-learn adapters. Install the package 'causal-learn'."
    ) from exc


def _normalize_permutation_score_name(score_func: str) -> str:
    normalized = str(score_func).strip().lower()
    if normalized in {"bdeu", "local_score_bdeu"}:
        return "local_score_BDeu"
    raise ValueError(
        f"Unsupported score_func={score_func!r}. Expected one of: bdeu, local_score_BDeu."
    )


def _build_bdeu_parameters(df: pd.DataFrame, hyperparams: dict[str, object]) -> dict[str, object]:
    return {
        "sample_prior": float(hyperparams.get("sample_prior", 1.0)),
        "structure_prior": float(hyperparams.get("structure_prior", 1.0)),
        "r_i_map": {
            idx: int(max(1, df.iloc[:, idx].dropna().nunique()))
            for idx in range(df.shape[1])
        },
    }


def _resolve_permutation_score(
    df: pd.DataFrame,
    hyperparams: dict[str, object],
) -> tuple[str, dict[str, object]]:
    score_func = _normalize_permutation_score_name(
        str(hyperparams.get("score_func", "bdeu"))
    )
    if score_func == "local_score_BDeu":
        return score_func, _build_bdeu_parameters(df, hyperparams)
    raise ValueError(f"Unsupported resolved score function: {score_func!r}")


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


class BOSSAlgorithm(BaseDiscoveryAlgorithm):
    def run(self, df: pd.DataFrame) -> CausalGraphResult:
        score_func, parameters = _resolve_permutation_score(df, dict(self.hyperparams))
        graph = boss(
            df.values,
            score_func=score_func,
            parameters=parameters,
            verbose=False,
            node_names=list(df.columns),
        )
        return CausalGraphResult(
            algorithm_name=self.name,
            adj_matrix=np.asarray(graph.graph, dtype=float),
            nodes=list(df.columns),
            graph_type="cpdag",
            extra_info={
                **dict(self.hyperparams),
                "score_scale_group": f"causal_learn:{score_func}",
            },
        )


class GRaSPAlgorithm(BaseDiscoveryAlgorithm):
    def run(self, df: pd.DataFrame) -> CausalGraphResult:
        score_func, parameters = _resolve_permutation_score(df, dict(self.hyperparams))
        graph = grasp(
            df.values,
            score_func=score_func,
            depth=int(self.hyperparams.get("depth", 3)),
            parameters=parameters,
            verbose=False,
            node_names=list(df.columns),
        )
        return CausalGraphResult(
            algorithm_name=self.name,
            adj_matrix=np.asarray(graph.graph, dtype=float),
            nodes=list(df.columns),
            graph_type="cpdag",
            extra_info={
                **dict(self.hyperparams),
                "score_scale_group": f"causal_learn:{score_func}",
            },
        )
