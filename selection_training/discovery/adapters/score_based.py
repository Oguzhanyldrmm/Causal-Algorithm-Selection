from __future__ import annotations

import numpy as np
import pandas as pd

from ..base import BaseDiscoveryAlgorithm, CausalGraphResult

try:
    from pgmpy.estimators import GES, HillClimbSearch, MmhcEstimator
    try:
        from pgmpy.estimators import BDeuScore, BicScore, K2Score
    except ImportError:  # pragma: no cover
        from pgmpy.estimators import BDeu as BDeuScore
        from pgmpy.estimators import BIC as BicScore
        from pgmpy.estimators import K2 as K2Score
except ImportError as exc:  # pragma: no cover - dependency guard
    raise ImportError(
        "pgmpy is required for score-based adapters. Install the package 'pgmpy'."
    ) from exc


def _pgmpy_dag_to_adj_matrix(model, nodes: list[str]) -> np.ndarray:
    adj = np.zeros((len(nodes), len(nodes)), dtype=float)
    node_to_idx = {node: idx for idx, node in enumerate(nodes)}
    for left, right in model.edges():
        adj[node_to_idx[left], node_to_idx[right]] = 1.0
    return adj


def _discretize_dataframe(df: pd.DataFrame, n_bins: int = 5) -> pd.DataFrame:
    df_discrete = df.copy()
    for column in df_discrete.columns:
        if df_discrete[column].dtype in [np.float64, np.float32, float]:
            try:
                df_discrete[column] = pd.qcut(
                    df_discrete[column], q=n_bins, labels=False, duplicates="drop"
                )
            except ValueError:
                df_discrete[column] = pd.cut(df_discrete[column], bins=n_bins, labels=False)
        df_discrete[column] = df_discrete[column].astype("category")
    return df_discrete


def _build_search_schedule(total_budget: int) -> list[int]:
    total_budget = int(total_budget)
    if total_budget <= 60_000:
        return [total_budget]
    if total_budget <= 150_000:
        first = total_budget // 2
        return [first, total_budget - first]
    first = total_budget // 4
    second = total_budget // 4
    third = total_budget - first - second
    return [first, second, third]


def _run_budgeted_search(
    search: HillClimbSearch,
    scoring_fn,
    *,
    max_iter: int,
    max_indegree: int | None,
    epsilon: float,
    tabu_length: int | None = None,
):
    schedule = _build_search_schedule(max_iter)
    best_model = None
    prev_score = None
    search_rounds = []
    for stage_iter in schedule:
        kwargs = {
            "scoring_method": scoring_fn,
            "start_dag": best_model,
            "max_iter": int(stage_iter),
            "max_indegree": max_indegree,
            "epsilon": epsilon,
            "show_progress": False,
        }
        if tabu_length is not None:
            kwargs["tabu_length"] = tabu_length
        best_model = search.estimate(**kwargs)
        score = float(scoring_fn.score(best_model))
        search_rounds.append({"stage_max_iter": int(stage_iter), "score": score})
        if prev_score is not None and abs(score - prev_score) <= epsilon:
            break
        prev_score = score
    return best_model, search_rounds


def _normalize_scoring_method_name(scoring_method: str) -> str:
    normalized = str(scoring_method).strip().lower()
    if normalized in {"bic", "bic-d"}:
        return "bic"
    if normalized == "bdeu":
        return "bdeu"
    if normalized == "k2":
        return "k2"
    raise ValueError(
        f"Unsupported scoring_method={scoring_method!r}. Expected one of: bic, bic-d, bdeu, k2."
    )


def _make_scoring_fn(
    df_discrete: pd.DataFrame,
    scoring_method: str,
    *,
    equivalent_sample_size: float | None = None,
):
    normalized = _normalize_scoring_method_name(scoring_method)
    if normalized == "k2":
        return K2Score(df_discrete)
    if normalized == "bdeu":
        if equivalent_sample_size is None:
            equivalent_sample_size = 10.0
        try:
            return BDeuScore(df_discrete, equivalent_sample_size=float(equivalent_sample_size))
        except TypeError:  # pragma: no cover - compatibility for older pgmpy releases
            return BDeuScore(df_discrete)
    return BicScore(df_discrete)


class HillClimbingAlgorithm(BaseDiscoveryAlgorithm):
    def run(self, df: pd.DataFrame) -> CausalGraphResult:
        df_discrete = _discretize_dataframe(df)
        search = HillClimbSearch(df_discrete)
        scoring_method = _normalize_scoring_method_name(self.hyperparams.get("scoring_method", "bic"))
        scoring_fn = _make_scoring_fn(
            df_discrete,
            scoring_method,
            equivalent_sample_size=self.hyperparams.get("equivalent_sample_size"),
        )
        best_model, search_rounds = _run_budgeted_search(
            search,
            scoring_fn,
            max_iter=int(self.hyperparams.get("max_iter", 100_000)),
            max_indegree=self.hyperparams.get("max_indegree"),
            epsilon=float(self.hyperparams.get("epsilon", 1e-4)),
        )
        return CausalGraphResult(
            algorithm_name=self.name,
            adj_matrix=_pgmpy_dag_to_adj_matrix(best_model, list(df.columns)),
            nodes=list(df.columns),
            graph_type="dag",
            extra_info={
                **dict(self.hyperparams),
                "score_scale_group": f"pgmpy:{scoring_method}",
                "score": float(scoring_fn.score(best_model)),
                "search_rounds": search_rounds,
            },
        )


class TabuSearchAlgorithm(BaseDiscoveryAlgorithm):
    def run(self, df: pd.DataFrame) -> CausalGraphResult:
        df_discrete = _discretize_dataframe(df)
        search = HillClimbSearch(df_discrete)
        scoring_method = _normalize_scoring_method_name(self.hyperparams.get("scoring_method", "bic"))
        scoring_fn = _make_scoring_fn(
            df_discrete,
            scoring_method,
            equivalent_sample_size=self.hyperparams.get("equivalent_sample_size"),
        )
        best_model, search_rounds = _run_budgeted_search(
            search,
            scoring_fn,
            max_iter=int(self.hyperparams.get("max_iter", 100_000)),
            max_indegree=self.hyperparams.get("max_indegree"),
            epsilon=float(self.hyperparams.get("epsilon", 1e-4)),
            tabu_length=int(self.hyperparams.get("tabu_length", 100)),
        )
        return CausalGraphResult(
            algorithm_name=self.name,
            adj_matrix=_pgmpy_dag_to_adj_matrix(best_model, list(df.columns)),
            nodes=list(df.columns),
            graph_type="dag",
            extra_info={
                **dict(self.hyperparams),
                "score_scale_group": f"pgmpy:{scoring_method}",
                "score": float(scoring_fn.score(best_model)),
                "search_rounds": search_rounds,
            },
        )


class K2Algorithm(BaseDiscoveryAlgorithm):
    def run(self, df: pd.DataFrame) -> CausalGraphResult:
        df_discrete = _discretize_dataframe(df)
        search = HillClimbSearch(df_discrete)
        scoring_fn = K2Score(df_discrete)
        best_model = search.estimate(
            scoring_method=scoring_fn,
            max_indegree=self.hyperparams.get("max_parents"),
        )
        return CausalGraphResult(
            algorithm_name=self.name,
            adj_matrix=_pgmpy_dag_to_adj_matrix(best_model, list(df.columns)),
            nodes=list(df.columns),
            graph_type="dag",
            extra_info={
                **dict(self.hyperparams),
                "score_scale_group": "pgmpy:k2",
                "score": float(scoring_fn.score(best_model)),
            },
        )


class GESAlgorithm(BaseDiscoveryAlgorithm):
    def run(self, df: pd.DataFrame) -> CausalGraphResult:
        df_discrete = _discretize_dataframe(df)
        scoring_method = _normalize_scoring_method_name(self.hyperparams.get("scoring_method", "bic"))
        scoring_fn = _make_scoring_fn(
            df_discrete,
            scoring_method,
            equivalent_sample_size=self.hyperparams.get("equivalent_sample_size"),
        )
        search = GES(
            df_discrete,
            use_cache=bool(self.hyperparams.get("use_cache", True)),
        )
        best_model = search.estimate(
            scoring_method=scoring_fn,
            min_improvement=float(self.hyperparams.get("min_improvement", 1e-6)),
            debug=False,
        )
        return CausalGraphResult(
            algorithm_name=self.name,
            adj_matrix=_pgmpy_dag_to_adj_matrix(best_model, list(df.columns)),
            nodes=list(df.columns),
            graph_type="dag",
            extra_info={
                **dict(self.hyperparams),
                "score_scale_group": f"pgmpy:{scoring_method}",
                "score": float(scoring_fn.score(best_model)),
            },
        )


class MMHCAlgorithm(BaseDiscoveryAlgorithm):
    def run(self, df: pd.DataFrame) -> CausalGraphResult:
        df_discrete = _discretize_dataframe(df)
        scoring_method = _normalize_scoring_method_name(self.hyperparams.get("scoring_method", "bdeu"))
        scoring_fn = _make_scoring_fn(
            df_discrete,
            scoring_method,
            equivalent_sample_size=self.hyperparams.get("equivalent_sample_size"),
        )
        search = MmhcEstimator(df_discrete)
        best_model = search.estimate(
            scoring_method=scoring_fn,
            tabu_length=int(self.hyperparams.get("tabu_length", 10)),
            significance_level=float(self.hyperparams.get("significance_level", 0.01)),
        )
        return CausalGraphResult(
            algorithm_name=self.name,
            adj_matrix=_pgmpy_dag_to_adj_matrix(best_model, list(df.columns)),
            nodes=list(df.columns),
            graph_type="dag",
            extra_info={
                **dict(self.hyperparams),
                "score_scale_group": f"pgmpy:{scoring_method}",
                "score": float(scoring_fn.score(best_model)),
            },
        )
