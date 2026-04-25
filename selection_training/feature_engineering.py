from __future__ import annotations

import math
from typing import Iterable, Mapping

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import normalized_mutual_info_score

from .constants import GRAPH_FEATURE_NAMES, METADATA_FEATURE_NAMES


def _safe_divide(numerator: float, denominator: float) -> float:
    if denominator <= 0:
        return 0.0
    return float(numerator / denominator)


def _clip01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def _safe_nanmean(values: Iterable[float]) -> float:
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0 or np.isnan(arr).all():
        return 0.0
    return float(np.nanmean(arr))


def _safe_nanmax(values: Iterable[float]) -> float:
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0 or np.isnan(arr).all():
        return 0.0
    return float(np.nanmax(arr))


def infer_variable_type(series: pd.Series) -> str:
    observed = series.dropna()
    if observed.empty:
        return "categorical"
    n_unique = observed.nunique(dropna=True)
    if n_unique <= 2:
        return "binary"
    if pd.api.types.is_float_dtype(observed):
        return "continuous"
    if pd.api.types.is_integer_dtype(observed):
        return "categorical" if n_unique <= 20 else "continuous"
    return "categorical"


def _numeric_frame(df: pd.DataFrame) -> pd.DataFrame:
    numeric_df = df.apply(pd.to_numeric, errors="coerce")
    return numeric_df.dropna(axis=1, how="all")


def _upper_triangle_values(matrix: pd.DataFrame) -> np.ndarray:
    if matrix.shape[0] < 2:
        return np.asarray([], dtype=float)
    upper = matrix.where(np.triu(np.ones(matrix.shape), k=1).astype(bool))
    return upper.stack().astype(float).to_numpy()


def _normalized_entropy(values: Iterable[float]) -> float:
    arr = np.asarray(list(values), dtype=float)
    if arr.size <= 1:
        return 0.0
    total = float(arr.sum())
    if total <= 0:
        return 0.0
    probabilities = arr / total
    probabilities = probabilities[probabilities > 0]
    if probabilities.size == 0:
        return 0.0
    entropy = -float(np.sum(probabilities * np.log(probabilities)))
    max_entropy = math.log(float(arr.size))
    return _clip01(_safe_divide(entropy, max_entropy))


def _continuous_association(left: pd.Series, right: pd.Series) -> float:
    pair = pd.concat([left, right], axis=1).dropna()
    if pair.shape[0] < 2:
        return 0.0
    corr = pair.iloc[:, 0].corr(pair.iloc[:, 1], method="spearman")
    if pd.isna(corr):
        return 0.0
    return _clip01(abs(float(corr)))


def _discrete_association(left: pd.Series, right: pd.Series) -> float:
    pair = pd.concat([left.astype(str), right.astype(str)], axis=1).dropna()
    if pair.shape[0] < 2:
        return 0.0
    return _clip01(float(normalized_mutual_info_score(pair.iloc[:, 0], pair.iloc[:, 1])))


def _correlation_ratio(categories: pd.Series, measurements: pd.Series) -> float:
    pair = pd.concat([categories, measurements], axis=1).dropna()
    if pair.shape[0] < 2:
        return 0.0
    categories_encoded, _ = pd.factorize(pair.iloc[:, 0].astype(str))
    values = pd.to_numeric(pair.iloc[:, 1], errors="coerce").to_numpy(dtype=float)
    valid = ~np.isnan(values)
    if valid.sum() < 2:
        return 0.0
    categories_encoded = categories_encoded[valid]
    values = values[valid]
    grand_mean = float(values.mean())
    total_variance = float(np.sum((values - grand_mean) ** 2))
    if total_variance <= 0:
        return 0.0
    between_group = 0.0
    for category_id in np.unique(categories_encoded):
        category_values = values[categories_encoded == category_id]
        if category_values.size == 0:
            continue
        between_group += float(category_values.size) * float((category_values.mean() - grand_mean) ** 2)
    return _clip01(_safe_divide(between_group, total_variance))


def build_association_matrix(df: pd.DataFrame) -> pd.DataFrame:
    columns = [str(column) for column in df.columns]
    matrix = pd.DataFrame(np.eye(len(columns), dtype=float), index=columns, columns=columns)
    dtypes = {column: infer_variable_type(df[column]) for column in df.columns}
    for left_idx, left_name in enumerate(columns):
        for right_name in columns[left_idx + 1 :]:
            left_series = df[left_name]
            right_series = df[right_name]
            left_dtype = dtypes[left_name]
            right_dtype = dtypes[right_name]
            if left_dtype == "continuous" and right_dtype == "continuous":
                association = _continuous_association(
                    pd.to_numeric(left_series, errors="coerce"),
                    pd.to_numeric(right_series, errors="coerce"),
                )
            elif left_dtype != "continuous" and right_dtype != "continuous":
                association = _discrete_association(left_series, right_series)
            else:
                if left_dtype == "continuous":
                    association = _correlation_ratio(right_series, pd.to_numeric(left_series, errors="coerce"))
                else:
                    association = _correlation_ratio(left_series, pd.to_numeric(right_series, errors="coerce"))
            matrix.loc[left_name, right_name] = association
            matrix.loc[right_name, left_name] = association
    return matrix


def extract_metadata_features(df: pd.DataFrame) -> dict[str, float]:
    numeric_df = _numeric_frame(df)
    n_features = max(1, df.shape[1])
    dtypes = [infer_variable_type(df[column]) for column in df.columns]
    continuous_ratio = dtypes.count("continuous") / n_features
    categorical_ratio = (dtypes.count("binary") + dtypes.count("categorical")) / n_features
    cardinalities = [float(max(1, df[column].dropna().nunique())) for column in df.columns]
    variances = numeric_df.var(axis=0, ddof=0).astype(float) if not numeric_df.empty else pd.Series(dtype=float)
    skewnesses = numeric_df.skew(axis=0).astype(float) if not numeric_df.empty else pd.Series(dtype=float)
    kurtoses = numeric_df.kurt(axis=0).astype(float) if not numeric_df.empty else pd.Series(dtype=float)
    association_matrix = build_association_matrix(df) if df.shape[1] >= 2 else pd.DataFrame()
    association_values = _upper_triangle_values(association_matrix) if not association_matrix.empty else np.asarray([], dtype=float)
    feature_sparsity_ratio = (
        float((numeric_df == 0).sum().sum() / numeric_df.size) if not numeric_df.empty else 0.0
    )

    features = {
        "n_samples": float(df.shape[0]),
        "n_features": float(df.shape[1]),
        "sample_to_feature_ratio": float(_safe_divide(df.shape[0], max(1, df.shape[1]))),
        "continuous_ratio": float(continuous_ratio),
        "categorical_ratio": float(categorical_ratio),
        "missing_ratio": float(df.isna().sum().sum() / max(1, df.size)),
        "avg_variance": float(_safe_nanmean(variances.tolist())),
        "avg_skewness": float(_safe_nanmean(skewnesses.tolist())),
        "avg_kurtosis": float(_safe_nanmean(kurtoses.tolist())),
        "avg_cardinality": float(_safe_nanmean(cardinalities)),
        "max_cardinality": float(_safe_nanmax(cardinalities)),
        "cardinality_entropy": float(_normalized_entropy(cardinalities)),
        "mean_abs_correlation": float(_safe_nanmean(association_values.tolist())),
        "max_abs_correlation": float(association_values.max()) if association_values.size else 0.0,
        "feature_sparsity_ratio": float(feature_sparsity_ratio),
    }
    return features


def build_proxy_graph(df: pd.DataFrame, correlation_threshold: float = 0.30) -> tuple[nx.Graph, pd.DataFrame]:
    graph = nx.Graph()
    graph.add_nodes_from([str(column) for column in df.columns])
    if df.shape[1] < 2:
        return graph, pd.DataFrame(index=df.columns, columns=df.columns).fillna(0.0)
    association_matrix = build_association_matrix(df).fillna(0.0)
    columns = list(association_matrix.columns)
    for left_idx, left in enumerate(columns):
        for right in columns[left_idx + 1 :]:
            association_value = float(association_matrix.loc[left, right])
            if association_value > float(correlation_threshold):
                graph.add_edge(left, right, weight=association_value)
    return graph, association_matrix


def _degree_gini(graph: nx.Graph) -> float:
    degrees = np.asarray([degree for _, degree in graph.degree()], dtype=float)
    if degrees.size == 0 or float(degrees.sum()) <= 0:
        return 0.0
    degrees = np.sort(degrees)
    index = np.arange(1, degrees.size + 1, dtype=float)
    gini = np.sum((2 * index - degrees.size - 1) * degrees) / (degrees.size * degrees.sum())
    return float(max(0.0, gini))


def _largest_connected_component(graph: nx.Graph) -> nx.Graph:
    components = list(nx.connected_components(graph))
    if not components:
        return graph.copy()
    largest_nodes = max(components, key=len)
    return graph.subgraph(largest_nodes).copy()


def _eigenvector_centrality_values(graph: nx.Graph) -> dict[str, float]:
    if graph.number_of_nodes() == 0:
        return {}
    values = {str(node): 0.0 for node in graph.nodes}
    if graph.number_of_edges() == 0:
        return values
    for component_nodes in nx.connected_components(graph):
        subgraph = graph.subgraph(component_nodes).copy()
        if subgraph.number_of_nodes() == 1:
            values[str(next(iter(component_nodes)))] = 0.0
            continue
        try:
            centrality = nx.eigenvector_centrality_numpy(subgraph)
        except Exception:
            centrality = nx.eigenvector_centrality(subgraph, max_iter=1000, tol=1e-06)
        for node, score in centrality.items():
            values[str(node)] = float(score)
    return values


def extract_graph_metrics(graph: nx.Graph) -> dict[str, float]:
    if graph.number_of_nodes() == 0:
        return {name: 0.0 for name in GRAPH_FEATURE_NAMES}
    degrees = np.asarray([degree for _, degree in graph.degree()], dtype=float)
    avg_degree = float(degrees.mean()) if degrees.size else 0.0
    degree_centrality = nx.degree_centrality(graph) if graph.number_of_nodes() > 1 else {node: 0.0 for node in graph.nodes}
    betweenness = (
        nx.betweenness_centrality(graph, normalized=True)
        if graph.number_of_edges() > 0
        else {node: 0.0 for node in graph.nodes}
    )
    eigenvector = _eigenvector_centrality_values(graph)
    lcc = _largest_connected_component(graph)
    if lcc.number_of_nodes() <= 1:
        graph_diameter = 0.0
        avg_shortest_path_length = 0.0
    else:
        graph_diameter = float(nx.diameter(lcc))
        avg_shortest_path_length = float(nx.average_shortest_path_length(lcc))
    if graph.number_of_edges() > 0:
        communities = list(nx.algorithms.community.greedy_modularity_communities(graph))
        modularity = float(nx.algorithms.community.modularity(graph, communities))
    else:
        communities = [{node} for node in graph.nodes]
        modularity = 0.0
    community_sizes = np.asarray([len(community) for community in communities], dtype=float)
    if community_sizes.size <= 1 or float(community_sizes.sum()) <= 0:
        community_size_entropy = 0.0
    else:
        probabilities = community_sizes / community_sizes.sum()
        entropy = -float(np.sum(probabilities * np.log(probabilities)))
        community_size_entropy = float(entropy / math.log(len(probabilities)))
    return {
        "graph_density": float(nx.density(graph)),
        "avg_degree": float(avg_degree),
        "degree_gini": float(_degree_gini(graph)),
        "avg_clustering_coefficient": float(nx.average_clustering(graph)) if graph.number_of_edges() > 0 else 0.0,
        "graph_diameter": float(graph_diameter),
        "avg_shortest_path_length": float(avg_shortest_path_length),
        "modularity": float(modularity),
        "num_connected_components": float(nx.number_connected_components(graph)),
        "max_degree_centrality": float(max(degree_centrality.values(), default=0.0)),
        "mean_betweenness_centrality": float(_safe_nanmean(betweenness.values())),
        "max_betweenness_centrality": float(max(betweenness.values(), default=0.0)),
        "mean_eigenvector_centrality": float(_safe_nanmean(eigenvector.values())),
        "max_eigenvector_centrality": float(max(eigenvector.values(), default=0.0)),
        "num_communities": float(len(communities)),
        "community_size_entropy": float(community_size_entropy),
    }


def split_feature_tables(features: Mapping[str, float]) -> tuple[dict[str, float], dict[str, float]]:
    metadata = {name: float(features.get(name, 0.0)) for name in METADATA_FEATURE_NAMES}
    graph = {name: float(features.get(name, 0.0)) for name in GRAPH_FEATURE_NAMES}
    return metadata, graph
