from __future__ import annotations

METADATA_FEATURE_NAMES: tuple[str, ...] = (
    "n_samples",
    "n_features",
    "sample_to_feature_ratio",
    "continuous_ratio",
    "categorical_ratio",
    "missing_ratio",
    "avg_variance",
    "avg_skewness",
    "avg_kurtosis",
    "avg_cardinality",
    "max_cardinality",
    "cardinality_entropy",
    "mean_abs_correlation",
    "max_abs_correlation",
    "feature_sparsity_ratio",
)

GRAPH_FEATURE_NAMES: tuple[str, ...] = (
    "graph_density",
    "avg_degree",
    "degree_gini",
    "avg_clustering_coefficient",
    "graph_diameter",
    "avg_shortest_path_length",
    "modularity",
    "num_connected_components",
    "max_degree_centrality",
    "mean_betweenness_centrality",
    "max_betweenness_centrality",
    "mean_eigenvector_centrality",
    "max_eigenvector_centrality",
    "num_communities",
    "community_size_entropy",
)

ALL_FEATURE_NAMES: tuple[str, ...] = METADATA_FEATURE_NAMES + GRAPH_FEATURE_NAMES

DEFAULT_DISCRETE_ALGORITHMS: tuple[str, ...] = (
    "PC_discrete",
    "FCI",
    "GES",
    "MMHC",
    "BOSS",
    "GRaSP",
    "HC",
    "Tabu",
    "K2",
)

DEFAULT_POOLED_FEATURE_NAMES: tuple[str, ...] = (
    "sample_to_feature_ratio",
    "continuous_ratio",
    "categorical_ratio",
    "avg_cardinality",
    "mean_abs_correlation",
    "max_abs_correlation",
    "graph_density",
    "avg_clustering_coefficient",
    "modularity",
    "num_connected_components",
    "degree_gini",
)

DEFAULT_PAIRWISE_LITE_FEATURE_NAMES: tuple[str, ...] = (
    "sample_to_feature_ratio",
    "max_abs_correlation",
    "avg_clustering_coefficient",
    "num_connected_components",
    "modularity",
)

DEFAULT_FEATURE_NORMALIZATION_CONFIG: dict[str, dict[str, float | str]] = {
    "n_samples": {"mode": "log_minmax", "min": 10.0, "max": 100_000.0},
    "n_features": {"mode": "minmax", "min": 2.0, "max": 100.0},
    "sample_to_feature_ratio": {"mode": "log_minmax", "min": 1.0, "max": 10_000.0},
    "avg_variance": {"mode": "minmax", "min": 0.0, "max": 5.0},
    "avg_skewness": {"mode": "minmax", "min": -2.0, "max": 2.0},
    "avg_kurtosis": {"mode": "minmax", "min": -2.0, "max": 10.0},
    "avg_cardinality": {"mode": "minmax", "min": 1.0, "max": 100.0},
    "max_cardinality": {"mode": "minmax", "min": 1.0, "max": 100.0},
}
