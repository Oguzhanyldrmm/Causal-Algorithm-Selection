from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

from .discovery.base import CausalGraphResult


def _safe_ratio(numerator: float, denominator: float) -> float:
    return 0.0 if denominator <= 0 else numerator / denominator


def _pair_key(left: str, right: str) -> tuple[str, str]:
    return tuple(sorted((left, right)))


@dataclass
class GroundTruthGraph:
    dataset_name: str
    nodes: List[str]
    directed_edges: List[Tuple[str, str]]
    undirected_edges: List[Tuple[str, str]]
    graph_type: str
    source_path: str
    dag_edges: List[Tuple[str, str]] = field(default_factory=list)

    @property
    def directed_edge_set(self) -> set[tuple[str, str]]:
        return {(str(src), str(dst)) for src, dst in self.directed_edges}

    @property
    def undirected_pair_set(self) -> set[tuple[str, str]]:
        return {_pair_key(str(a), str(b)) for a, b in self.undirected_edges}

    @property
    def adjacency_pair_set(self) -> set[tuple[str, str]]:
        adjacency = {_pair_key(src, dst) for src, dst in self.directed_edge_set}
        adjacency |= self.undirected_pair_set
        return adjacency

    def pair_state(self, left: str, right: str) -> str:
        pair = _pair_key(left, right)
        if pair not in self.adjacency_pair_set:
            return "none"
        if pair in self.undirected_pair_set:
            return "undirected"
        canon_left, canon_right = pair
        if (canon_left, canon_right) in self.directed_edge_set:
            return "forward"
        if (canon_right, canon_left) in self.directed_edge_set:
            return "reverse"
        return "undirected"


def load_ground_truth_graph(dataset_name: str, catalog_path: str = "config/ground_truth") -> GroundTruthGraph:
    file_path = Path(catalog_path) / f"{dataset_name}.json"
    payload = json.loads(file_path.read_text())
    nodes = [str(node) for node in payload.get("nodes", [])]
    directed_raw = payload.get("directed_edges")
    undirected_raw = payload.get("undirected_edges") or []
    legacy_edges = payload.get("edges") or []
    dag_edges_raw = payload.get("dag_edges") or legacy_edges
    graph_type = str(payload.get("graph_type") or "").lower()
    if directed_raw is None:
        directed_raw = legacy_edges
        if not graph_type:
            graph_type = "dag"
    elif not graph_type:
        graph_type = "cpdag" if undirected_raw else "dag"
    directed_edges = [(str(src), str(dst)) for src, dst in directed_raw]
    undirected_edges = [(str(a), str(b)) for a, b in undirected_raw]
    dag_edges = [(str(src), str(dst)) for src, dst in dag_edges_raw]
    return GroundTruthGraph(
        dataset_name=str(payload.get("dataset_name", dataset_name)),
        nodes=nodes,
        directed_edges=directed_edges,
        undirected_edges=undirected_edges,
        graph_type=graph_type,
        source_path=str(file_path.resolve(strict=False)),
        dag_edges=dag_edges,
    )


def _extract_graph_structure(
    graph: CausalGraphResult,
) -> tuple[set[tuple[str, str]], set[tuple[str, str]], set[tuple[str, str]]]:
    directed_edges: set[tuple[str, str]] = set()
    undirected_pairs: set[tuple[str, str]] = set()
    adjacency_pairs: set[tuple[str, str]] = set()
    adj = np.asarray(graph.adj_matrix)
    nodes = [str(node) for node in graph.nodes]
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            left = adj[i][j]
            right = adj[j][i]
            if left == 0 and right == 0:
                continue
            src = nodes[i]
            dst = nodes[j]
            pair = _pair_key(src, dst)
            adjacency_pairs.add(pair)
            if left == -1 and right == 1:
                directed_edges.add((src, dst))
                continue
            if left == 1 and right == -1:
                directed_edges.add((dst, src))
                continue
            if left == -1 and right == -1:
                undirected_pairs.add(pair)
                continue
            if left > 0 and right > 0:
                undirected_pairs.add(pair)
                continue
            if left > 0 and right <= 0:
                directed_edges.add((src, dst))
            elif right > 0 and left <= 0:
                directed_edges.add((dst, src))
    return directed_edges, undirected_pairs, adjacency_pairs


def _predicted_pair_state(
    pair: tuple[str, str],
    directed_edges: set[tuple[str, str]],
    undirected_pairs: set[tuple[str, str]],
    adjacency_pairs: set[tuple[str, str]],
) -> str:
    if pair not in adjacency_pairs:
        return "none"
    if pair in undirected_pairs:
        return "undirected"
    left, right = pair
    if (left, right) in directed_edges:
        return "forward"
    if (right, left) in directed_edges:
        return "reverse"
    return "undirected"


def _structural_hamming_distance(
    truth: GroundTruthGraph,
    predicted_directed_edges: set[tuple[str, str]],
    predicted_undirected_pairs: set[tuple[str, str]],
    predicted_adjacency_pairs: set[tuple[str, str]],
) -> int:
    shd = 0
    for i, left in enumerate(truth.nodes):
        for right in truth.nodes[i + 1 :]:
            pair = _pair_key(left, right)
            truth_state = truth.pair_state(left, right)
            pred_state = _predicted_pair_state(
                pair,
                predicted_directed_edges,
                predicted_undirected_pairs,
                predicted_adjacency_pairs,
            )
            if truth_state != pred_state:
                shd += 1
    return shd


def evaluate_graph_against_ground_truth(
    graph: CausalGraphResult,
    truth: GroundTruthGraph,
) -> Dict[str, Any]:
    predicted_nodes = {str(node) for node in graph.nodes}
    truth_nodes = set(truth.nodes)
    if predicted_nodes != truth_nodes:
        return {
            "algorithm_name": graph.algorithm_name,
            "status": "node_mismatch",
            "graph_type": graph.graph_type,
            "ground_truth_graph_type": truth.graph_type,
            "predicted_node_count": len(predicted_nodes),
            "truth_node_count": len(truth_nodes),
        }

    predicted_directed_edges, predicted_undirected_pairs, predicted_adjacency_pairs = _extract_graph_structure(graph)
    truth_directed_edges = truth.directed_edge_set
    truth_undirected_pairs = truth.undirected_pair_set
    truth_adjacency_pairs = truth.adjacency_pair_set

    adjacency_tp = len(predicted_adjacency_pairs & truth_adjacency_pairs)
    adjacency_fp = len(predicted_adjacency_pairs - truth_adjacency_pairs)
    adjacency_fn = len(truth_adjacency_pairs - predicted_adjacency_pairs)
    adjacency_tn = (len(truth.nodes) * (len(truth.nodes) - 1) // 2) - len(truth_adjacency_pairs) - adjacency_fp
    directed_tp = len(predicted_directed_edges & truth_directed_edges)
    directed_fp = len(predicted_directed_edges - truth_directed_edges)
    directed_fn = len(truth_directed_edges - predicted_directed_edges)
    undirected_tp = len(predicted_undirected_pairs & truth_undirected_pairs)
    undirected_fp = len(predicted_undirected_pairs - truth_undirected_pairs)
    undirected_fn = len(truth_undirected_pairs - predicted_undirected_pairs)

    directed_precision = _safe_ratio(directed_tp, directed_tp + directed_fp)
    directed_recall = _safe_ratio(directed_tp, directed_tp + directed_fn)
    directed_f1 = _safe_ratio(2 * directed_precision * directed_recall, directed_precision + directed_recall)
    adjacency_precision = _safe_ratio(adjacency_tp, adjacency_tp + adjacency_fp)
    adjacency_recall = _safe_ratio(adjacency_tp, adjacency_tp + adjacency_fn)
    adjacency_f1 = _safe_ratio(2 * adjacency_precision * adjacency_recall, adjacency_precision + adjacency_recall)
    shd = _structural_hamming_distance(
        truth,
        predicted_directed_edges,
        predicted_undirected_pairs,
        predicted_adjacency_pairs,
    )
    recovered_true_edges = adjacency_tp
    orientation_accuracy_on_recovered_edges = _safe_ratio(directed_tp + undirected_tp, recovered_true_edges)

    return {
        "algorithm_name": graph.algorithm_name,
        "status": "evaluated",
        "graph_type": graph.graph_type,
        "ground_truth_graph_type": truth.graph_type,
        "predicted_directed_edge_count": len(predicted_directed_edges),
        "predicted_undirected_pair_count": len(predicted_undirected_pairs),
        "predicted_adjacency_count": len(predicted_adjacency_pairs),
        "truth_directed_pair_count": len(truth_directed_edges),
        "truth_undirected_pair_count": len(truth_undirected_pairs),
        "shd": int(shd),
        "adjacency_precision": round(adjacency_precision, 4),
        "adjacency_recall": round(adjacency_recall, 4),
        "adjacency_f1": round(adjacency_f1, 4),
        "directed_precision": round(directed_precision, 4),
        "directed_recall": round(directed_recall, 4),
        "directed_f1": round(directed_f1, 4),
        "adjacency_true_positives": adjacency_tp,
        "adjacency_false_positives": adjacency_fp,
        "adjacency_false_negatives": adjacency_fn,
        "adjacency_true_negatives": adjacency_tn,
        "directed_true_positives": directed_tp,
        "directed_false_positives": directed_fp,
        "directed_false_negatives": directed_fn,
        "undirected_true_positives": undirected_tp,
        "undirected_false_positives": undirected_fp,
        "undirected_false_negatives": undirected_fn,
        "orientation_accuracy_on_recovered_edges": round(orientation_accuracy_on_recovered_edges, 4),
    }
