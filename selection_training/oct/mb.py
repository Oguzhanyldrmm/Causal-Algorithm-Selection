from __future__ import annotations

from typing import Iterable, List, Sequence

import numpy as np


VALID_GRAPH_TYPES = {"dag", "cpdag", "pdag", "pag", "skeleton"}


def _is_connected(adj: np.ndarray, i: int, j: int) -> bool:
    return bool(adj[i, j] != 0 or adj[j, i] != 0)


def _arrow_at(adj: np.ndarray, endpoint_node: int, other_node: int, graph_type: str) -> bool:
    if not _is_connected(adj, endpoint_node, other_node):
        return False
    if graph_type == "dag":
        return bool(adj[other_node, endpoint_node] > 0)
    if graph_type in ("cpdag", "pdag", "pag"):
        return bool(adj[other_node, endpoint_node] == 1)
    return False


def _neighbors(adj: np.ndarray, idx: int) -> List[int]:
    return [i for i in range(adj.shape[0]) if i != idx and _is_connected(adj, idx, i)]


def _parents_of_dag(adj: np.ndarray, idx: int) -> List[int]:
    return [i for i in range(adj.shape[0]) if i != idx and adj[i, idx] > 0]


def _children_of_dag(adj: np.ndarray, idx: int) -> List[int]:
    return [i for i in range(adj.shape[0]) if i != idx and adj[idx, i] > 0]


def markov_blanket(
    adj: np.ndarray,
    nodes: Sequence[str],
    target: str,
    graph_type: str,
) -> List[str]:
    gt = graph_type.lower()
    if gt not in VALID_GRAPH_TYPES:
        raise ValueError(f"Unsupported graph_type={graph_type!r}")
    if target not in nodes:
        raise ValueError(f"target={target!r} not in nodes")
    adj = np.asarray(adj)
    if adj.shape[0] != adj.shape[1] or adj.shape[0] != len(nodes):
        raise ValueError(f"adj shape {adj.shape} incompatible with {len(nodes)} nodes")

    idx = nodes.index(target)
    if gt == "dag":
        parents = set(_parents_of_dag(adj, idx))
        children = set(_children_of_dag(adj, idx))
        spouses: set[int] = set()
        for child in children:
            for parent in _parents_of_dag(adj, child):
                if parent != idx:
                    spouses.add(parent)
        return [nodes[i] for i in sorted(parents | children | spouses)]

    if gt == "skeleton":
        return [nodes[i] for i in _neighbors(adj, idx)]

    neighbors = _neighbors(adj, idx)
    mb: set[int] = set(neighbors)
    possible_children: List[int] = []
    for j in neighbors:
        if _arrow_at(adj, endpoint_node=j, other_node=idx, graph_type=gt):
            possible_children.append(j)
            continue
        endpoint_at_j = adj[idx, j]
        if endpoint_at_j in (-1, 2):
            possible_children.append(j)

    for child in possible_children:
        for i in range(adj.shape[0]):
            if i in {idx, child} or not _is_connected(adj, i, child):
                continue
            if _arrow_at(adj, endpoint_node=child, other_node=i, graph_type=gt):
                mb.add(i)
                continue
            endpoint_at_child = adj[i, child]
            if endpoint_at_child in (-1, 2):
                mb.add(i)

    return [nodes[i] for i in sorted(mb)]


def markov_blankets(
    adj: np.ndarray,
    nodes: Sequence[str],
    targets: Iterable[str],
    graph_type: str,
) -> dict[str, List[str]]:
    return {target: markov_blanket(adj, nodes, target, graph_type) for target in targets}
