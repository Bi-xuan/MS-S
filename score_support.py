"""Score directed supports using Jaccard distance to the true equivalent class.

Supports contain zero-based directed edges. Distances exclude self-loops and
include edges below the diagonal. EC scoring uses Graph_equivalent_class,
including isolated vertices and filtering by stationary VAR(1) dimension where available.
"""

from __future__ import annotations

from functools import lru_cache

from graph_equivalent_class import list_equivalent_graphs
from maximal_class_graph import graph_to_maximal_class, list_graphs_in_maximal_class


def _edges(support) -> frozenset[tuple[int, int]]:
    return frozenset((i, j) for i, j in support if i != j)


def jaccard_distance(left, right) -> float:
    """Return (FP + FN) / (TP + FP + FN), with d(empty, empty) = 0."""

    return _edge_distance(_edges(left), _edges(right))


def _edge_distance(left, right) -> float:
    union = left | right
    return len(left ^ right) / len(union) if union else 0.0


@lru_cache(maxsize=512)
def _maximal_class(edges: frozenset, n: int) -> frozenset:
    return frozenset(graph_to_maximal_class(edges, nodes=tuple(range(n))))


@lru_cache(maxsize=128)
def _class_members(family: frozenset) -> tuple[frozenset, ...]:
    return tuple(_member_edges(list_graphs_in_maximal_class(family)))


def _member_edges(graphs):
    # The package encodes non-loop directed edges in row-major order.
    edge_order = tuple((i, j) for i in graphs.nodes for j in graphs.nodes if i != j)
    for mask in graphs.masks:
        yield frozenset(edge for bit, edge in enumerate(edge_order) if mask & (1 << bit))


@lru_cache(maxsize=128)
def _equivalent_supports(truth: frozenset, n: int) -> frozenset[frozenset]:
    graphs = list_equivalent_graphs(truth, nodes=range(n), as_iterator=True)
    return frozenset(_member_edges(graphs))


def same_maximal_class(left, right, n: int) -> bool:
    """Test whether both supports have the same maximal-class family."""

    return _maximal_class(_edges(left), n) == _maximal_class(_edges(right), n)


def distance_to_maximal_class(support, family) -> float:
    """Jaccard distance to the nearest support with the given maximal-class family."""

    support = _edges(support)
    family = frozenset(frozenset(group) for group in family)
    return min(jaccard_distance(support, member) for member in _class_members(family))


def maximal_class_distance(left_family, right_family) -> float:
    """Distance between the two nearest members of two maximal-class families."""

    left = frozenset(frozenset(group) for group in left_family)
    right = frozenset(frozenset(group) for group in right_family)
    if left == right:
        return 0.0
    return min(
        jaccard_distance(first, second)
        for first in _class_members(left)
        for second in _class_members(right)
    )


def score_support(selected, truth, n: int) -> float:
    """Return 1 - min Jaccard distance to a member of truth's EC.

    The score lies in [0, 1] and equals 1 for every support in the true EC.
    """

    selected, truth = _edges(selected), _edges(truth)
    nodes = range(n)
    if any(i not in nodes or j not in nodes for i, j in selected):
        raise ValueError("Selected support edges must use vertices in range(n).")
    members = _equivalent_supports(truth, n)
    if selected in members:
        return 1.0
    return 1.0 - min(_edge_distance(selected, member) for member in members)
