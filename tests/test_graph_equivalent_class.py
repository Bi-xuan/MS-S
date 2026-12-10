"""Print and verify graph equivalence examples with pytest -s."""

from contextlib import nullcontext

import pytest

from graph_equivalent_class import list_equivalent_graphs
from maximal_class_graph import convert_bitmask_graphs


def _print_equivalent_class(edges, result, *, max_printed=None):
    print(f"\nInput vertices {result.nodes}, directed edges {edges}")
    count = len(result.masks)
    masks = result.masks if max_printed is None else result.masks[:max_printed]
    print(f"Equivalent class ({count:,} graphs, self-loops implicit)")
    matrices = convert_bitmask_graphs(
        masks, nodes=result.nodes, output_format="matrix", as_iterator=True
    )
    for mask, matrix in zip(masks, matrices, strict=True):
        directed_edges = tuple(
            (result.nodes[i], result.nodes[j]) for i, j in zip(*matrix.nonzero()) if i != j
        )
        print(f"  mask={mask} edges={directed_edges}")
    if len(masks) < count:
        print(f"  ... {count - len(masks):,} more graphs")


@pytest.mark.parametrize(
    "edges, expected_masks, reciprocal",
    [
        pytest.param((("A", "B"),), {1, 4, 5}, False, id="single-edge-with-isolate"),
        pytest.param((("A", "C"), ("B", "C")), {10}, False, id="collider"),
        pytest.param((("A", "B"), ("B", "A")), {1, 4, 5}, True, id="reciprocal-edge"),
    ],
)
def test_print_equivalent_classes_of_three_vertex_graphs(edges, expected_masks, reciprocal):
    nodes = ("A", "B", "C")
    warning = pytest.warns(UserWarning, match="maximal classes alone") if reciprocal else nullcontext()
    with warning:
        result = list_equivalent_graphs(edges, nodes=nodes)
    _print_equivalent_class(edges, result)

    assert result.nodes == nodes
    assert set(result.masks) == expected_masks
    assert len(result.masks) == len(expected_masks)


def test_print_dimension_filtered_equivalent_class():
    nodes = ("A", "B", "C", "D", "E")
    edges = (("A", "B"), ("B", "E"), ("C", "D"), ("D", "E"))
    result = list_equivalent_graphs(edges, nodes=nodes)
    _print_equivalent_class(edges, result)

    # The two classes have 9 configurations each, 6 without reciprocity.
    # Of the 81 combinations, 45 have reciprocal edges and 16 match dimension 10.
    assert len(set(result.masks)) == len(result.masks) == 61
    input_mask = (1 << 0) | (1 << 7) | (1 << 10) | (1 << 15)
    assert input_mask in result.masks
    # A -> E adds one edge without changing the maximal classes, raising
    # the dimension from 10 to 11.
    assert (input_mask | (1 << 3)) not in result.masks
    assert (input_mask | (1 << 4)) in result.masks  # B -> A makes A <-> B reciprocal.


def test_print_four_vertex_chain_equivalent_class():
    nodes = ("A", "B", "C", "D")
    edges = (("A", "B"), ("B", "C"), ("C", "D"))
    result = list_equivalent_graphs(edges, nodes=nodes)
    _print_equivalent_class(edges, result, max_printed=10)

    masks = set(result.masks)
    assert result.nodes == nodes
    # There are 3,120 reciprocal matches and 64 rooted trees of dimension 8.
    assert len(masks) == len(result.masks) == 3_120 + 4**3
    input_mask = (1 << 0) | (1 << 4) | (1 << 8)
    assert input_mask in masks
    assert (input_mask | (1 << 1)) not in masks  # A -> C raises the dimension.
    assert (input_mask | (1 << 3)) in masks  # B -> A makes A <-> B reciprocal.


def test_print_five_vertex_chain_equivalent_class():
    nodes = ("A", "B", "C", "D", "E")
    edges = (("A", "B"), ("B", "C"), ("C", "D"), ("D", "E"))
    # The single maximal class allows all 20 possible non-loop edges.
    result = list_equivalent_graphs(edges, nodes=nodes, max_candidates=2**20)
    _print_equivalent_class(edges, result, max_printed=10)

    assert result.nodes == nodes
    # There are 947,487 reciprocal matches and 625 rooted trees of dimension 10.
    assert len(result.masks) == 947_487 + 5**4
    input_mask = (1 << 0) | (1 << 5) | (1 << 10) | (1 << 15)
    assert input_mask in result.masks
    assert (input_mask | (1 << 1)) not in result.masks  # A -> C raises the dimension.
    assert (input_mask | (1 << 4)) in result.masks  # B -> A makes A <-> B reciprocal.
