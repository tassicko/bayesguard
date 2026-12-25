import networkx as nx
import pandas as pd
import pytest

from src.bayesian_network import PARENTS, TARGETS, build_network, information


def test_structure():
    graph = build_network()
    assert nx.is_directed_acyclic_graph(graph)
    assert set(graph) == set(TARGETS) | set(PARENTS)
    assert graph.number_of_edges() == 10
    for target in TARGETS:
        assert graph.in_degree(target) == 0 < graph.out_degree(target)
    for sensor, parents in PARENTS.items():
        assert set(graph.predecessors(sensor)) == set(parents)
        assert graph.out_degree(sensor) == 0


def test_graph_independences():
    graph = build_network()
    assert not graph.is_dconnected("pump", "valve")
    assert graph.is_dconnected("pump", "valve", observed=["FS1_mean"])
    assert not graph.is_dconnected("PS1_mean", "PS2_std", observed=TARGETS)
    assert not graph.is_dconnected("TS4_mean", "pump", observed=["cooler"])


def test_common_cause():
    frame = pd.DataFrame({"x": [0, 0, 1, 1], "y": [0, 0, 1, 1], "z": [1, 1, 0, 0]})
    assert information(frame, "x", "y") > 0.6
    assert information(frame, "x", "y", ["z"]) == pytest.approx(0)
