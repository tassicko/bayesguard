"""BayesGuard graph and training-only dependence diagnostics."""
from itertools import combinations
from math import prod

import networkx as nx
import pandas as pd
from pgmpy.models import DiscreteBayesianNetwork
from sklearn.metrics import mutual_info_score

from .preprocessing import RAW, TARGETS, load_profile
from .splits import MANIFEST

PARENTS = {
    "TS4_mean": ("cooler",),
    "FS1_mean": ("cooler", "pump", "valve"),
    "PS1_mean": ("cooler", "pump", "accumulator"),
    "PS2_std": ("cooler", "valve", "accumulator"),
}


def build_network():
    """Return the unparameterized DAG. Probability fitting is a separate step."""
    graph = DiscreteBayesianNetwork()
    graph.add_nodes_from(TARGETS)
    for feature, parents in PARENTS.items():
        graph.add_edges_from((parent, feature) for parent in parents)
    if not nx.is_directed_acyclic_graph(graph):
        raise ValueError("Cycle in diagnosis graph")
    return graph


def training_data():
    split = pd.read_csv(MANIFEST, index_col="cycle_id")["split"]
    ids = split.index[split.eq("train")]
    states = pd.read_csv(RAW.parent / "processed" / "states.csv", index_col=0)
    if not (ids.is_unique and states.index.is_unique and len(ids)):
        raise ValueError("Expected unique cycles and nonempty training data")
    return load_profile().loc[ids, TARGETS].join(states.loc[ids, list(PARENTS)])


def information(frame, left, right, given=()):
    """Empirical conditional mutual information in nats, using complete rows."""
    rows = frame[[left, right, *given]].dropna()
    if rows.empty:
        raise ValueError("No complete rows")
    groups = rows.groupby(list(given)) if given else [(None, rows)]
    return sum(len(g) * mutual_info_score(g[left], g[right])
               for _, g in groups) / len(rows)


def audit(frame):
    for feature, parents in PARENTS.items():
        possible = prod(frame[p].nunique() for p in parents)
        observed = frame.dropna(subset=[feature]).groupby(list(parents)).ngroups
        print(feature, "observed parent configurations", observed, "/", possible)
        for target in TARGETS:
            given = tuple(p for p in parents if p != target)
            print(target, round(information(frame, feature, target, given), 4))
    for nodes, given in [(TARGETS, ()), (PARENTS, TARGETS)]:
        for a, b in combinations(nodes, 2):
            print(a, b, round(information(frame, a, b, given), 4))


if __name__ == "__main__":
    print(build_network())
    audit(training_data())
