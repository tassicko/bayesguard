"""V2 severity TANs. Each component uses one summary per physical channel."""
from dataclasses import dataclass
from itertools import combinations
from math import fsum, isfinite

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import mutual_info_score

from .decision_agent import Costs, decide
from .exploration import CODES
from .feature_extraction import transform
from .refinement import BINS, CHANNELS, TARGETS, select_columns


@dataclass
class SeverityTree:
    codes: tuple
    columns: tuple
    cuts: dict
    parents: dict
    tables: dict
    prior: np.ndarray
    joint: np.ndarray

    def encode(self, row):
        """Encode a continuous feature row. Missing columns or NaNs are unobserved."""
        evidence = {}
        for i, col in enumerate(self.columns):
            value = row.get(col)
            if pd.isna(value):
                continue
            if not np.isfinite(value):
                raise ValueError(f"Nonfinite reading: {col}")
            evidence[i] = int(np.searchsorted(self.cuts[col], value))
        return evidence

    def mass(self, evidence):
        index = tuple(evidence.get(i, slice(None)) for i in range(len(CHANNELS)))
        return self.joint[(slice(None), *index)].reshape(len(self.codes), -1).sum(axis=1)

    def posterior(self, row):
        mass = self.mass(self.encode(row))
        return dict(zip(self.codes, (mass / mass.sum()).tolist(), strict=True))

    def sample(self, row, samples=10000, seed=42):
        """Likelihood weighting in breadth-first order, sampling unobserved bins."""
        if type(samples) is not int or samples < 1:
            raise ValueError("Expected a positive integer sample count")
        rng = np.random.default_rng(seed)
        evidence = self.encode(row)
        state = rng.choice(len(self.codes), size=samples, p=self.prior)
        draws, weights = {}, np.ones(samples)
        for i, table in self.tables.items():
            p = table[state, draws[self.parents[i]] if i in self.parents else 0]
            if i in evidence:
                draws[i] = evidence[i]
                weights *= p[:, evidence[i]]
            else:
                cdf = p.cumsum(axis=1)[:, :-1]
                draws[i] = (rng.random((samples, 1)) >= cdf).sum(axis=1)
        weights /= weights.sum()
        probs = np.bincount(state, weights=weights, minlength=len(self.codes))
        return dict(zip(self.codes, probs.tolist(), strict=True)), 1 / (weights @ weights)


def fit_tree(x, y, codes, cuts):
    """Fit a class-conditioned tree and materialize its small joint table."""
    if not set(y) <= set(codes):
        raise ValueError("Unknown severity state")
    cols = tuple(select_columns(x, y))
    data = x[list(cols)].to_numpy()
    blocks = [data[y == code] for code in codes]
    graph = nx.Graph()
    for a, b in combinations(range(len(cols)), 2):
        info = sum(len(z) * mutual_info_score(z[:, a], z[:, b])
                   for z in blocks if len(z)) / len(y)
        graph.add_edge(a, b, weight=info)
    parents = dict(nx.bfs_predecessors(nx.maximum_spanning_tree(graph), 0))
    prior = (np.array(list(map(len, blocks))) + 1) / (len(y) + len(codes))
    sizes = [len(cuts[c]) + 1 for c in cols]
    grid = np.indices(sizes)
    joint = np.broadcast_to(prior[:, None, None, None, None], (len(codes), *sizes)).copy()
    tables = {}
    for i in [0, *parents]:
        parent = parents.get(i)
        counts = np.ones((len(codes), sizes[parent] if parent is not None else 1, sizes[i]))
        for k, z in enumerate(blocks):
            np.add.at(counts[k], (z[:, parent] if parent is not None else 0, z[:, i]), 1)
        table = counts / counts.sum(axis=-1, keepdims=True)
        tables[i] = table
        joint *= table[:, grid[parent] if parent is not None else 0, grid[i]]
    if not np.allclose(joint.sum(axis=(1, 2, 3, 4)), prior):
        raise ArithmeticError("Invalid severity distribution")
    return SeverityTree(codes, cols, {c: cuts[c] for c in cols}, parents, tables, prior, joint)


def fit(x, labels):
    if x.empty or not x.index.is_unique or not x.index.equals(labels.index):
        raise ValueError("Expected aligned training cycles")
    if not np.isfinite(x.to_numpy()).all():
        raise ValueError("Training requires complete signals")
    q = x.quantile(np.arange(1, BINS) / BINS)
    cuts = {c: sorted(set(q[c][q[c] < x[c].max()])) for c in x}
    bins = transform(x, cuts).astype(int)
    return {t: fit_tree(bins, labels[t].to_numpy(), tuple(sorted(CODES[t])), cuts)
            for t in TARGETS}


def recommend(trees, row, costs=Costs()):
    return {t: decide(t, tree.posterior(row), costs) for t, tree in trees.items()}


def rank_sensors(trees, row, costs=Costs(), fees=None):
    """Sum component-specific expected savings. Charge once per physical channel."""
    fees = {} if fees is None else fees
    if any(c not in CHANNELS or not isfinite(v) or v < 0 for c, v in fees.items()):
        raise ValueError("Invalid acquisition fee")
    gains = {}
    for t, tree in trees.items():
        obs = tree.encode(row)
        current = decide(t, tree.posterior(row), costs).cost
        total = tree.mass(obs).sum()
        for i, channel in enumerate(CHANNELS):
            if i in obs:
                continue
            risks = []
            for code in range(tree.joint.shape[i + 1]):
                mass = tree.mass({**obs, i: code})
                dist = dict(zip(tree.codes, mass / mass.sum(), strict=True))
                risks.append(mass.sum() / total * decide(t, dist, costs).cost)
            gain = current - fsum(risks)
            if gain < -1e-8:
                raise ArithmeticError("Negative information value")
            gains[channel] = gains.get(channel, 0.) + (gain if gain > 1e-8 else 0.)
    net = {c: v - fees.get(c, 0.) for c, v in gains.items()}
    return sorted(net.items(), key=lambda pair: (-pair[1], pair[0]))


def fit_development():
    """Fit on development cycles only for simulation after grouped evaluation."""
    from .refinement import candidates, development
    labels, _ = development()
    x = candidates(labels.index)
    return fit(x, labels), x


def analyze(trees, row, missing=(), costs=Costs(), fees=None):
    """Mask all summaries from unavailable channels before inference."""
    if not set(missing) <= set(CHANNELS):
        raise ValueError("Unknown channel")
    visible = {c: v for c, v in row.items() if c.split("_")[0] not in missing}
    posteriors = {t: tree.posterior(visible) for t, tree in trees.items()}
    actions = {t: decide(t, dist, costs) for t, dist in posteriors.items()}
    ranked = rank_sensors(trees, visible, costs, fees)
    return {"severity": posteriors, "decisions": actions, "net_values": ranked,
            "next_sensor": ranked[0][0] if ranked and ranked[0][1] > 1e-8 else None}


if __name__ == "__main__":
    from argparse import ArgumentParser
    parser = ArgumentParser(description="V2 development-cycle simulation only")
    parser.add_argument("--cycle", type=int, default=1)
    parser.add_argument("--missing", nargs="*", choices=CHANNELS, default=[])
    args = parser.parse_args()
    trees, features = fit_development()
    if args.cycle not in features.index:
        parser.error("Select a development cycle from data/splits.csv")
    report = analyze(trees, features.loc[args.cycle], args.missing)
    print("In-sample demonstration. Costs use simulated units.")
    for component, choice in report["decisions"].items():
        print(component, report["severity"][component], choice.action, round(choice.cost, 2))
    print("Expected net savings:", report["net_values"])
    print("Next channel:", report["next_sensor"])
