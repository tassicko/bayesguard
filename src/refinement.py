"""Development-only grouped comparison. Never overwrite V1 parameters."""
from itertools import combinations

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import mutual_info_score
from sklearn.model_selection import GroupKFold
from sklearn.naive_bayes import CategoricalNB
from sklearn.tree import DecisionTreeClassifier

from .bayesian_network import PARENTS, build_network
from .evaluation import OUT, scores
from .exact_inference import HEALTHY, fault_probabilities
from .feature_extraction import summarize, transform
from .parameters import estimate
from .preprocessing import RAW, RATES, TARGETS, load_profile, _read
from .splits import MANIFEST

CHANNELS = ("TS4", "FS1", "PS1", "PS2")
BINS = 6


def development():
    manifest = pd.read_csv(MANIFEST, index_col="cycle_id")
    dev = manifest[manifest.split.isin(["train", "validation"])]
    labels = load_profile().loc[dev.index, TARGETS]
    if not dev.index.is_unique or dev.group_id.isna().any():
        raise ValueError("Invalid development IDs")
    groups = labels.join(dev.group_id).groupby(TARGETS).group_id.nunique()
    if groups.max() != 1:
        raise ValueError("Condition combination split across groups")
    return labels, dev.group_id


def candidates(ids):
    """Per-cycle only. Recompute the V1 inputs directly from the four signal files."""
    blocks = []
    for name in CHANNELS:
        hz = RATES[name]
        raw = _read(RAW / f"{name}.txt", 60 * hz).loc[ids]
        if not np.isfinite(raw.to_numpy()).all():
            raise ValueError("Expected complete development signals")
        blocks.append(summarize(name, raw))
        seconds = raw.to_numpy().reshape(len(ids), 60, hz).mean(axis=2)
        blocks.append(pd.DataFrame(seconds, index=ids,
                                   columns=[f"{name}_sec{i:02d}" for i in range(60)]))
    x = pd.concat(blocks, axis=1)
    saved = pd.read_csv(RAW.parent / "processed/features.csv", index_col=0)
    np.testing.assert_allclose(x[list(PARENTS)], saved.loc[ids, list(PARENTS)], atol=1e-10)
    return x


def discretize(train, hold, bins):
    cuts = train.quantile(np.arange(1, bins) / bins)
    edges = {c: sorted(set(cuts[c][cuts[c] < train[c].max()])) for c in train}
    return transform(train, edges).astype(int), transform(hold, edges).astype(int)


def v1(train, hold, labels):
    a, b = discretize(train[list(PARENTS)], hold[list(PARENTS)], 3)
    model = build_network()
    frame = labels.join(a)
    for node in model.nodes:
        model.add_cpds(estimate(frame, node)[0])
    model.check_model()
    for name, cols in [("V1", list(PARENTS)), ("No TS4", list(PARENTS)[1:]),
                       ("TS4 only", ["TS4_mean"])]:
        unique = {r: fault_probabilities(model, dict(zip(cols, r)))
                  for r in set(map(tuple, b[cols].to_numpy()))}
        yield name, pd.DataFrame([unique[tuple(r)] for r in b[cols].to_numpy()],
                                 index=b.index)


def select_columns(train, y):
    """Choose one summary per channel using training-only mutual information."""
    return [max((c for c in train if c.startswith(channel + "_")),
                key=lambda c: mutual_info_score(y, train[c])) for channel in CHANNELS]


def tan(train, y, hold):
    """Tree-augmented Naive Bayes for one binary fault. Inputs are integer bins."""
    graph = nx.Graph()
    for i, j in combinations(range(train.shape[1]), 2):
        weight = sum(mask.mean() * mutual_info_score(train[mask, i], train[mask, j])
                     for mask in (y == 0, y == 1))
        graph.add_edge(i, j, weight=weight)
    tree = nx.maximum_spanning_tree(graph)
    parents = dict(nx.bfs_predecessors(tree, 0))
    # Directed edges describe a factorization, not physical causation.
    joint = []
    for label in (0, 1):
        rows = train[y == label]
        prob = np.full(len(hold), (len(rows) + 1) / (len(y) + 2))
        for i in graph:
            parent = parents.get(i)
            counts = np.ones((BINS if parent is not None else 1, BINS))
            np.add.at(counts, (rows[:, parent] if parent is not None else 0, rows[:, i]), 1)
            table = counts / counts.sum(axis=1, keepdims=True)
            prob *= table[hold[:, parent] if parent is not None else 0, hold[:, i]]
        joint.append(prob)
    return joint[1] / (joint[0] + joint[1]), parents


def exclude_neighbors(ids, i, j, gap):
    """Exclude training cycles within gap original row positions of a held cycle."""
    distance = np.abs(ids[i, None] - ids[j])
    return i[distance.min(axis=1) > gap]


def compare(gap=0):
    labels, groups = development()
    x = candidates(labels.index)
    predictions, selections = [], []
    folds = GroupKFold(n_splits=5).split(x, groups=groups)
    for fold, (i, j) in enumerate(folds, 1):
        i = exclude_neighbors(x.index.to_numpy(), i, j, gap)
        train, hold = x.iloc[i], x.iloc[j]
        if set(groups.iloc[i]) & set(groups.iloc[j]):
            raise ValueError("Group overlap")
        base = dict(v1(train, hold, labels.iloc[i]))
        a, b = discretize(train, hold, BINS)
        for target in TARGETS:
            truth = labels[target].ne(HEALTHY[target]).astype(int).to_numpy()
            y = truth[i]
            if len(np.unique(y)) != 2 or len(np.unique(truth[j])) != 2:
                raise ValueError("Missing binary class")
            probs = {name: frame[target].to_numpy() for name, frame in base.items()}
            # Audit only. Never use cycle IDs in diagnostic models.
            nearest = np.abs(hold.index.to_numpy()[:, None] - train.index.to_numpy()).argmin(1)
            probs["ID control"] = y[nearest]
            chosen = select_columns(a, y)
            u, v = a[chosen].to_numpy(), b[chosen].to_numpy()
            probs["V2 TAN"], parents = tan(u, y, v)
            probs["TAN fixed"], _ = tan(a[list(PARENTS)].to_numpy(), y,
                                         b[list(PARENTS)].to_numpy())
            selections.append(dict(fold=fold, component=target, **dict(zip(CHANNELS, chosen)),
                                   edges=" ".join(f"{CHANNELS[p]}->{CHANNELS[k]}"
                                                  for k, p in parents.items())))
            for name, clf in [
                ("Naive Bayes", CategoricalNB(min_categories=BINS)),
                ("Decision Tree", DecisionTreeClassifier(min_samples_leaf=10, random_state=42)),
                ("Random Forest", RandomForestClassifier(n_estimators=100, min_samples_leaf=5,
                                                         random_state=42)),
            ]:
                probs[name] = clf.fit(u, y).predict_proba(v)[:, 1]
            predictions.append(pd.DataFrame(dict(cycle_id=hold.index, fold=fold,
                component=target, actual=truth[j], **probs)))
    return pd.concat(predictions, ignore_index=True), pd.DataFrame(selections)


def summarize_results(predictions):
    records = []
    for (fold, target), frame in predictions.groupby(["fold", "component"]):
        for model in frame.columns.drop(["cycle_id", "fold", "component", "actual"]):
            records.append(dict(fold=fold, component=target, model=model,
                                **scores(frame.actual, frame[model], np.ones(len(frame)))))
    return pd.DataFrame(records)


if __name__ == "__main__":
    from argparse import ArgumentParser
    parser = ArgumentParser()
    parser.add_argument("--gap", type=int, choices=[0, 10], default=0)
    gap = parser.parse_args().gap
    suffix = "_gap10" if gap else ""
    predictions, features = compare(gap)
    results = summarize_results(predictions)
    OUT.mkdir(exist_ok=True, parents=True)
    predictions.to_csv(OUT / f"development_predictions{suffix}.csv", index=False)
    features.to_csv(OUT / f"selected_features{suffix}.csv", index=False)
    results.to_csv(OUT / f"grouped_cv{suffix}.csv", index=False)
    macro = results.groupby(["model", "fold"])[["f1", "brier", "ece"]].mean()
    print(macro.groupby("model").mean().assign(sd=macro.f1.groupby("model").std()).round(4))
    print(results.pivot_table(index="model", columns="component", values="f1").round(4))
