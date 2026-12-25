"""Paired comparison over identical folds and physical sensor outages."""
from itertools import product

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from .bayesian_network import PARENTS, build_network
from .decision_agent import ACTIONS, state_costs
from .evaluation import OUT, RATES, scores
from .exact_inference import HEALTHY, posterior
from .parameters import estimate
from .refinement import CHANNELS, TARGETS, candidates, development, discretize, exclude_neighbors
from .severity import fit


def assessment(prob, actual, codes, healthy, losses, weights):
    action = (prob @ losses).argmin(axis=1)
    fault = 1 - prob[:, codes.index(healthy)]
    return dict(**scores(actual != codes.index(healthy), fault, weights),
                severity_accuracy=np.average(prob.argmax(axis=1) == actual, weights=weights),
                cost=np.average(losses[actual, action], weights=weights))


def fold_results(train, hold, y, truth):
    trees = fit(train, y)
    cols = list(PARENTS)
    if tuple(c.split("_")[0] for c in cols) != CHANNELS:
        raise ValueError("Inconsistent sensor order")
    a, b = discretize(train[cols], hold[cols], 3)
    model = build_network()
    frame = y.join(a)
    for node in model.nodes:
        model.add_cpds(estimate(frame, node)[0])
    model.check_model()
    cache = {}
    masks = list(product([False, True], repeat=4))
    for t, tree in trees.items():
        codes = tree.codes
        actual = np.tile([codes.index(v) for v in truth[t]], len(masks))
        losses = np.array([[state_costs(t, c)[a] for a in ACTIONS] for c in codes])
        encoded = [tree.encode(row) for row in hold[list(tree.columns)].to_dict("records")]
        predictions = {"V1": [], "V2 severity": []}
        for mask in masks:
            patterns = [tuple((cols[k], z) for k, z in enumerate(r) if not mask[k])
                        for r in b.to_numpy()]
            for pattern in set(patterns) - cache.keys():
                cache[pattern] = posterior(model, dict(pattern))
            predictions["V1"].append([[cache[p][t][c] for c in codes] for p in patterns])
            mass = np.array([tree.mass({i: v for i, v in row.items() if not mask[i]})
                             for row in encoded])
            predictions["V2 severity"].append(mass / mass.sum(axis=1, keepdims=True))
        for name, parts in predictions.items():
            prob = np.vstack(parts)
            for rate in RATES:
                weights = np.repeat([rate**sum(m) * (1-rate)**(4-sum(m)) for m in masks],
                                    len(hold))
                yield dict(model=name, component=t, dropout=rate,
                           **assessment(prob, actual, codes, HEALTHY[t], losses, weights))


def compare(x, labels, groups, gap=0):
    rows = []
    for fold, (i, j) in enumerate(GroupKFold(5).split(x, groups=groups), 1):
        i = exclude_neighbors(x.index.to_numpy(), i, j, gap)
        if set(groups.iloc[i]) & set(groups.iloc[j]):
            raise ValueError("Group overlap")
        rows.extend(dict(fold=fold, gap=gap, **r) for r in
                    fold_results(x.iloc[i], x.iloc[j], labels.iloc[i], labels.iloc[j]))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    labels, groups = development()
    x = candidates(labels.index)
    OUT.mkdir(exist_ok=True, parents=True)
    results = pd.concat([compare(x, labels, groups, gap) for gap in (0, 10)])
    results.to_csv(OUT / "severity_cv.csv", index=False)
    print(results.groupby(["gap", "dropout", "model"]).agg(
        f1=("f1", "mean"), brier=("brier", "mean"), ece=("ece", "mean"),
        accuracy=("severity_accuracy", "mean"), cycle_cost=("cost", lambda c: 4*c.mean())))
