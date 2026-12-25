"""Fit discrete priors and sensor likelihoods from the fixed training partition."""
from itertools import product

import numpy as np
import pandas as pd
from pgmpy.factors.discrete import TabularCPD

from .bayesian_network import PARENTS, build_network, training_data
from .exploration import CODES
from .preprocessing import RAW, TARGETS

STATES = {node: sorted(CODES[node]) for node in TARGETS}
STATES.update({node: [0, 1, 2] for node in PARENTS})


def estimate(frame, node, alpha=1.0):
    """Return a pgmpy table and observed counts in the same column order."""
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("Smoothing must be finite and positive")
    parents = list(PARENTS.get(node, ()))
    names = {key: STATES[key] for key in [node, *parents]}
    for key, codes in names.items():
        if not frame[key].dropna().isin(codes).all():
            raise ValueError(f"Unknown state for {key}")
    if frame[parents].isna().any().any() or (not parents and frame[node].isna().any()):
        raise ValueError("Component labels must be complete")
    # pgmpy varies the last parent fastest. Preserve empty configurations.
    counts = frame.groupby([node, *parents]).size()
    combinations = list(product(*(names[p] for p in parents)))
    matrix = np.array([
        [counts.get((state, *cfg) if parents else state, 0) for cfg in combinations]
        for state in names[node]
    ])
    support = matrix.sum(axis=0)
    probabilities = (matrix + alpha) / (support + alpha * len(matrix))
    if not np.all(probabilities > 0) or not np.allclose(probabilities.sum(axis=0), 1):
        raise ValueError(f"Invalid probabilities for {node}")
    table = TabularCPD(node, len(matrix), probabilities, evidence=parents,
                       evidence_card=[len(names[p]) for p in parents],
                       state_names=names)
    return table, support


def fit_network(alpha=1.0):
    frame = training_data()
    if frame.empty:
        raise ValueError("Empty training partition")
    model = build_network()
    records = []
    for node in model.nodes:
        table, support = estimate(frame, node, alpha)
        model.add_cpds(table)
        parents = PARENTS.get(node, ())
        for col, cfg in enumerate(product(*(STATES[p] for p in parents))):
            for state, prob in zip(STATES[node], table.get_values()[:, col]):
                records.append(dict(node=node, state=state, support=support[col],
                                    probability=prob, **dict(zip(parents, cfg))))
    model.check_model()
    return model, pd.DataFrame(records)


if __name__ == "__main__":
    network, report = fit_network()
    output = RAW.parents[1] / "models"
    output.mkdir(exist_ok=True)
    report.to_csv(output / "probabilities.csv", index=False)
    print(report.loc[report.node.isin(TARGETS), ["node", "state", "probability"]])
    print("Unseen parent combinations")
    print(report.loc[report.support.eq(0), ["node", *TARGETS]].drop_duplicates())
