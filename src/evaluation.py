"""Evaluate binary fault detection and simulated maintenance on reserved groups."""
from itertools import product

import numpy as np
import pandas as pd

from .bayesian_network import PARENTS
from .decision_agent import decide, state_costs
from .exact_inference import HEALTHY, posterior
from .parameters import fit_network
from .preprocessing import RAW, TARGETS, load_profile
from .splits import MANIFEST

SENSORS = tuple(PARENTS)
REDUCED = tuple(s for s in SENSORS if s != "PS2_std")
RATES = (0, .1, .3, .5)
OUT = RAW.parents[1] / "results" / "metrics"


def partition(name):
    if name not in ("validation", "test"):
        raise ValueError("Expected validation or test")
    manifest = pd.read_csv(MANIFEST, index_col="cycle_id")
    ids = manifest.index[manifest.split == name]
    x = pd.read_csv(RAW.parent / "processed/states.csv", index_col=0).loc[ids, list(SENSORS)]
    if x.isna().any().any() or not x.index.is_unique:
        raise ValueError("Expected complete, unique source cycles before masking")
    return x, load_profile().loc[ids, TARGETS]


def masks(sensors, rate):
    if not 0 <= rate <= 1:
        raise ValueError("Missing probability outside [0, 1]")
    for missing in product((False, True), repeat=len(sensors)):
        k = sum(missing)
        weight = rate ** k * (1 - rate) ** (len(sensors) - k)
        if weight:
            yield tuple(s for s, drop in zip(sensors, missing) if not drop), weight


def scores(y, p, w):
    y, p, w = map(np.asarray, (y, p, w))
    w = w / w.sum()
    predicted = p >= .5
    tp = w[predicted & (y == 1)].sum()
    precision = tp / w[predicted].sum() if predicted.any() else 0.
    recall = tp / w[y == 1].sum() if y.any() else 0.
    f1 = 2 * tp / (w[predicted].sum() + w[y == 1].sum()) if tp else 0.
    bins = np.minimum((10 * p).astype(int), 9)
    ece = np.abs(np.bincount(bins, weights=w * (p - y))).sum()
    return dict(precision=precision, recall=recall, f1=f1,
                brier=w @ ((p - y) ** 2), ece=ece, prevalence=w @ y)


def evaluate(model, split, sensors, rates):
    x, labels = partition(split)
    cache = {}
    metrics, costs = [], []
    for rate in rates:
        rows = {t: [] for t in TARGETS}
        totals = np.zeros(3)
        for keep, weight in masks(sensors, rate):
            for idx, values in zip(x.index, x[list(keep)].to_numpy()):
                evidence = tuple(zip(keep, values))
                if evidence not in cache:
                    dist = posterior(model, dict(evidence))
                    cache[evidence] = {
                        t: (1 - dist[t][HEALTHY[t]], decide(t, dist[t]).action)
                        for t in TARGETS}
                for t, (p, action) in cache[evidence].items():
                    code = labels.at[idx, t]
                    rows[t].append((code != HEALTHY[t], p, weight))
                    loss = state_costs(t, code)
                    rule = "inspect" if p >= .5 else "continue"
                    totals += weight * np.array([loss[action], loss[rule], loss["inspect"]])
        for t, observations in rows.items():
            metrics.append(dict(missing=rate, component=t, **scores(*zip(*observations))))
        costs.append(dict(missing=rate, **dict(zip(
            ("agent", "threshold", "inspect_all"), totals / len(x)))))
    return pd.DataFrame(metrics), pd.DataFrame(costs)


def validate(model):
    results = []
    for name, sensors in [("full", SENSORS), ("without_PS2", REDUCED)]:
        metrics, _ = evaluate(model, "validation", sensors, [0])
        results.append(metrics.assign(network=name))
    return pd.concat(results, ignore_index=True)


def run():
    model, _ = fit_network()
    validation = validate(model)
    metrics, costs = evaluate(model, "test", SENSORS, RATES)
    OUT.mkdir(exist_ok=True, parents=True)
    for name, frame in [("validation", validation), ("diagnosis", metrics),
                        ("maintenance", costs)]:
        frame.to_csv(OUT / f"{name}.csv", index=False)
    return validation, metrics, costs


if __name__ == "__main__":
    validation, metrics, costs = run()
    print(validation.groupby("network")[["brier", "ece"]].mean())
    print(metrics.round(4).to_string(index=False))
    print(metrics.groupby("missing")[["precision", "recall", "f1", "brier", "ece"]].mean())
    print(costs.round(2))
