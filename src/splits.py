"""Reserve entire component combinations before fitting any transformations."""
from pathlib import Path

import numpy as np
import pandas as pd

from .preprocessing import TARGETS, load_profile

PARTS = ("train", "validation", "test")
RATIOS = np.array([0.70, 0.15, 0.15])
MANIFEST = Path(__file__).resolve().parents[1] / "data" / "splits.csv"


def assign(profile, seed=42, trials=40000):
    labels = profile[TARGETS]
    if not labels.index.is_unique or labels.isna().any().any():
        raise ValueError("Unique cycle IDs and complete labels required")
    groups = labels.groupby(TARGETS, sort=True).ngroup()
    indicators = pd.get_dummies(labels, columns=TARGETS, dtype=int)
    indicators["cycles"] = 1
    counts = indicators.groupby(groups).sum().to_numpy()
    totals = counts.sum(axis=0)
    rng = np.random.default_rng(seed)
    best, chosen = np.inf, None
    for _ in range(trials):
        allocation = np.searchsorted(RATIOS.cumsum(), rng.random(len(counts)))
        sizes = np.array([counts[allocation == i].sum(axis=0) for i in range(3)])
        if (sizes == 0).any():
            continue
        error = sizes / totals - RATIOS[:, None]
        score = np.mean(error[:, :-1] ** 2) + np.mean(error[:, -1] ** 2)
        if score < best:
            best, chosen = score, allocation
    if chosen is None:
        raise ValueError("No split covering all classes found")
    # Refine the best candidate by moving one whole group at a time.
    weights = np.ones(len(totals))
    weights[-1] = len(totals) - 1
    while True:
        sizes = np.array([counts[chosen == i].sum(axis=0) for i in range(3)])
        changes = np.eye(3)[None, :, :] - np.eye(3)[chosen, None, :]
        options = sizes + changes[..., None] * counts[:, None, None, :]
        scores = (((options / totals - RATIOS[:, None]) ** 2) * weights).sum(axis=(2, 3))
        scores[(options == 0).any(axis=(2, 3))] = np.inf
        group, dest = np.unravel_index(scores.argmin(), scores.shape)
        if scores[group, dest] >= scores[group, chosen[group]] - 1e-12:
            break
        chosen[group] = dest
    return pd.DataFrame({"group_id": groups + 1,
                         "split": np.array(PARTS)[chosen[groups.to_numpy()]]},
                        index=profile.index)


if __name__ == "__main__":
    profile = load_profile()
    manifest = assign(profile)
    manifest.to_csv(MANIFEST, lineterminator="\n")
    print(manifest.groupby("split").group_id.agg(["size", "nunique"]))
    for target in TARGETS:
        print(pd.crosstab(profile[target], manifest.split))
