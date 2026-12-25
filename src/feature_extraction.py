"""Extract cycle summaries and discretize using frozen training quantiles."""
import json

import numpy as np
import pandas as pd

from .preprocessing import RAW, iter_sensors
from .splits import MANIFEST, PARTS


def summarize(name, frame):
    """Omit nonfinite samples. Require two readings for spread measures."""
    x = frame.where(np.isfinite(frame))
    enough = x.count(axis=1) >= 2
    return pd.DataFrame({
        f"{name}_mean": x.mean(axis=1),
        f"{name}_std": x.std(axis=1, ddof=0).where(enough),
        f"{name}_range": (x.max(axis=1) - x.min(axis=1)).where(enough),
    })


def fit_edges(features, split):
    if (not features.index.is_unique or not split.index.is_unique
            or not features.index.equals(split.index) or split.isna().any()
            or set(split) != set(PARTS)):
        raise ValueError("Expected aligned unique cycle IDs and complete partitions")
    train = features.loc[split.eq("train")]
    edges = {}
    for name, series in train.items():
        valid = series[np.isfinite(series)]
        if valid.empty:
            raise ValueError(f"No training observations for {name}")
        cuts = valid.quantile([1 / 3, 2 / 3])
        edges[name] = sorted({float(v) for v in cuts if v < valid.max()})
    return edges


def transform(features, edges):
    """Right-closed bins numbered from zero. Unknown observations stay null."""
    if set(features) != set(edges):
        raise ValueError("Feature schema differs from fitted thresholds")
    result = {}
    for name, cuts in edges.items():
        values = features[name].to_numpy(dtype=float, na_value=np.nan)
        codes = np.searchsorted(cuts, values, side="left")
        result[name] = pd.Series(codes, index=features.index, dtype="Int8").where(
            np.isfinite(values))
    return pd.DataFrame(result)


def build():
    split = pd.read_csv(MANIFEST, index_col="cycle_id")["split"]
    features = pd.concat([summarize(k, x) for k, x in iter_sensors()], axis=1)
    edges = fit_edges(features, split)
    states = transform(features, edges)
    output = RAW.parent / "processed"
    output.mkdir(exist_ok=True)
    features.to_csv(output / "features.csv")
    states.to_csv(output / "states.csv")
    (output / "thresholds.json").write_text(json.dumps(edges, indent=2) + "\n")
    return features, states, edges


if __name__ == "__main__":
    features, states, edges = build()
    print(f"{len(features)} cycles, {len(edges)} features, "
          f"{states.isna().sum().sum()} missing states")
