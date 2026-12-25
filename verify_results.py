"""Check regenerated aggregate metrics against the published reference tables."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / "docs/report/reference.csv"


def collect():
    frames = []
    for name in ("validation", "diagnosis", "maintenance", "inference",
                 "grouped_cv", "grouped_cv_gap10", "severity_cv"):
        frame = pd.read_csv(ROOT / f"results/metrics/{name}.csv")
        if name == "inference":
            if len(frame) != 3840:
                raise ValueError("Expected 3,840 inference runs")
            frame = frame.groupby("samples").agg(
                mae=("mae", "mean"), worst=("worst", "max"), ess=("ess", "median"))
        elif name.startswith("grouped_cv"):
            frame = frame.groupby(["model", "component"]).mean(numeric_only=True).drop(
                columns="fold")
        elif name == "severity_cv":
            frame = frame.groupby(["gap", "dropout", "model", "component"]).mean(
                numeric_only=True).drop(columns="fold")
        else:
            frame = frame.set_index([c for c in ("network", "component", "missing") if c in frame])
        for key, values in frame.iterrows():
            label = key if isinstance(key, tuple) else (key,)
            frames.append({"experiment": name, "case": " / ".join(map(str, label)), **values})
    return pd.DataFrame(frames).sort_values(["experiment", "case"]).reset_index(drop=True)


if __name__ == "__main__":
    result = collect()
    pd.testing.assert_frame_equal(result, pd.read_csv(REFERENCE), atol=1e-8, rtol=1e-8)
    print(f"Verified {len(result)} aggregate rows. Machine-specific timing is excluded.")
