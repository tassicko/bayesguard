import numpy as np
import pandas as pd
import pytest

from src.feature_extraction import fit_edges, summarize, transform


def test_missing_samples():
    frame = pd.DataFrame([[1, 3, np.nan], [4, np.inf, np.nan], [np.nan] * 3])
    out = summarize("PS1", frame)
    assert out.iloc[0].tolist() == [2, 1, 2]
    assert out.iloc[1, 0] == 4 and out.iloc[1, 1:].isna().all()
    assert out.iloc[2].isna().all()


def test_boundaries():
    x = pd.DataFrame({"x": [-100, 1, 1.01, 2, 100, np.nan, np.inf]})
    states = transform(x, {"x": [1, 2]})["x"]
    assert states.iloc[:5].tolist() == [0, 0, 1, 1, 2]
    assert states.iloc[5:].isna().all()


def test_training_only():
    split = pd.Series(["train"] * 4 + ["validation", "test"])
    x = pd.DataFrame({"x": [0, 1, 2, 3, 4, 5], "fixed": [7] * 6})
    edges = fit_edges(x, split)
    assert edges == {"x": [1, 2], "fixed": []}
    x.iloc[4:] = -999
    assert fit_edges(x, split) == edges
    with pytest.raises(ValueError):
        fit_edges(x, split[::-1])
    x.loc[:3, "x"] = np.nan
    with pytest.raises(ValueError, match="No training"):
        fit_edges(x, split)
