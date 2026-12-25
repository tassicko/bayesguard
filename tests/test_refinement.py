import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold

from src.refinement import (CHANNELS, RAW, MANIFEST, development, discretize,
                            exclude_neighbors, select_columns, tan)


def test_discretization_ignores_held_values():
    x = pd.DataFrame({"a": range(12)})
    a, b = discretize(x, pd.DataFrame({"a": [-20, 99]}), 3)
    c, _ = discretize(x, pd.DataFrame({"a": [10000]}), 3)
    pd.testing.assert_frame_equal(a, c)
    assert b.a.tolist() == [0, 2]


def test_select_one_per_channel():
    y = np.array([0, 1, 0, 1])
    x = pd.DataFrame({f"{s}_sec00": y for s in CHANNELS})
    x["PS1_mean"] = 1
    assert select_columns(x, y) == [f"{s}_sec00" for s in CHANNELS]


def test_tan_known_likelihood():
    x = np.array([[0, 0], [0, 0], [1, 1], [1, 1]])
    p, parents = tan(x, np.array([0, 0, 1, 1]), np.array([[0, 0]]))
    # Equal priors. Class zero likelihood (3/8)^2, class one (1/8)(1/6).
    assert parents == {1: 0}
    assert p[0] == pytest.approx((1/48) / (9/64 + 1/48))


def test_distance_uses_original_ids():
    ids = np.array([1, 2, 12, 13, 30])
    kept = exclude_neighbors(ids, np.array([0, 1, 3, 4]), np.array([2]), 10)
    assert kept.tolist() == [0, 4]


@pytest.mark.skipif(not (RAW / "profile.txt").exists(), reason="Needs UCI labels")
def test_disjoint_partitions():
    labels, groups = development()
    manifest = pd.read_csv(MANIFEST, index_col=0)
    assert not set(labels.index) & set(manifest.index[manifest.split == "test"])
    assert len(labels) == 1874 and groups.nunique() == 116
    for i, j in GroupKFold(5).split(labels, groups=groups):
        assert set(groups.iloc[i]).isdisjoint(groups.iloc[j])
