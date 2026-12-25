from itertools import product

import numpy as np
import pandas as pd
import pytest

from src.decision_agent import decide
from src.exploration import CODES
from src.severity import CHANNELS, TARGETS, analyze, fit, rank_sensors, recommend


@pytest.fixture(scope="module")
def example():
    rng = np.random.default_rng(13)
    x = pd.DataFrame({f"{c}_mean": rng.normal(size=180) for c in CHANNELS})
    y = pd.DataFrame({t: rng.choice(list(CODES[t]), size=len(x)) for t in TARGETS})
    return fit(x, y), x.iloc[0]


def test_all_masks(example):
    trees, row = example
    for flags in product((0, 1), repeat=4):
        missing = [c for c, drop in zip(CHANNELS, flags) if drop]
        result = analyze(trees, row, missing)
        assert {c for c, _ in result["net_values"]} == set(missing)
        assert all(net >= 0 for _, net in result["net_values"])
        for t, dist in result["severity"].items():
            assert set(dist) == set(CODES[t])
            assert sum(dist.values()) == pytest.approx(1)
            assert result["decisions"][t] == decide(t, dist)
            if len(missing) == 4:
                np.testing.assert_allclose(list(dist.values()), trees[t].prior)


def test_sampling_and_joint(example):
    trees, row = example
    for tree in trees.values():
        partial = row.drop("TS4_mean")
        sample, ess = tree.sample(partial, 80000, 13)
        assert sample == pytest.approx(tree.posterior(partial), abs=.015)
        assert 0 < ess <= 80000.001
        # Direct product for a fully observed assignment.
        obs = tree.encode(row)
        p = tree.prior.copy()
        for i, table in tree.tables.items():
            p *= table[:, obs[tree.parents[i]] if i in tree.parents else 0, obs[i]]
        np.testing.assert_allclose(p, tree.mass(obs))


def test_acquisition_fee_once(example):
    trees, row = example
    assert rank_sensors(trees, row) == []
    free = dict(rank_sensors(trees, {}))
    paid = dict(rank_sensors(trees, {}, fees={"TS4": 25}))
    assert paid["TS4"] == pytest.approx(free["TS4"] - 25)
    assert analyze(trees, {}, fees=dict.fromkeys(CHANNELS, 5000))["next_sensor"] is None
    with pytest.raises(ValueError):
        analyze(trees, row, ["unknown"])


def test_missing_readings_are_ignored(example):
    trees, row = example
    expected = recommend(trees, row.drop("PS1_mean"))
    assert analyze(trees, row, ["PS1"])["decisions"] == expected
    assert recommend(trees, row.mask(row.index == "PS1_mean")) == expected
