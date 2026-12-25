from itertools import product

import numpy as np
import pandas as pd
import pytest

from src.bayesian_network import PARENTS, build_network
from src.decision_agent import Costs
from src.parameters import estimate, fit_network
from src.preprocessing import RAW
from src.value_of_information import best_sensor, rank_sensors


@pytest.fixture
def network():
    frame = pd.DataFrame({
        "cooler": [3, 20, 100], "valve": [73, 80, 90],
        "pump": [0, 1, 2], "accumulator": [90, 100, 115],
        **{key: [0, 1, 2] for key in PARENTS},
    })
    model = build_network()
    for node in model.nodes:
        table, _ = estimate(frame, node)
        if node in PARENTS:
            table.values[...] = 1 / 3
        if node == "TS4_mean":
            table.values[...] = np.eye(3)
        model.add_cpds(table)
    model.check_model()
    return model


def test_perfect_and_uninformative(network):
    ranked = rank_sensors(network, {"FS1_mean": None})
    assert best_sensor(ranked) == "TS4_mean"
    # Uniform cooler prior. Inspect before observing. Afterwards replace,
    # inspect or continue for the three states respectively.
    before = 100 + .35 * (2000 + 500) / 3
    after = (700 + 275 + 0) / 3
    assert ranked[0].value == pytest.approx(before - after)
    assert all(r.value == 0 for r in ranked[1:])
    assert best_sensor(rank_sensors(network, {"TS4_mean": 0})) is None


def test_fees_and_unchanged_decisions(network):
    assert best_sensor(rank_sensors(network, {}, fees={"TS4_mean": 70})) is None
    assert best_sensor(rank_sensors(network, {}, Costs(replacement=0))) is None
    with pytest.raises(ValueError):
        rank_sensors(network, {}, fees={"TS4_mean": -1})


def test_complete_evidence(network):
    ranked = rank_sensors(network, dict.fromkeys(PARENTS, 0))
    assert ranked == []
    assert best_sensor(ranked) is None


@pytest.mark.skipif(not (RAW / "profile.txt").exists() or not
                    (RAW.parent / "processed/states.csv").exists(), reason="Needs Step 06 data")
def test_every_pattern():
    model, _ = fit_network()
    for pattern in product([None, 0, 1, 2], repeat=len(PARENTS)):
        evidence = dict(zip(PARENTS, pattern))
        ranked = rank_sensors(model, evidence)
        assert {r.sensor for r in ranked} == {k for k, v in evidence.items() if v is None}
        assert [r.value for r in ranked] == sorted((r.value for r in ranked), reverse=True)
        for r in ranked:
            assert sum(r.probabilities.values()) == pytest.approx(1)
            assert 0 <= r.value <= r.current_cost
