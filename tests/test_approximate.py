import pandas as pd
import pytest

from src.approximate_inference import fault_probabilities, likelihood_weighting
from src.bayesian_network import build_network
from src.exact_inference import posterior
from src.parameters import estimate


@pytest.fixture(scope="module")
def network():
    frame = pd.DataFrame({
        "cooler": [3, 3, 20, 100], "valve": [73, 80, 90, 100],
        "pump": [0, 1, 2, 0], "accumulator": [90, 100, 115, 130],
        "TS4_mean": [2, 2, 0, 1], "FS1_mean": [1, 2, 0, 1],
        "PS1_mean": [0, 1, 2, 1], "PS2_std": [2, 0, 1, 2],
    })
    model = build_network()
    for node in model.nodes:
        model.add_cpds(estimate(frame, node)[0])
    model.check_model()
    return model


def test_missing_and_reproducible(network):
    first = likelihood_weighting(network, {}, 1000, 7)
    assert first == likelihood_weighting(network, {"FS1_mean": None}, 1000, 7)
    assert first[1] == pytest.approx(1000)
    assert first != likelihood_weighting(network, {}, 1000, 8)


@pytest.mark.parametrize("evidence", [
    {}, {"TS4_mean": 2},
    {"TS4_mean": 1, "PS1_mean": 0, "PS2_std": 2, "FS1_mean": 1},
])
def test_matches_exact(network, evidence):
    actual, ess = likelihood_weighting(network, evidence, 100000, 42)
    assert 1 <= ess <= 100000.001
    for node, dist in posterior(network, evidence).items():
        assert actual[node] == pytest.approx(dist, abs=0.01)
        assert sum(actual[node].values()) == pytest.approx(1)


def test_hand_calculation(network):
    assert fault_probabilities(network, {"TS4_mean": 2}, 100000)["cooler"] == pytest.approx(
        23 / 28, abs=0.01)


@pytest.mark.parametrize("bad", [0, -5, 1.5, True])
def test_invalid_count(network, bad):
    with pytest.raises(ValueError):
        likelihood_weighting(network, {}, bad)
