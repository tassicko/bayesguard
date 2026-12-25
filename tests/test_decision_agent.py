from itertools import product

import pytest

from src.bayesian_network import PARENTS
from src.decision_agent import ACTIONS, Costs, SEVERITY, decide, recommend
from src.exploration import CODES
from src.parameters import fit_network
from src.preprocessing import RAW, TARGETS


def test_hand_calculation():
    decision = decide("cooler", {100: .5, 20: .3, 3: .2})
    assert decision.expected == pytest.approx(
        {"continue": 550, "inspect": 292.5, "replace": 700})
    assert decision.action == "inspect"
    assert decision.cost == pytest.approx(292.5)


def test_severity_changes_decision_at_equal_fault_probability():
    assert decide("cooler", {100: 0, 20: 1, 3: 0}).action == "inspect"
    assert decide("cooler", {100: 0, 20: 0, 3: 1}).action == "replace"
    assert decide("cooler", {100: 1, 20: 0, 3: 0}).action == "continue"


def test_ties_use_fixed_order():
    p = {0: 0, 1: 1, 2: 0}
    result = decide("pump", p, Costs(inspection=250, residual=.5, replacement=500))
    assert result.tied == ACTIONS and result.action == "continue"
    result = decide("pump", p, Costs(replacement=275))
    assert result.tied == ("inspect", "replace") and result.action == "inspect"


@pytest.mark.parametrize("p", [{0: 1}, {0: .5, 1: 0, 2: 0},
                               {0: -1, 1: 1, 2: 1}, {0: float("nan"), 1: 1, 2: 0}])
def test_invalid_distribution(p):
    with pytest.raises(ValueError):
        decide("pump", p)


@pytest.mark.parametrize("args", [{"losses": (0, 1)}, {"replacement": -5},
                                  {"residual": 1.2}, {"inspection": float("inf")}])
def test_invalid_costs(args):
    with pytest.raises(ValueError):
        Costs(**args)


def test_state_coverage():
    for node in TARGETS:
        assert set(SEVERITY[node]) == set(CODES[node])


@pytest.mark.skipif(not (RAW / "profile.txt").exists() or not
                    (RAW.parent / "processed/states.csv").exists(), reason="Needs Step 06 data")
def test_all_sensor_patterns():
    model, _ = fit_network()
    for values in product([None, 0, 1, 2], repeat=len(PARENTS)):
        results = recommend(model, dict(zip(PARENTS, values)))
        assert set(results) == set(TARGETS)
        for choice in results.values():
            assert choice.cost == pytest.approx(min(choice.expected.values()))
