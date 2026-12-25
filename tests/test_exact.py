from itertools import product

import numpy as np
import pandas as pd
import pytest
from pgmpy.inference import VariableElimination

from src.bayesian_network import PARENTS, build_network
from src.exact_inference import clean_evidence, fault_probabilities, posterior
from src.parameters import estimate, fit_network
from src.preprocessing import RAW, TARGETS


def test_worked_example():
    frame = pd.DataFrame({
        "cooler": [3, 3, 20, 100], "valve": [73] * 4, "pump": [1] * 4,
        "accumulator": [90] * 4, "TS4_mean": [2, 2, 0, 1],
        "FS1_mean": [1] * 4, "PS1_mean": [0] * 4, "PS2_std": [2] * 4,
    })
    model = build_network()
    for node in model.nodes:
        model.add_cpds(estimate(frame, node)[0])
    model.check_model()
    # Cooler weights for TS4=2 are (3/7)(3/5), (2/7)(1/4), (2/7)(1/4).
    result = posterior(model, {"TS4_mean": 2, "PS2_std": pd.NA})
    assert result["cooler"] == pytest.approx({3: 9/14, 20: 5/28, 100: 5/28})
    assert fault_probabilities(model, {"TS4_mean": 2})["cooler"] == pytest.approx(23/28)
    priors = posterior(model, {})
    assert priors == posterior(model, {"TS4_mean": np.nan, "FS1_mean": None})
    assert result["pump"] == pytest.approx(priors["pump"])


@pytest.mark.parametrize("bad", [{"pump": 0}, {"FS1_mean": 3}, {"TS4_mean": True},
                                 {"PS2_std": 0.5}, {"TS4_mean": [1]}])
def test_invalid_evidence(bad):
    with pytest.raises(ValueError):
        clean_evidence(bad)


@pytest.mark.skipif(not (RAW / "profile.txt").exists() or not
                    (RAW.parent / "processed/states.csv").exists(), reason="Needs Step 06 data")
def test_all_evidence_patterns():
    model, _ = fit_network()
    reference = VariableElimination(model)
    worst = 0.0
    for pattern in product([None, 0, 1, 2], repeat=len(PARENTS)):
        evidence = {k: v for k, v in zip(PARENTS, pattern) if v is not None}
        actual = posterior(model, evidence)
        expected = reference.query(variables=TARGETS, evidence=evidence,
                                   joint=False, show_progress=False)
        for node, states in actual.items():
            assert sum(states.values()) == pytest.approx(1)
            for code, value in states.items():
                ref = expected[node].get_value(**{node: code})
                worst = max(worst, abs(value - ref))
                assert abs(value - ref) < 1e-12, (evidence, node, code)
    print("Maximum absolute error:", worst)
