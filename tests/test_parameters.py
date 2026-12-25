import numpy as np
import pandas as pd
import pytest

from src.bayesian_network import training_data
from src.parameters import estimate, fit_network
from src.preprocessing import RAW, TARGETS
from src.splits import MANIFEST


def test_prior_and_missing_sensor():
    frame = pd.DataFrame({"cooler": [3, 3, 20], "TS4_mean": [0, np.nan, 2]})
    prior, _ = estimate(frame, "cooler")
    np.testing.assert_allclose(prior.values, [3/6, 2/6, 1/6])
    table, support = estimate(frame, "TS4_mean")
    assert support.tolist() == [1, 1, 0]
    assert table.get_value(cooler=3, TS4_mean=0) == pytest.approx(0.5)
    assert table.get_value(cooler=100, TS4_mean=2) == pytest.approx(1/3)


def test_parent_order():
    frame = pd.DataFrame({"cooler": [20], "valve": [73], "pump": [2], "FS1_mean": [1]})
    table, _ = estimate(frame, "FS1_mean")
    assert table.get_value(cooler=20, pump=2, valve=73, FS1_mean=1) == 0.5


def test_invalid_inputs():
    with pytest.raises(ValueError, match="Smoothing"):
        estimate(pd.DataFrame({"pump": [0]}), "pump", alpha=0)
    with pytest.raises(ValueError, match="Unknown"):
        estimate(pd.DataFrame({"pump": [99]}), "pump")


@pytest.mark.skipif(not (RAW / "profile.txt").exists() or not
                    (RAW.parent / "processed/states.csv").exists(), reason="Needs Step 06 data")
def test_training_tables():
    split = pd.read_csv(MANIFEST, index_col=0)["split"]
    assert training_data().index.equals(split[split == "train"].index)
    model, report = fit_network()
    assert model.check_model() and len(model.get_cpds()) == 8
    assert len(report) == 383
    for table in model.get_cpds():
        values = table.get_values()
        assert (values > 0).all()
        np.testing.assert_allclose(values.sum(axis=0), 1, atol=1e-12, rtol=0)
    unseen = report[report.support == 0]
    assert len(unseen.drop_duplicates(["node", *TARGETS])) == 6
    np.testing.assert_allclose(unseen.probability, 1/3)
