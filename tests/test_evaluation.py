import numpy as np
import pytest

from src.evaluation import RATES, SENSORS, masks, partition, run, scores
from src.preprocessing import RAW


@pytest.mark.parametrize("rate", [0, .1, .3, .5, 1])
def test_mask_weights(rate):
    patterns = list(masks(SENSORS, rate))
    assert sum(w for _, w in patterns) == pytest.approx(1)
    for sensor in SENSORS:
        assert sum(w for keep, w in patterns if sensor not in keep) == pytest.approx(rate)


def test_weighted_example():
    result = scores([1, 0, 1], [.8, .5, .1], [2, 1, 1])
    assert result["precision"] == pytest.approx(2/3)
    assert result["recall"] == pytest.approx(2/3)
    assert result["f1"] == pytest.approx(2/3)
    assert result["brier"] == pytest.approx((.08 + .25 + .81)/4)
    assert result["ece"] == pytest.approx((.4 + .5 + .9)/4)


def test_empty_positive_predictions():
    assert scores([0, 1], [.1, .2], [1, 1])["f1"] == 0


@pytest.mark.skipif(not (RAW / "profile.txt").exists() or not
                    (RAW.parent / "processed/states.csv").exists(), reason="Needs Step 06 data")
def test_complete_evaluation():
    validation = partition("validation")[0]
    test = partition("test")[0]
    assert len(validation) == 322 and len(test) == 331
    assert validation.index.intersection(test.index).empty
    v, metrics, costs = run()
    assert len(v) == 8 and len(metrics) == 16 and len(costs) == len(RATES)
    assert metrics.groupby("component").prevalence.std().max() < 1e-10
    assert np.allclose(costs.inspect_all, costs.inspect_all.iloc[0])
    assert metrics.drop(columns="component").apply(lambda col: col.between(0, 1)).all().all()
