import pandas as pd
import pytest

from src.preprocessing import RAW, TARGETS, load_profile
from src.splits import MANIFEST, PARTS, assign


def test_manifest():
    saved = pd.read_csv(MANIFEST, index_col="cycle_id")
    assert sorted(saved.index) == list(range(1, 2206))
    assert set(saved.split) == set(PARTS)
    assert saved.group_id.nunique() == 144
    assert saved.groupby("group_id").split.nunique().eq(1).all()


@pytest.mark.skipif(not (RAW / "profile.txt").exists(), reason="Needs UCI profile")
def test_reproduce_and_check_coverage():
    profile = load_profile()
    saved = pd.read_csv(MANIFEST, index_col="cycle_id")
    pd.testing.assert_frame_equal(assign(profile), saved)
    assert profile.join(saved).groupby(TARGETS).split.nunique().eq(1).all()
    for target in TARGETS:
        counts = pd.crosstab(profile[target], saved.split)
        assert (counts > 0).all().all()
        assert (counts.div(counts.sum(axis=1), axis=0).sub(
            {"train": .70, "validation": .15, "test": .15}
        ).abs() < .04).all().all()
