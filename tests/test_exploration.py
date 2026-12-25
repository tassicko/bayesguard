import pandas as pd
import pytest
from src import exploration


def test_code_counts_and_unknowns(monkeypatch):
    labels = pd.DataFrame({k: [next(iter(v))] * 2 for k, v in exploration.CODES.items()})
    monkeypatch.setattr(exploration, "load_profile", lambda: labels)
    monkeypatch.setattr(exploration, "iter_sensors", lambda: iter([]))
    assert "| 3 | Near failure | 2 | 100.0% |" in list(exploration.report())
    labels.loc[0, "cooler"] = 999
    with pytest.raises(ValueError, match="Unknown cooler"):
        list(exploration.report())
