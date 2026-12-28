"""Public demo acceptance tests. Independent of raw UCI files."""
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from dashboard.bundle import load
from dashboard.comparison import RELEASE, scenario
from src.refinement import CHANNELS

ROOT = Path(__file__).resolve().parents[1]


def test_same_cycle_and_restoration():
    model, trees, cases, _ = load()
    case = cases["1"]
    frame = scenario(model, trees, case, "1", ["PS1", "PS2"], 0)
    assert len(frame) == 8
    assert set(frame.unavailable) == {"PS1 PS2"}
    assert frame.groupby("model").component.nunique().tolist() == [4, 4]
    assert set(frame[frame.model.eq("V1")].next_sensor) == {"PS1"}
    assert set(frame[frame.model.eq("V2")].next_sensor) == {"PS2"}
    assert frame.fault_probability.between(0, 1).all()
    assert set(frame.release) == {RELEASE}
    assert (frame.expected_cost >= 0).all()
    paid = scenario(model, trees, case, "1", ["PS1", "PS2"], 100)
    assert set(paid.next_sensor) == {"None"}
    assert (paid.cycle_net_saving == 0).all()


def test_all_outages_ignore_hidden_case_values():
    model, trees, cases, _ = load()
    frames = [scenario(model, trees, case, "1", CHANNELS, 0.)
              for case in list(cases.values())[:2]]
    pd.testing.assert_frame_equal(*frames)


def test_reset_and_session_isolation():
    app = AppTest.from_file(str(ROOT / "dashboard/app.py"), default_timeout=60).run()
    app.radio[1].set_value("V2")
    app.selectbox[0].select_index(1)
    app.multiselect[0].set_value(["PS1", "PS2"])
    app.radio[0].set_value("Model Comparison").run()
    assert not app.exception and len(app.metric) == 2
    app.number_input[0].set_value(500.).run()
    other = AppTest.from_file(str(ROOT / "dashboard/app.py"), default_timeout=60).run()
    assert other.radio[1].value == "V1" and not other.multiselect[0].value
    app.button[0].click().run()
    assert not app.exception
    assert app.radio[1].value == "V1" and app.selectbox[0].value == "1"
    assert app.multiselect[0].value == [] and app.number_input[0].value == 0


def test_cloud_pins_match_research_environment():
    research = set((ROOT / "requirements.txt").read_text().splitlines())
    runtime = set((ROOT / "dashboard/requirements.txt").read_text().splitlines())
    assert runtime == {p for p in research if not p.startswith(("pytest==", "ipykernel=="))}
