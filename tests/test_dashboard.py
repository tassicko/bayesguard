from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from dashboard.bundle import load
from dashboard.components import infer, visible
from src.refinement import CHANNELS

APP = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"


@pytest.mark.parametrize("version", ["V1", "V2"])
def test_pages_and_outages(version):
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not app.exception
    app.radio[1].set_value(version).run()
    baseline = [m.value for m in app.metric]
    app.multiselect[0].set_value(list(CHANNELS)).run()
    assert [m.value for m in app.metric] != baseline
    assert app.info
    app.multiselect[0].set_value(["PS1", "PS2"]).run()
    for page in app.radio[0].options:
        app.radio[0].set_value(page).run()
        assert not app.exception
        if page == "Bayesian Network":
            app.selectbox[-1].select_index(len(app.selectbox[-1].options)-1).run()
            assert not app.exception
        if page == "Scenario Simulator":
            app.number_input[0].set_value(9999.).run()
            assert any("No single reading" in i.value for i in app.info)
        if page == "Evaluation":
            app.toggle[0].set_value(True).run()
            app.select_slider[0].set_value(50).run()
            assert not app.exception and len(app.metric) == 3


def test_portable_examples():
    model, trees, cases, metrics = load()
    assert len(metrics) == 64 and len(cases) == 24
    for case in cases.values():
        for version in ("V1", "V2"):
            assert visible(case, version, CHANNELS) == {}
            dist, _, _ = infer(model, trees, version, visible(case, version, []))
            assert all(sum(p.values()) == pytest.approx(1) for p in dist.values())
