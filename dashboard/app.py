"""Launch with python -m streamlit run dashboard/app.py."""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dashboard import components as ui
from dashboard.bundle import load
from dashboard.comparison import RELEASE, show
from src.refinement import CHANNELS, TARGETS

st.set_page_config(page_title="BayesGuard · Hydraulic systems", page_icon="⚙", layout="wide")
st.markdown("""<style>
.block-container {padding-top:4rem;max-width:1250px;padding-bottom:3rem}
h1 {letter-spacing:-.04em;font-weight:720}
[data-testid="stSidebar"] {border-right:1px solid #78909c33}
[data-testid="stMetricValue"] {font-weight:650;letter-spacing:-.04em}
[data-testid="stSidebar"] [role="radiogroup"] {gap:.55rem}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def assets():
    return load()


model, trees, cases, data = assets()
pages = ["Overview", "Model Comparison", "Bayesian Network", "Inference Lab", "Decision Center",
         "Scenario Simulator", "Evaluation"]


def reset_demo():
    st.session_state.update(model_choice="V1", case_choice=next(iter(cases)), outage=[],
                            comparison_fee=0., scenario_fee=0.)


with st.sidebar:
    st.markdown("## ◈ BayesGuard")
    st.caption(f"HYDRAULIC SYSTEMS  /  v{RELEASE}")
    page = st.radio("Workspace", pages, label_visibility="collapsed")
    st.divider()
    version = st.radio("Model", ["V1", "V2"], horizontal=True,
                       disabled=page == "Model Comparison", key="model_choice")
    if page == "Model Comparison":
        st.caption("Both models are shown together.")
    else:
        st.caption("V1 · Joint Bayesian network" if version == "V1" else "V2 · Four severity trees")
    cycle = st.selectbox("Demo cycle", list(cases), key="case_choice", disabled=page == "Evaluation")
    missing = st.multiselect("Unavailable sensors", CHANNELS, key="outage", disabled=page == "Evaluation",
                             help="Remove all features from each selected channel.")
    st.caption("TS4 temperature · FS1 flow · PS1 and PS2 pressure")
    st.button("Reset demo", on_click=reset_demo, disabled=page == "Evaluation")
    st.caption("Simulation only. No machinery is connected.")

label = "V1 + V2" if page == "Model Comparison" else version
st.caption(f"BAYESGUARD    /    {label}    /    {page.upper()}")
st.title(page)
if page == "Evaluation":
    st.write("Five grouped folds · 1,874 development cycles · 116 condition combinations")
    st.caption("The chart compares both models. The table follows the model selector. "
               "Cycle controls do not affect these results.")
    ui.evaluation(data, version)
else:
    st.caption(f"Cycle {cycle}   ·   {4-len(missing)} of 4 sensors available   ·   "
               "Training example for demonstration only")
    case = cases[cycle]
    if page == "Model Comparison":
        show(model, trees, case, cycle, missing)
    else:
        row = ui.visible(case, version, missing)
        dist, elapsed, _ = ui.infer(model, trees, version, row)
    if len(missing) == len(CHANNELS):
        st.info("All channels are unavailable. Probabilities have returned to the model priors.")
    if page == "Overview":
        ui.overview(dist)
    elif page == "Bayesian Network":
        ui.network(model, trees, version, missing)
    elif page == "Inference Lab":
        ui.lab(model, trees, version, row, dist, elapsed)
    elif page == "Decision Center":
        ui.decisions(dist)
    elif page == "Scenario Simulator":
        st.write("Choose unavailable sensors in the sidebar. Compare the resulting fault "
                 "probabilities with the same cycle at full visibility.")
        full, _, _ = ui.infer(model, trees, version, case[version.lower()])
        st.dataframe(pd.DataFrame([{"Component": t.title(), "All sensors": f"{ui.risk(full,t):.2%}",
            "Current": f"{ui.risk(dist,t):.2%}",
            "Change (pp)": round(100*(ui.risk(dist,t)-ui.risk(full,t)), 2)}
            for t in TARGETS]), hide_index=True)
        st.subheader("Which reading is worth restoring?")
        fee = st.number_input("Acquisition cost per channel (simulated units)", 0., 10000., 0., 1., key="scenario_fee")
        ranked = ui.ranking(model, trees, version, row, fee)
        if not ranked:
            st.info("All channels are available. Select a sensor to simulate an outage.")
        else:
            if ranked[0][1] > 1e-8:
                st.success(f"Restore {ranked[0][0]} first · {ranked[0][1]:.2f} expected net units saved")
            else:
                st.info("No single reading has positive net value at this cost.")
            st.dataframe(pd.DataFrame([{"Channel": k, "Gross saving": round(v+fee, 3),
                          "Net saving": round(v, 3)} for k, v in ranked]), hide_index=True)
        st.caption("The agent considers one reading at a time. The hidden readings are used only "
                   "for the comparison column, never for estimating information value.")
    if page != "Model Comparison":
        evidence_panel = st.expander("Observed evidence")
        if row:
            evidence_panel.dataframe(pd.DataFrame({"Feature": list(row), "Value": list(row.values())}),
                         hide_index=True)
            evidence_panel.caption("V1 uses discrete bins 0–2. V2 selects and discretizes continuous "
                       "features separately for each component. Seconds are indexed from zero.")
        else:
            evidence_panel.write("No readings supplied.")
st.divider()
st.caption("Source · [UCI Condition Monitoring of Hydraulic Systems](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems) "
           " · ZeMA test rig · Derived examples and simulated cost assumptions")
