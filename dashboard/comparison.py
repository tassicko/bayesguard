"""Same-cycle comparison for the presentation dashboard."""
import pandas as pd
import streamlit as st

from dashboard import components as ui
from src.decision_agent import decide
from src.refinement import CHANNELS, TARGETS

RELEASE = "1.0.0"


def scenario(model, trees, case, cycle, missing, fee):
    """Evaluate both versions with exactly the same physical sensors masked."""
    rows = []
    for version in ("V1", "V2"):
        observed = ui.visible(case, version, missing)
        dist, _, _ = ui.infer(model, trees, version, observed)
        ranked = ui.ranking(model, trees, version, observed, fee)
        sensor, saving = ranked[0] if ranked and ranked[0][1] > 1e-8 else ("None", 0.)
        for component in TARGETS:
            choice = decide(component, dist[component])
            rows.append(dict(release=RELEASE, source="training demo", cycle=cycle,
                             unavailable=" ".join(c for c in CHANNELS if c in missing) or "None",
                             model=version, component=component,
                             fault_probability=ui.risk(dist, component),
                             action=choice.action, expected_cost=choice.cost,
                             acquisition_fee=fee, next_sensor=sensor,
                             cycle_net_saving=saving))
    return pd.DataFrame(rows)


def show(model, trees, case, cycle, missing):
    st.write("Both models see the same cycle and the same available channels. "
             "Each uses its own sensor features.")
    fee = st.number_input("Cost to restore one channel (simulated units)",
                          0., 10000., 0., 1., key="comparison_fee")
    frame = scenario(model, trees, case, cycle, missing, fee)
    groups = [frame[frame.model == name].set_index("component") for name in ("V1", "V2")]
    left, right = groups
    count = int((left.action != right.action).sum())
    for column, rows, title in zip(st.columns(2), groups,
                                   ("V1 · Joint network", "V2 · Severity trees")):
        with column.container(border=True):
            st.markdown(f"**{title}**")
            st.metric("Expected cycle cost", f"{rows.expected_cost.sum():,.2f}")
            first = rows.iloc[0]
            if not missing:
                st.caption("All four channels are available.")
            elif first.next_sensor == "None":
                st.caption("No single reading pays for itself.")
            else:
                st.write(f"Restore **{first.next_sensor}** first · "
                         f"{first.cycle_net_saving:.2f} net units saved")
    st.subheader("Maintenance decisions")
    st.caption(f"Different actions on {count} of 4 components. Fault probability combines all "
               "non-healthy states. Each action also accounts for severity.")
    st.dataframe(pd.DataFrame({
        "Component": left.index.str.title(),
        "V1 fault": left.fault_probability.map("{:.1%}".format),
        "V2 fault": right.fault_probability.map("{:.1%}".format),
        "V1 action": left.action.str.title(), "V2 action": right.action.str.title(),
    }), hide_index=True, width="stretch")
    st.caption("Each model estimates its own cost before restoration. Use Evaluation to "
               "compare performance against recorded labels. In the CSV, net savings are "
               "per cycle and repeated across component rows.")
    st.download_button("Download this scenario", frame.to_csv(index=False),
                       f"bayesguard-cycle-{cycle}.csv", "text/csv", on_click="ignore")
