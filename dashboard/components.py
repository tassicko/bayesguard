"""Model adapters and presentation helpers for the BayesGuard dashboard."""
from itertools import product
from time import perf_counter

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import approximate_inference, exact_inference, severity, value_of_information
from src.bayesian_network import PARENTS
from src.decision_agent import SEVERITY, decide
from src.exact_inference import HEALTHY
from src.exploration import CODES
from src.refinement import CHANNELS, TARGETS

COLORS = ["#148579", "#e4b342", "#ec813e", "#c34651"]
LEVELS = ["Healthy", "Mild", "Severe", "Near failure"]


def visible(case, version, missing):
    return {k: v for k, v in case[version.lower()].items()
            if k.split("_")[0] not in missing}


def infer(model, trees, version, row, samples=None, seed=42):
    start = perf_counter()
    if version == "V1":
        if samples:
            dist, ess = approximate_inference.likelihood_weighting(model, row, samples, seed)
        else:
            dist, ess = exact_inference.posterior(model, row), None
    elif samples:
        draws = {t: tree.sample(row, samples, seed+i)
                 for i, (t, tree) in enumerate(trees.items())}
        dist = {t: item[0] for t, item in draws.items()}
        ess = min(item[1] for item in draws.values())
    else:
        dist, ess = {t: tree.posterior(row) for t, tree in trees.items()}, None
    return dist, (perf_counter() - start) * 1000, ess


def ranking(model, trees, version, row, fee):
    if version == "V1":
        ranked = value_of_information.rank_sensors(model, row, fees=dict.fromkeys(PARENTS, fee))
        return [(v.sensor.split("_")[0], v.net_value) for v in ranked]
    return severity.rank_sensors(trees, row, fees=dict.fromkeys(CHANNELS, fee))


def risk(dist, t):
    return 1 - dist[t][HEALTHY[t]]


def severity_chart(dist):
    fig = go.Figure()
    for level, color in enumerate(COLORS):
        values = [sum(p for c, p in dist[t].items() if SEVERITY[t][c] == level)
                  for t in TARGETS]
        fig.add_bar(name=LEVELS[level], x=values, y=[t.title() for t in TARGETS],
                    orientation="h", marker_color=color, textposition="inside",
                    text=[f"{p:.0%}" if p > .09 else "" for p in values],
                    hovertemplate="%{y} · %{x:.2%}<extra>%{fullData.name}</extra>")
    fig.update_layout(barmode="stack", height=290, bargap=.38,
                      margin=dict(l=0, r=8, t=0, b=0), legend=dict(orientation="h", y=-.17),
                      yaxis=dict(autorange="reversed"), xaxis=dict(range=[0, 1], tickformat=".0%"))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def overview(dist):
    decisions = {t: decide(t, dist[t]) for t in TARGETS}
    for col, t in zip(st.columns(4), TARGETS):
        with col.container(border=True):
            st.metric(t.title() + " fault", f"{risk(dist,t):.1%}")
            st.caption(f"{decisions[t].action.title()} · {decisions[t].cost:.1f} units")
    with st.container(border=True):
        st.subheader("Condition probabilities")
        severity_chart(dist)
    st.caption("Fault probability includes every condition except healthy. Actions minimize "
               "expected cost across severity levels.")
    with st.expander("All 14 state probabilities"):
        st.dataframe(pd.DataFrame([{"Component": t.title(), "Code": c,
                      "Condition": CODES[t][c], "Probability": f"{p:.3%}"}
                     for t in TARGETS for c, p in dist[t].items()]), hide_index=True)


def network(model, trees, version, missing):
    if version == "V1":
        links = list(model.edges())
        nodes = list(model.nodes)
        sensors = list(PARENTS)
    else:
        target = st.selectbox("Severity tree", TARGETS, format_func=str.title)
        tree = trees[target]
        sensors = list(tree.columns)
        nodes = [target, *sensors]
        links = [(target, col) for col in sensors]
        links += [(sensors[p], sensors[i]) for i, p in tree.parents.items()]
    dot = ['digraph G {', 'graph [bgcolor="transparent" ranksep=0.65]',
           'node [shape=box style="rounded,filled" fontname="Helvetica" margin="0.18,0.12" color="#bed4dc"]',
           'edge [color="#7492a4" arrowsize=0.7]']
    if version == "V2":
        dot.append("rankdir=LR")
    for node in nodes:
        color = "#133856" if node not in sensors else (
            "#e3e7eb" if node.split("_")[0] in missing else "#b7eee2")
        font = "white" if node not in sensors else "#133856"
        dot.append(f'"{node}" [fillcolor="{color}" fontcolor="{font}"]')
    dot.extend(f'"{a}" -> "{b}"' for a, b in links)
    st.graphviz_chart("\n".join(dot + ["}"]))
    st.caption("Navy nodes represent conditions, mint nodes observed features and grey nodes "
               "missing features. Arrows describe model dependencies.")
    node = st.selectbox("Probability table", nodes)
    if version == "V1":
        table = model.get_cpds(node)
        parents = list(table.variables[1:])
        codes = table.state_names[node]
        rows = product(*(table.state_names[p] for p in parents))
        values = table.get_values().T
    elif node == target:
        parents, codes, rows, values = [], tree.codes, [()], [tree.prior]
    else:
        i = sensors.index(node)
        array = tree.tables[i]
        parents = [target] + ([sensors[tree.parents[i]]] if i in tree.parents else [])
        codes = range(array.shape[-1])
        rows = product(tree.codes, range(array.shape[1])) if i in tree.parents else [(c,) for c in tree.codes]
        values = array.reshape(-1, array.shape[-1])
        st.caption("Upper bin boundaries · " + ", ".join(f"{v:.4g}" for v in tree.cuts[node]))
    st.dataframe(pd.DataFrame([{**dict(zip(parents, cfg)),
                  **{f"P({c})": round(float(v), 5) for c, v in zip(codes, probs)}}
                 for cfg, probs in zip(rows, values, strict=True)]), hide_index=True)


def lab(model, trees, version, row, exact, elapsed):
    left, right = st.columns(2)
    size = left.select_slider("Samples", [100, 1000, 10000, 50000], value=10000)
    seed = right.number_input("Random seed", 0, 1000000, 42)
    approx, duration, ess = infer(model, trees, version, row, size, seed)
    errors = [abs(exact[t][c] - p) for t in TARGETS for c, p in approx[t].items()]
    for col, label, value in zip(st.columns(4), ["Mean error", "Exact", "Sampled", "Min. effective size"],
            [f"{np.mean(errors)*100:.2f} pp", f"{elapsed:.2f} ms", f"{duration:.2f} ms", f"{ess:,.0f}"]):
        col.metric(label, value)
    st.dataframe(pd.DataFrame([{"Component": t.title(), "Exact fault": f"{risk(exact,t):.2%}",
                  "Sampled fault": f"{risk(approx,t):.2%}",
                  "Absolute gap (pp)": round(100*abs(risk(exact,t)-risk(approx,t)), 3)}
                  for t in TARGETS]), hide_index=True)
    st.caption("Mean error covers 14 state probabilities in percentage points. Timings are "
               "single calls. V2 samples four separate trees and reports the smallest effective size.")


def decisions(dist):
    options = {t: decide(t, dist[t]) for t in TARGETS}
    st.metric("Minimum expected cost per cycle", f"{sum(d.cost for d in options.values()):,.2f} units")
    st.dataframe(pd.DataFrame([{"Component": t.title(), **{a.title(): round(v, 2)
        for a, v in d.expected.items()}, "Recommendation": d.action.title()}
        for t, d in options.items()]), hide_index=True)
    st.caption("Costs are simulated. Continue uses expected loss. Inspection costs 100 plus "
               "35% of that loss. Replacement costs 700. The default pump losses always "
               "favor inspection over replacement.")
    t = st.selectbox("Inspect the calculation", TARGETS, format_func=str.title)
    from src.decision_agent import state_costs
    st.dataframe(pd.DataFrame([{"Condition": CODES[t][c], "Probability": f"{p:.2%}",
        "Loss": state_costs(t,c)["continue"],
        "Weighted loss": round(p * state_costs(t,c)["continue"], 2)}
        for c, p in dist[t].items()]), hide_index=True)


def evaluation(data, version):
    gap = 10 if st.toggle("Exclude training cycles within 10 positions of evaluation cycles") else 0
    frame = data[data.gap == gap]
    avg = frame.groupby(["model", "dropout"]).mean(numeric_only=True).reset_index()
    fig = go.Figure()
    for label, color in [("V1", "#5878b7"), ("V2 severity", "#0b9980")]:
        part = avg[avg.model == label]
        fig.add_scatter(x=part.dropout, y=part.f1, name=label, mode="lines+markers",
                        line=dict(width=4, color=color), marker_size=9,
                        hovertemplate="%{x:.0%} missing · F1 %{y:.2%}")
    fig.update_layout(height=300, margin=dict(t=12, l=5, r=10, b=5),
                      legend=dict(orientation="h"), xaxis=dict(tickvals=[0,.1,.3,.5],
                      tickformat=".0%", title="Independent dropout probability"),
                      yaxis=dict(tickformat=".0%", range=[.6,1], title="Macro fault F1"))
    st.plotly_chart(fig, width="stretch")
    rate = st.select_slider("Dropout probability", [0, 10, 30, 50], format_func=lambda v: f"{v}%")
    sub = frame[(frame.dropout == rate/100) & frame.model.str.startswith(version)]
    for col, label, val in zip(st.columns(3), ["Macro F1", "Severity accuracy", "Mean cycle cost"],
            [f"{sub.f1.mean():.2%}", f"{sub.severity_accuracy.mean():.2%}", f"{sub.cost.sum():,.2f}"]):
        col.metric(label, val)
    st.dataframe(sub[["component","precision","recall","f1","brier","ece","severity_accuracy","cost"]]
                 .round(4), hide_index=True)
    st.caption("Lower Brier score and calibration error (ECE) are better. Recording order predicts "
               "cooler condition on this rig. Independent equipment validation remains open.")
    st.download_button("Download comparison CSV", data.to_csv(index=False),
                       "bayesguard_comparison.csv", "text/csv")
