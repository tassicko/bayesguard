# Planned architecture

1. Preprocessing aligns sensor rows by cycle. Feature extraction converts each signal into evidence states.
2. The Bayesian network represents component conditions and sensor evidence. Both inference methods consume the same observed states.
3. The agent compares expected costs across actions. It can rank missing observations by their expected effect on the decision.
4. Streamlit displays results from the Python modules. Evaluation writes metrics and figures independently of the dashboard.
