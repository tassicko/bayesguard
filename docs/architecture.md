# BayesGuard architecture

This page describes V1. See [V2 severity models](severity.md) for the alternative design.

1. Preprocessing aligns sensor rows by cycle. Feature extraction converts each signal into evidence states.
2. The Bayesian network represents component conditions and sensor evidence. Both inference methods consume the same observed states.
3. The agent compares expected costs across actions. It can rank missing observations by their expected effect on the decision.
4. Streamlit displays results from the Python modules. Evaluation writes metrics and figures independently of the dashboard.

## Diagnostic network

Run `python -m src.bayesian_network` after feature extraction. The graph describes how observed measurements depend on component states. Arrows represent modeling assumptions. The data alone cannot establish causality.

```mermaid
flowchart TD
    C[Cooler] --> T[TS4 mean]
    C --> F[FS1 mean]
    C --> P[PS1 mean]
    C --> S[PS2 standard deviation]
    V[Valve] --> F
    V --> S
    L[Pump leakage] --> F
    L --> P
    A[Accumulator] --> P
    A --> S
```

### Evidence selection

I screened 51 discrete summaries on 1,552 training cycles. The design uses one summary per selected channel to limit redundant evidence. It excludes virtual cooling efficiency and power signals because they could act as direct proxies for cooler condition. Three parents per measurement is the maximum here to limit sparse tables.

| Evidence | Reason for the parent set | Observed parent combinations |
|---|---|---:|
| TS4 mean | Temperature tracks cooling performance. After conditioning on cooler state, each remaining component contributes less than 0.019 nats. | 3/3 |
| FS1 mean | Pump leakage and valve switching affect delivered flow. Cooler state adds information about operating temperature. | 35/36 |
| PS1 mean | Mean pressure varies with accumulator pressure, pump leakage and cooling condition. | 34/36 |
| PS2 standard deviation | Pressure fluctuations vary with switching, accumulator condition and cooling. | 45/48 |

Each included component has a higher conditional mutual information score than any omitted component for that measurement. The audit conditions on the other parents and reports empirical scores in nats. These are descriptive estimates from repeated cycles. The six unobserved parent configurations require explicit smoothing in Step 08.

### Independence assumptions and risks

The joint distribution factors into four independent component priors and four sensor likelihoods given their respective parents. This permits previously unseen condition combinations. Observing flow can make valve and pump dependent through their shared child.

The graph implies stronger independence than the training data supports. Valve and pump have 0.2500 nats of mutual information before observing sensors. The experimental schedule and grouped split may contribute to that association. Even given all four conditions, PS1 and PS2 retain 0.1263 nats of shared information. Treating both as independent evidence may produce overconfident probabilities.

Compare calibration and Brier score with and without PS2 on validation cycles before final testing. The accumulator depends entirely on pressure evidence in this graph. With both pressure channels missing, its posterior returns to its prior.
