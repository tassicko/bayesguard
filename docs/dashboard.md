# Presenting BayesGuard

The default V1 joint network and experimental V2 severity trees use the same four physical channels. Choose a model and cycle in the sidebar. Remove a channel to hide all of its features. V1 uses three-bin sensor evidence. V2 uses component-specific continuous summaries that are discretized at inference time.

1. **Overview** shows current fault risks and the probability of each severity. Expand the table to see all 14 UCI states.
2. **Bayesian Network** shows the graph and probability tables. V2 has a separate tree for each component. Grey evidence nodes indicate unavailable channels.
3. **Inference Lab** compares exact probabilities with likelihood weighting. Vary sample count and seed. Single-call timings fluctuate by machine.
4. **Decision Center** compares the simulated costs of continuing, inspecting and replacing. Select a component to examine its expected loss.
5. **Scenario Simulator** lets you remove and restore readings. Try cycle 1 with PS1 and PS2 unavailable, compare V1 with V2, then raise the acquisition cost to 500 units. A channel is recommended only if net savings are positive. Remove all four channels to recover the priors.
6. **Evaluation** compares the two models across identical grouped development folds. Change the dropout rate and ten-cycle exclusion setting. The download includes both models. Cycle selection and simulated outages do not affect these scores.

## Compare both models

Open **Model Comparison**, select cycle 1 and mark PS1 and PS2 unavailable. With a zero fee, V1 prefers PS1 and V2 prefers PS2. At a fee of 100 units neither reading is worthwhile. Download the eight-row scenario CSV to preserve the decision, model, release and outages. The net saving belongs to the entire cycle and is repeated for convenience.

Use **Reset demo** to return to cycle 1, V1, full evidence and a zero restoration fee. Evaluation filters are independent.

## Evidence and reproducibility

The portable JSON contains fitted tables, selected features for every 65th training row (24 examples) and aggregate metrics. It includes no raw waveforms. Examples are in-sample and intended only for demonstrations. The evaluation chart uses 1,874 development cycles and excludes the original 331 test cycles. [Comparison design and limitations](severity.md)

Source: Helwig, Pignanelli and Schütze, [Condition Monitoring of Hydraulic Systems](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The project transforms sensor traces into summary features, discrete bins and model estimates.

To regenerate the bundle after setting up the [dataset](../data/README.md), run these commands in order.

```bash
python -m src.feature_extraction
python -m src.severity_evaluation
python -m dashboard.bundle
python -m pytest -q tests/test_dashboard.py
```

Restart the dashboard after regenerating the bundle to clear cached tables. All recommendations are simulated and the dashboard has no connection to equipment.
