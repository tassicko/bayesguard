# Held-out hydraulic diagnosis

The four-sensor network reached **0.842 macro F1** on 331 cycles from 28 unseen condition combinations. The test uses the same hydraulic rig as training. Performance on other machines and future time periods remains unknown.

## Model selection and scoring

On 322 validation cycles the four-sensor network had mean Brier score 0.12155 and expected calibration error (ECE) 0.09460. Omitting PS2 gave 0.12212 and 0.10803. We kept PS2 for its slightly lower mean Brier score despite a worse accumulator Brier score (0.221 versus 0.192). These small differences do not establish statistical significance.

Exact inference flags a fault when its posterior probability reaches 0.5. Each sensor drops independently with probability p. For each cycle, a particular mask with k missing readings has weight p^k × (1−p)^(4−k). We enumerate all 16 masks and skip zero weights. The same observations feed all policies. This models random outages, excluding correlated and fault-dependent failures.

Pool weighted confusion counts before computing each component's precision, recall and F1. Brier score averages squared probability errors. ECE weights the absolute gap between mean predicted fault probability and observed fault frequency in ten equal-width bins by bin frequency. Lower is better for both. Macro results average the four components equally.

| Dropout | Precision | Recall | F1 | Brier | ECE |
|---|---:|---:|---:|---:|---:|
| 0% | 0.8435 | 0.8423 | 0.8420 | 0.1102 | 0.1094 |
| 10% | 0.8329 | 0.8291 | 0.8293 | 0.1189 | 0.0881 |
| 30% | 0.8140 | 0.7785 | 0.7892 | 0.1397 | 0.0631 |
| 50% | 0.7959 | 0.7025 | 0.7236 | 0.1643 | 0.0529 |

Lower ECE with missing readings coincides with worse Brier score and recall. At 50% dropout valve recall falls to 43.2% and pump recall to 50.4%. Accumulator F1 rises as predictions favor the majority fault class (71.6% prevalence).

## Simulated cost per cycle

After each action is chosen, score it against the true condition using the [same loss table](methodology.md#maintenance-decisions) and sum across components. The fixed rule inspects at fault probability ≥ 0.5 and continues otherwise. The second baseline always inspects all four components.

| Dropout | Agent | Fixed rule | Inspect all |
|---|---:|---:|---:|
| 0% | 1282.25 | 1565.97 | 1410.35 |
| 10% | 1293.61 | 1568.52 | 1410.35 |
| 30% | 1319.69 | 1603.98 | 1410.35 |
| 50% | 1347.75 | 1673.67 | 1410.35 |

With complete readings the agent costs 18.1% less than the fixed rule and 9.1% less than inspecting all components. Savings depend on the assumed losses and inspection effectiveness. No real maintenance expenditures were measured.

## Per-component results

Run `python -m src.evaluation` to regenerate validation.csv, diagnosis.csv and maintenance.csv under results/metrics. See the [inference benchmark](methodology.md#comparison-with-exact-inference) for runtime and sampling error.

| Dropout | Component | Precision | Recall | F1 | Brier | ECE |
|---|---|---:|---:|---:|---:|---:|
| 0% | cooler | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0018 |
| 0% | valve | 0.6359 | 0.6882 | 0.6610 | 0.1986 | 0.1752 |
| 0% | pump | 0.9930 | 0.9045 | 0.9467 | 0.0335 | 0.0717 |
| 0% | accumulator | 0.7449 | 0.7764 | 0.7603 | 0.2087 | 0.1890 |
| 10% | cooler | 0.9805 | 0.9985 | 0.9894 | 0.0106 | 0.0126 |
| 10% | valve | 0.6156 | 0.6638 | 0.6388 | 0.2091 | 0.1212 |
| 10% | pump | 0.9874 | 0.8543 | 0.9160 | 0.0512 | 0.0661 |
| 10% | accumulator | 0.7482 | 0.7997 | 0.7731 | 0.2047 | 0.1524 |
| 30% | cooler | 0.9321 | 0.9845 | 0.9576 | 0.0407 | 0.0241 |
| 30% | valve | 0.5958 | 0.5713 | 0.5833 | 0.2257 | 0.0729 |
| 30% | pump | 0.9833 | 0.7026 | 0.8196 | 0.0930 | 0.0609 |
| 30% | accumulator | 0.7446 | 0.8557 | 0.7963 | 0.1996 | 0.0946 |
| 50% | cooler | 0.8704 | 0.9598 | 0.9129 | 0.0819 | 0.0347 |
| 50% | valve | 0.5944 | 0.4316 | 0.5001 | 0.2375 | 0.0646 |
| 50% | pump | 0.9844 | 0.5040 | 0.6667 | 0.1400 | 0.0583 |
| 50% | accumulator | 0.7344 | 0.9146 | 0.8147 | 0.1978 | 0.0538 |
