# V2 severity model and maintenance decisions

V2 predicts all 14 condition states across four components. Its mean fault F1 improved from 84.63% to 94.53% on the same development folds. Maintenance costs fell less sharply because finding a fault and estimating its severity are different tasks.

## Reproduce

Run after [feature extraction](methodology.md#sensor-evidence) from the repository root.

```bash
python -m src.severity_evaluation
python -m src.severity --cycle 1 --missing PS1 PS2
python -m pytest -q tests
```

The first command writes 320 fold-level measurements to results/metrics/severity_cv.csv. The second is a demonstration fitted on all 1,874 development cycles, including the displayed cycle. Use the grouped evaluation for performance estimates. Neither command scores the original 331 test cycles.

## What the agent sees

Each component has a tree-augmented Naive Bayes classifier with the original UCI severity codes. Within each training fold, V2 selects one continuous summary per physical channel by mutual information with severity. Candidates are the cycle mean, population standard deviation, range and 60 one-second means. Discretization uses up to six training quantile bins. A maximum spanning tree connects predictors using conditional mutual information given severity. Add-one smoothing covers every state and parent configuration.

The exact engine sums the joint probability table over all missing features, including hidden parents of observed features. A separate likelihood-weighting sampler draws severity and missing bins in tree order. It returns a probability distribution and effective sample size. The input is a row of continuous summaries from the candidate extractor. V1's three-bin evidence cannot be reused.

```python
from src.severity import analyze, fit_development

trees, features = fit_development()
row = features.loc[1]
report = analyze(trees, row, missing=["PS1", "PS2"], fees={"PS1": 5})
print(report["severity"], report["decisions"], report["next_sensor"])
visible = row.filter(regex="^(TS4|FS1)_")
sampled, effective_size = trees["valve"].sample(visible, samples=20000, seed=42)
```

Each posterior feeds the [same decision rule](methodology.md#maintenance-decisions) as V1. Hiding a channel removes every summary from it. Sensor ranking adds the expected reduction in cost from each component's selected summary and subtracts the physical channel fee once. Nonpositive net savings yield no acquisition. This assumes additive component losses and a policy that only uses its selected summary for each component. The four trees do not represent a joint probability of simultaneous faults.

## Paired five-fold results

Both versions use the same 116 development condition groups, held-out folds, complete-cycle inputs, simulated losses and 16 physical channel masks. At each dropout probability the masks receive exact independent-outage weights. The threshold for a fault is 0.5. Severity accuracy uses the most likely original code. Scores average components and folds equally. Cost sums all four actions per cycle against the actual labels, then averages folds. It excludes optional acquisition fees.

| Dropout | V1 fault F1 | V2 fault F1 | V1 severity accuracy | V2 severity accuracy | V1 cost | V2 cost |
|---|---:|---:|---:|---:|---:|---:|
| 0% | 84.63% | 94.53% | 65.29% | 82.99% | 1306.66 | 1262.93 |
| 10% | 82.86% | 93.52% | 62.99% | 81.69% | 1312.21 | 1270.26 |
| 30% | 77.96% | 90.08% | 58.24% | 76.89% | 1328.58 | 1283.52 |
| 50% | 71.92% | 84.57% | 52.92% | 68.93% | 1349.21 | 1303.22 |

With full evidence, binary Brier score fell from 0.1202 to 0.0465 and ten-bin expected calibration error fell from 0.1604 to 0.0650. These metrics describe fault probabilities only. After excluding training cycles within ten positions of each held-out cycle, macro F1 was 83.25% for V1 and 94.79% for V2.

| Component | V1 fault F1 | V2 fault F1 | V1 severity accuracy | V2 severity accuracy | V1 cost | V2 cost |
|---|---:|---:|---:|---:|---:|---:|
| Cooler | 97.84% | 99.61% | 96.24% | 88.05% | 341.31 | 383.75 |
| Valve | 65.96% | 99.54% | 51.46% | 99.20% | 310.16 | 242.44 |
| Pump | 95.01% | 94.17% | 86.25% | 85.23% | 189.37 | 182.57 |
| Accumulator | 79.73% | 84.81% | 27.19% | 59.48% | 465.83 | 454.18 |

V2 reduced simulated cost in four of five full-evidence folds. In fold 2, cost rose from 1,398.10 to 1,493.11 units per cycle. The average improvement relies heavily on the valve. Cooler severity accuracy fell despite excellent binary detection, and accumulator severity accuracy remains low. Keep V1 available as the default comparator and use V2 as a simulation candidate. These are development results after repeated experimentation. The [recording-order concern](refinement.md) remains. Independent rig runs are needed to establish generalization.
