# Evaluation plan

Reserve evaluation cycles before learning transformations or probability tables. Record split IDs, seeds and training thresholds. Use identical evidence masks for both inference methods, omitting missing observations.

At 0%, 10%, 30% and 50% missing sensors, report per-component precision, recall, F1, Brier score and calibration. Compare likelihood weighting with variable elimination using posterior error and runtime. Compare average simulated cost with a fixed maintenance rule under the same cost assumptions.

## Fixed evaluation split

Run `python -m src.splits` after extracting the UCI files. Use [splits.csv](../data/splits.csv) to join cycle IDs to partitions. Group IDs encode labels and must never enter the feature matrix.

| Partition | Cycles | Condition combinations |
| --- | ---: | ---: |
| Training | 1,552 | 88 |
| Validation | 322 | 28 |
| Test | 331 | 28 |

The last 441 cycles contain only healthy cooler readings. To evaluate all classes, keep every occurrence of the same four-component condition tuple together, including repeated runs. This measures generalization to unseen combinations on the same rig. It does not measure future performance or remove all dependence between adjacent cycles.

Seed 42 generates 40,000 candidate assignments targeting 70/15/15. Reject missing classes, minimize squared deviations in overall and per-class shares, then refine by moving whole groups. Only labels guide allocation. Each class share falls within four percentage points of its target.

Fit bins, transformations and network parameters on training IDs only. Use validation for selection and reserve test IDs for final reporting. No transformations are fitted during splitting.

## Sensor evidence

Run `python -m src.feature_extraction` from the repository root. The command writes features.csv, states.csv and thresholds.json to the ignored data/processed directory.

For each channel and cycle, compute mean level, population standard deviation and range. These summarize level, variability and extremes across different sampling rates. Ignore nonfinite samples. Spread requires two readings. Missing evidence stays null and should be omitted during inference.

Fit the one-third and two-thirds quantiles separately per feature on training cycles. Drop duplicate cuts and cuts at the maximum. Codes start at 0 and increase above each cut. Equality stays in the lower bin. FS1_range has one usable cut (20.003), so it has two states. The other 50 features have three each. These codes describe relative measurements, not fault severity.

Reuse the saved JSON with `transform` for new cycles. Recompute thresholds only when refitting. The 51 summaries are candidates for network design. Multiple summaries from one sensor can be highly correlated.

## Probability estimation

After feature extraction, run `python -m src.parameters` to regenerate `models/probabilities.csv` locally. Use `model, report = fit_network()` from `src.parameters` for a checked pgmpy network and the same probability table. The state column uses UCI codes for components and bin codes for sensors. Blank parent fields indicate unrelated components.

The default is Laplace smoothing. For each state, add one to its training count and divide by the total observed count plus the number of possible states. Apply this separately to each parent configuration. Missing sensor values are excluded only from the affected table. Support is the total observed count before smoothing.

| Component | Healthy code | Training count | Smoothed prior |
| --- | ---: | ---: | ---: |
| Cooler | 100 | 513 | 33.05% |
| Valve | 100 | 802 | 51.61% |
| Pump | 0 | 884 | 56.91% |
| Accumulator | 130 | 421 | 27.12% |

These priors describe the 1,552 training cycles. Field failure rates may differ. Six of 123 parent configurations have zero support (one for FS1, two for PS1 and three for PS2). Each receives a uniform distribution over the three sensor states. Flag those rows when interpreting results because no observations informed their relative probabilities.

## Exact inference

Call `posterior(model, evidence)` from `src.exact_inference` to get each component's distribution over UCI codes. Supply observed sensor bins only. Omitted keys, None, NaN and pandas NA indicate missing readings. A zero is an observed low bin. Each unobserved sensor is a leaf whose probabilities sum to one.

The NumPy implementation restricts the observed tables to their supplied states, aligns axes by component and eliminates each non-query component by multiplying its factors and summing over its states. Normalizing the remaining weights yields the posterior. With no evidence, the result equals the priors. Fault probability is one minus the probability of the healthy code.

### Worked example

In the four-cycle synthetic test, the smoothed cooler priors in code order (3, 20, 100) are (3/7, 2/7, 2/7). For temperature bin 2 the likelihoods are (3/5, 1/4, 1/4). Multiplication gives (9/35, 1/14, 1/14). Dividing by their sum, 2/5, gives (9/14, 5/28, 5/28). The combined fault probability is 23/28.

Run `python -m pytest -qs tests/test_exact.py` after feature extraction to compare against pgmpy across all 256 patterns (three bins or missing for each of four sensors). This checks numerical correctness. Predictive accuracy and calibration require separate evaluation.

## Likelihood weighting

Run `python -m src.benchmark_inference` after feature extraction. The command saves individual runs in `results/metrics/inference.csv`. Use `likelihood_weighting(model, evidence, samples=10000, seed=42)` from `src.approximate_inference` for component distributions and effective sample size.

Draw the four root states independently from their fitted priors. For each draw, multiply the likelihoods of observed sensor states given the sampled parents. Missing sensor leaves integrate out. Normalize the weights and sum them by component state. Effective sample size is the reciprocal of the sum of squared normalized weights. Concentrated weights reduce it.

### Comparison with exact inference

One Linux Python 3.11 run covered all 256 evidence patterns at each budget with seeds 0 through 4. Each pattern has equal weight regardless of how often it occurs in practice. Errors are absolute differences from exact inference across 14 state probabilities, expressed in percentage points. The maximum is the largest individual error over all patterns, states and seeds for that budget.

| Samples | Mean error | Maximum error | Median runtime (ms) | Median effective size |
| ---: | ---: | ---: | ---: | ---: |
| 100 | 6.20 | 63.46 | 0.120 | 14.6 |
| 1,000 | 1.88 | 21.20 | 0.191 | 139.7 |
| 10,000 | 0.56 | 5.48 | 1.093 | 1,380.5 |

Exact inference took a median 0.168 ms across 256 queries. Each method was warmed up before timing. Timings exclude fitting and file access and will vary by machine. Use exact inference by default on this small graph. Sampling illustrates convergence and the risk of concentrated weights. This experiment measures numerical agreement, not accuracy against labeled faults.

## Maintenance decisions

Run `python -m src.decision_agent --TS4_mean 2 --FS1_mean 0` after feature extraction. Omit unavailable readings. The agent uses exact inference and returns one decision per component. It assumes additive costs and no shared downtime or resource constraints. This is a classroom simulation with arbitrary cost units. It has no authority to control equipment.

### Default assumptions

The UCI labels describe condition. The following loss values and severity mapping are modeling choices, independent of the measured data.

| Severity | Cooler | Valve | Pump | Accumulator | Loss |
| --- | --- | --- | --- | --- | ---: |
| Healthy | 100 | 100 | 0 | 130 | 0 |
| Mild | 20 | 90 | 1 | 115 | 500 |
| Severe | — | 80 | 2 | 100 | 1,200 |
| Near failure | 3 | 73 | — | 90 | 2,000 |

Let L be the sum of each state's loss multiplied by its posterior probability. Continue costs L. Inspect assumes inspection with minor corrective work, costing 100 plus 35% of L. Replace costs 700 and removes the modeled loss for this decision period. Choose the lowest expected cost before rounding. For ties within 1e-9 units the order is continue, inspect, replace. The Decision object exposes all tied actions.

For a cooler with 50% healthy, 30% reduced efficiency and 20% near failure, L = 0.3 × 500 + 0.2 × 2,000 = 550. Inspect costs 292.5 and wins over continuing at 550 or replacing at 700.

Inspection costs at most 520 for the pump, so the default policy never replaces it. Test alternative assumptions by passing a Costs object. For example, an entirely severe pump state makes replacement cheaper if the inspection leaves 60% of the loss.

```python
from src.decision_agent import Costs, decide, recommend
from src.parameters import fit_network

model, _ = fit_network()
choices = recommend(model, {"TS4_mean": 2, "FS1_mean": 0})
print(choices["cooler"])
print(decide("pump", {0: 0, 1: 0, 2: 1}, Costs(residual=0.60)))
```

For later evaluation, use state_costs with the actual label only after choosing the action from sensor evidence. Sum the four selected costs to compare policies on a cycle.

## Value of information

Run `python -m src.value_of_information --TS4_mean 2 --FS1_mean 0` after feature extraction. The agent considers one additional discrete reading from a missing network sensor. It assumes the current state persists while the reading is acquired.

1. Sum the minimum expected costs across all four components using current evidence.
2. For each missing sensor, use pgmpy variable elimination to predict its three bin probabilities given the evidence. This preserves dependencies between hidden components.
3. For each possible bin, add that observation and reselect the cheapest actions. Average the resulting costs using the predicted bin probabilities.
4. Subtract the average from the current cost to get the gross value of information. Subtract the acquisition fee for net value. Rank by descending net value, then sensor name. Skip acquisition if no net value exceeds the numerical tolerance of 1e-8 units.

Fees default to zero. This is a one-reading comparison. Two individually unhelpful readings could still be valuable together.

### Worked simulation

High TS4 and low FS1 give a baseline expected cost of 1,863.35 simulated units. The middle PS1 bin has a predicted probability of 6.86% and changes the cooler action from replace to inspect. Averaging across PS1 outcomes gives 1,861.67 units, a saving of 1.68 before fees. Every PS2 outcome preserves all actions, so its gross value is zero.

```python
from src.parameters import fit_network
from src.value_of_information import rank_sensors, best_sensor

model, _ = fit_network()
evidence = {"TS4_mean": 2, "FS1_mean": 0}
ranked = rank_sensors(model, evidence, fees={"PS1_mean": 2.0})
print(best_sensor(ranked))  # None because the fee exceeds the expected saving
```
