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
