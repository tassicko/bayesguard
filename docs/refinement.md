# Step 13B · How reliable is the perfect cooler score?

The original 331-cycle test gave V1 a cooler F1 of 1.000. Across five development folds its cooler F1 ranged from **0.936 to 1.000**, averaging **0.978**. A diagnostic using only the nearest training cycle number achieved **0.940**. The rig schedule makes this task unusually predictable. Do not extrapolate to new machines.

## Audit and protocol

- We excluded the original test partition throughout this comparison. The development pool contains 1,874 training and validation cycles covering 116 combinations of four component conditions. GroupKFold holds out each combination once. All five folds contain both fault classes for each component.
- The input whitelist contains only TS4, FS1, PS1 and PS2. We recomputed V1's four summaries from the raw files and matched the saved continuous values. No development rows duplicated all four continuous summaries exactly. No direct target field, stability flag, group ID or cycle ID enters a diagnostic classifier.
- The split uses labels to define groups. All bin thresholds, feature rankings, dependency trees and model parameters are fitted inside each training fold. V1's structure was previously designed with some of these data. The original test results also motivated this analysis. These are exploratory comparisons with no fresh confirmation set.
- Cooler codes 3, 20 and 100 occupy successive blocks in the development rows. The ID control copies the nearest training label by original row distance. It also reaches 0.909 accumulator F1. It is excluded from model selection.
- The sensitivity run removes training rows within ten original positions of any held row. It retains 1,120–1,284 training rows per fold and keeps the same holdouts. ID-only cooler F1 stays high (0.935). A gap cannot eliminate long operating blocks. A new rig or independently reordered experimental runs would be stronger evidence.

## Comparison

Each fold averages binary fault metrics equally over four components. The table reports means over five folds and sample standard deviations for F1. Lower Brier and ten-bin expected calibration error (ECE) are better. The gap column is a sensitivity check with refitting. It is not a second independent test.

| Model | F1 | Fold SD | Brier | ECE | F1 with gap |
|---|---:|---:|---:|---:|---:|
| V1 | .8463 | .0578 | .1202 | .1604 | .8325 |
| V1 without TS4 | .8166 | .0572 | .1395 | .1867 | .7970 |
| TAN with fixed summaries | .8604 | .0420 | .1306 | .1574 | .8300 |
| V2 TAN | .9106 | .0739 | .0733 | .0927 | .9351 |
| Categorical Naive Bayes | .9225 | .0642 | .0577 | .0792 | .9041 |
| Decision tree | .9358 | .0410 | .0603 | .0712 | .9349 |
| Random forest | .9342 | .0382 | .0592 | .0798 | .9218 |

| Component | V1 F1 | V2 F1 | V1 ECE | V2 ECE |
|---|---:|---:|---:|---:|
| Cooler | .9784 | .9853 | .0307 | .0200 |
| Valve | .6596 | .9880 | .2466 | .0196 |
| Pump | .9501 | .9092 | .0744 | .0561 |
| Accumulator | .7973 | .7600 | .2899 | .2749 |

### What changed

V1 keeps its three-bin structure. Its cooler F1 with TS4 alone is .9514 and without TS4 is .9377. Other signals also capture rig conditions. The complete V1 network uses all four sensors.

V2 fits a separate tree-augmented Naive Bayes (TAN) classifier per binary component. For each channel, choose one of 60 one-second means, whole-cycle mean, spread or range by training mutual information with the fault indicator. Use six quantile bins. Connect predictors by a maximum spanning tree weighted by conditional mutual information given the fault indicator. Orient the tree from TS4 and use add-one smoothing. The fixed-summary TAN comparison uses the same six-bin approach on V1's summaries. The three conventional baselines use the same selected bins as V2, with a 10-sample minimum leaf for the tree and 100 trees with five-sample minimum leaves for the forest.

All five folds selected the 9–10 second pressure windows and the 10–11 second flow window for valve detection. This consistent timing explains why full-cycle summaries can lose signal. Naive Bayes also performs well, so extra dependencies alone cannot claim the gain. The decision tree has the highest standard-fold mean F1. Differences between close scores are not evidence of statistical superiority.

**Keep V1 for maintenance decisions.** V2 improves valve detection but loses pump and accumulator F1 in standard folds. Its accumulator calibration remains weak. V2 produces binary predictions with complete inputs, while the decision and information-value modules require severity distributions and missing-sensor inference. Preserve the two evaluations separately.

## Reproduce

After Step 06, run the following from the repository root.

```bash
python -m src.refinement
python -m src.refinement --gap 10
python -m pytest -q tests
```

Each run writes grouped_cv, selected_features and development_predictions CSV files under results/metrics. The second run appends _gap10 to each stem. Open the [comparison notebook](../notebooks/05_grouped_validation.ipynb) for fold variation and reliability plots. [Original evaluation](evaluation.md) · [Issue 16](https://github.com/tassicko/bayesguard/issues/16)
