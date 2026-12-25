# Evaluation plan

Reserve evaluation cycles before learning transformations or probability tables. Record split IDs, seeds and training thresholds. Use identical evidence masks for both inference methods, omitting missing observations.

At 0%, 10%, 30% and 50% missing sensors, report per-component precision, recall, F1, Brier score and calibration. Compare likelihood weighting with variable elimination using posterior error and runtime. Compare average simulated cost with a fixed maintenance rule under the same cost assumptions.
