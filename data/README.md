# Hydraulic test rig data

Download [Condition Monitoring of Hydraulic Systems](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems) from UCI. Extract the archive so that `profile.txt` and the 17 sensor text files sit directly in `data/raw/`.

Keep the original row order. Each row represents one cycle, and sample counts differ across sensors. Check that each file contains 2,205 cycles before joining by row. Keep the stability flag separate from the four component labels.

Write derived tables to `data/processed/`. Both directories are excluded from Git except for placeholders.

[Direct UCI ZIP](https://archive.ics.uci.edu/static/public/447/condition+monitoring+of+hydraulic+systems.zip) · SHA-256 `24128aad2ee45eea7e6b63ebbd9992cdf25d0483a2cebefbfc13bc69079af1f2`

Run `python -m src.preprocessing` from the repository root. Cycle IDs are one-based row positions. Shape checks cannot detect reordered rows. Each sensor is read separately to limit memory use.

## Attribution

Helwig, N., Pignanelli, E. and Schütze, A. (2015). [Condition monitoring of hydraulic systems](https://doi.org/10.24432/C5CW21). UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Derived materials include cycle splits, features, probability tables and evaluation summaries. The dataset license applies to the dataset. No separate software license has been selected.
