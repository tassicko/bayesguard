# Reproducing BayesGuard

## Verified environment

The full pipeline ran on Linux, CPython 3.11.18. The [Linux dependency snapshot](../requirements-linux-py311.txt) records all 88 package versions including the PDF renderer. Other platforms can use the two direct dependency lists below. Only Linux was verified.

Start in the repository root with an activated Python 3.11 environment as shown in the [README](../README.md).

```bash
python -m pip install -r requirements.txt -r requirements-report.txt
python -m pip check
python -m pytest -q tests/test_dashboard.py
```

The dashboard tests use the portable JSON bundle. For full evaluation, download the [original UCI ZIP](https://archive.ics.uci.edu/static/public/447/condition+monitoring+of+hydraulic+systems.zip). Check the [SHA-256 digest](../data/README.md) before extraction. Assuming the file is named hydraulic.zip in the repository root, run

```bash
python -m zipfile -e hydraulic.zip data/raw
python reproduce.py
python docs/report/build_report.py
```

The pipeline overwrites local derived data, fitted parameter tables and result CSVs. It keeps the committed split fixed and tests that it can be regenerated. The report builder writes [BayesGuard.pdf](report/BayesGuard.pdf). Tables and vector figures use local results. The narrative describes the published experiments and needs review if the design or inputs change.

## Output map

| Location | Contents |
|---|---|
| data/processed | Cycle summaries, discrete states and training thresholds |
| models/probabilities.csv | V1 probabilities and support counts |
| results/metrics/inference.csv | 3,840 exact versus sampled comparisons |
| results/metrics/diagnosis.csv and maintenance.csv | Original V1 test by dropout rate |
| results/metrics/grouped_cv*.csv | Development baselines with and without a ten-cycle exclusion |
| results/metrics/severity_cv.csv | 320 paired V1/V2 measurements |
| docs/report/reference.csv | 167 published aggregate rows checked by verify_results.py |

Run `python verify_results.py` separately to compare existing outputs. A failing comparison should be investigated before changing the reference. The check uses absolute and relative tolerances of 1e-8 and excludes elapsed time. To refresh the tracked demonstration bundle after a full run, use `python -m dashboard.bundle` and restart Streamlit. The regular reproduction command leaves the tracked demo unchanged.

## Verification record

The source baseline was [683dff0](https://github.com/tassicko/bayesguard/commit/683dff0682f292abfec9210df24ae3d844ab0ee3). A Git HTTPS certificate failure prevented a direct clone in the verification environment. The 39 required source, test, configuration, split and dashboard files were retrieved individually through GitHub at that commit into an empty directory. No previous generated results were copied into it.

- A new UCI download matched the recorded SHA-256. All 17 channels aligned by row count with 2,205 profile rows.
- A fresh environment passed dependency checks. All 81 tests passed with one upstream pgmpy StructureScore deprecation warning.
- The three processed files, probability table and ten non-timing result files matched the prior run byte for byte. Every non-timing field of inference.csv also matched. Rebuilding the dashboard produced identical JSON.
- The final aggregate comparison passed for 167 rows. The PDF contains eight pages and three generated comparison charts.

The experiments are deterministic under the recorded environment apart from timings and document metadata. They assess one hydraulic test rig. See the [recording-order audit](refinement.md) before interpreting the results.
