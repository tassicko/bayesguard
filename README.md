# BayesGuard

**Industrial fault diagnosis and maintenance decisions under uncertainty**

When a sensor goes offline, how much confidence should an operator place in a fault diagnosis? BayesGuard uses a Bayesian network to estimate the current condition of a hydraulic system's cooler, valve, pump and accumulator from the readings still available.

## Run the dashboard

From the repository root in a Python 3.11 virtual environment, run

```bash
python -m pip install -r requirements.txt
python -m streamlit run dashboard/app.py
```

Open the local URL printed by Streamlit, usually http://localhost:8501. The bundled simulation runs without the raw dataset. [Dashboard guide](docs/dashboard.md)

![Dashboard showing four fault probabilities and condition distributions](docs/dashboard.png)

## Research pipeline

 Feature extraction and [network structure](docs/architecture.md#diagnostic-network) verified on Linux with Python 3.11. Run `python -m src.parameters` after feature extraction to fit the [probability tables](docs/methodology.md#probability-estimation). [Exact inference](docs/methodology.md#exact-inference) is available.

After feature extraction, try `python -m src.exact_inference --TS4_mean 2 --FS1_mean 0` for hypothetical high temperature and low flow. Inputs are discrete bins (0, 1, 2). Omit missing sensors or run without arguments for prior fault probabilities.

Run `python -m src.benchmark_inference` to compare [likelihood weighting](docs/methodology.md#likelihood-weighting) with exact inference across all 256 evidence patterns.

Run `python -m src.decision_agent --TS4_mean 2 --FS1_mean 0` to compare continue, inspect and replace for each component under [simulated costs](docs/methodology.md#maintenance-decisions).

Run `python -m src.value_of_information --TS4_mean 2 --FS1_mean 0` to [rank missing readings](docs/methodology.md#value-of-information) by expected maintenance savings.

Read the [Step 13B validation audit](docs/refinement.md) before interpreting the perfect cooler score. V1 remains the default. The [V2 severity model](docs/severity.md) adds a separate maintenance simulation. Run `python -m src.severity --cycle 1 --missing PS1 PS2` after feature extraction. Reproduce the paired comparison with `python -m src.severity_evaluation`.

## From sensor readings to a decision

1. Extract evidence from one test cycle and omit unavailable sensors.
2. Estimate component fault probabilities using variable elimination and likelihood weighting.
3. Recommend the action with the lowest expected simulated cost. Rank missing readings by how much they could improve that decision.

This academic simulation covers current conditions only. It does not predict remaining useful life or control equipment.

## Getting started

```bash
git clone https://github.com/tassicko/bayesguard.git
cd bayesguard
python --version
python -m venv .venv
```

Use Python 3.11. Activate with `source .venv/bin/activate` on Linux or macOS, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Then install and verify the environment.

```bash
python -m pip install -r requirements.txt
python -m pip check
python -m pytest -q tests/test_environment.py
```

The 11 checks cover Python and dependency imports without requiring sensor data. Direct dependencies are pinned. For notebooks, select the `.venv` kernel in VS Code.

Follow the [dataset instructions](data/README.md) for the 2,205 cycles from UCI's hydraulic test rig.

Run `python -m src.preprocessing` to validate the input files and `python -m src.exploration` to reproduce the [sensor and label audit](docs/exploration.md). Run `python -m pytest -q tests` for the full test suite.

The final 441 cycles all have cooler code 100 (full efficiency). A chronological 80/20 split cannot evaluate cooler fault recall. See the [exploration notebook](notebooks/01_data_exploration.ipynb).

## Repository guide

| Path | Purpose |
| --- | --- |
| `data/` | Local raw and processed data |
| `notebooks/` | Exploration, preprocessing, network experiments and evaluation |
| `src/` | Reusable Python modules for inference and decisions |
| `dashboard/` | Streamlit interface and Plotly charts |
| `models/`, `results/` | Local model artifacts, metrics and figures |
| `tests/` | Pytest checks |
| `docs/` | [Architecture](docs/architecture.md), [evaluation plan](docs/methodology.md) and report |

The planned analysis stack includes pandas, NumPy, pgmpy, NetworkX and scikit-learn.

## Roadmap

Verify each step and link its commit in the corresponding issue before continuing.

1. [Set up the repository](https://github.com/tassicko/bayesguard/issues/1)
2. [Prepare the Python environment](https://github.com/tassicko/bayesguard/issues/2)
3. [Load the hydraulic dataset](https://github.com/tassicko/bayesguard/issues/3)
4. [Explore sensor readings and component labels](https://github.com/tassicko/bayesguard/issues/4)
5. [Prepare training and evaluation splits](https://github.com/tassicko/bayesguard/issues/5)
6. [Extract and discretize sensor features](https://github.com/tassicko/bayesguard/issues/6)
7. [Design the Bayesian network](https://github.com/tassicko/bayesguard/issues/7)
8. [Estimate priors and conditional probabilities](https://github.com/tassicko/bayesguard/issues/8)
9. [Implement exact inference](https://github.com/tassicko/bayesguard/issues/9)
10. [Implement approximate inference](https://github.com/tassicko/bayesguard/issues/10)
11. [Build the maintenance decision agent](https://github.com/tassicko/bayesguard/issues/11)
12. [Rank missing sensors by value of information](https://github.com/tassicko/bayesguard/issues/12)
13. [Evaluate diagnosis and missing-sensor robustness](https://github.com/tassicko/bayesguard/issues/13)
14. [Build the Streamlit dashboard](https://github.com/tassicko/bayesguard/issues/14)
15. [Verify reproducibility and finish the report](https://github.com/tassicko/bayesguard/issues/15)
