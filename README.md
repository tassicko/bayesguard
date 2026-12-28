# BayesGuard

**Bayesian fault diagnosis and maintenance decisions under incomplete sensor evidence**

BayesGuard estimates the current condition of a hydraulic rig’s cooler, valve, pump and accumulator. It compares the simulated costs of continuing, inspecting and replacing each component, then estimates whether restoring a missing sensor would change the decision.

**[Open the live dashboard](https://bayesguard.streamlit.app/)** · [Academic report (PDF)](docs/report/BayesGuard.pdf) · [Presentation walkthrough](docs/presentation.md) · [Dashboard guide](docs/dashboard.md) · [Reproduce the experiments](docs/reproducibility.md) · [Reference results](docs/report/reference.csv)

![BayesGuard fault probabilities and severity distributions](docs/dashboard.png)

## Software release 1.0.0

[GitHub release v1.0.0](https://github.com/tassicko/bayesguard/releases/tag/v1.0.0) · [Release notes](CHANGELOG.md) · [Requirements analysis](docs/requirements.md) · [Streamlit deployment](docs/deployment.md)

For a quick demo, open **Model Comparison** on cycle 1. Mark PS1 and PS2 unavailable and leave the restoration cost at zero. V1 recommends restoring PS1 first, while V2 recommends PS2. Raise the cost to 100 simulated units and both models decline the extra reading. Download the scenario CSV or choose **Reset demo** to start again.

## Run the dashboard

Use Python 3.11. The portable dashboard includes 24 training examples. It runs without downloading the dataset.

```bash
git clone https://github.com/tassicko/bayesguard.git
cd bayesguard
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on Linux or macOS, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell.

```bash
python -m pip install -r requirements.txt
python -m pip check
python -m streamlit run dashboard/app.py
```

Open the local URL printed by Streamlit. In Scenario Simulator, select cycle 1 and mark PS1 and PS2 unavailable. Switch between V1 and V2 to compare recommendations. The Evaluation view reports grouped results separately from the demonstration cycles.

## What the experiments show

| Development metric with all readings | V1 joint network | V2 severity trees |
|---|---:|---:|
| Macro fault F1 | 84.63% | 94.53% |
| Exact severity accuracy | 65.29% | 82.99% |
| Mean simulated cost per cycle | 1,306.66 | 1,262.93 |

Both versions used the same five grouped development folds. V2 improved valve detection, but cooler severity accuracy fell and cooler maintenance cost rose. Recording order strongly predicts cooler condition. Independent rig runs are needed to establish generalization.

The [original V1 test](docs/evaluation.md) on 331 held-out cycles yielded 84.20% macro F1. V2 was developed after that evaluation and has no independent confirmation set. The application is an academic simulation. It does not operate machinery, predict remaining life or estimate actual financial savings.

## Explore the research

- [Dataset and checksum](data/README.md) and [sensor audit](docs/exploration.md)
- [V1 graph](docs/architecture.md), [inference, decisions and sensor valuation](docs/methodology.md)
- [Leakage audit and baseline comparison](docs/refinement.md) and [V2 comparison](docs/severity.md)
- [Experiment notebooks](notebooks), [source modules](src) and [tests](tests)

To reproduce the analysis, extract the UCI archive into `data/raw` and run `python reproduce.py`. See the [verification record](docs/reproducibility.md) for report generation, optional steps and limitations.

## Milestones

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
    - [13B · Validation audit](https://github.com/tassicko/bayesguard/issues/16)
    - [13C · Severity models](https://github.com/tassicko/bayesguard/issues/17)
14. [Build the Streamlit dashboard](https://github.com/tassicko/bayesguard/issues/14)
15. [Verify reproducibility and finish the report](https://github.com/tassicko/bayesguard/issues/15)
