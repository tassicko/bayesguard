# BayesGuard presentation guide

## Before class · Windows PowerShell

Install [Git for Windows](https://git-scm.com/downloads/win) and [Python 3.11](https://www.python.org/downloads/windows/) with the Python launcher. Open PowerShell in the folder where you want the repository. Run these commands once, with internet access.

```powershell
git --version
py -3.11 --version
git clone https://github.com/tassicko/bayesguard.git
cd bayesguard
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q tests/test_dashboard.py
```

Expect three dashboard tests to pass. The commands use the virtual environment directly. The Streamlit front end includes 24 training examples and both fitted models. You can present without downloading UCI data or retraining.

## Start the presentation

Open PowerShell inside the cloned bayesguard folder and run the following command.

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

Keep the terminal running. Open the Local URL printed by Streamlit, usually [localhost:8501](http://localhost:8501). Press Ctrl+C in PowerShell to stop. On later visits, repeat only the launch command.

## Three-minute demonstration

Open with “When a sensor drops out, can we still diagnose a hydraulic fault and decide which reading is worth restoring?”

| Time | Screen | What to demonstrate |
|---|---|---|
| 0:00 | Overview | Choose V1 and cycle 1 with all channels available. Explain the four component fault probabilities. |
| 0:25 | Bayesian Network | Show a sensor’s parents and probability table. V1 uses a joint network. V2 uses four severity trees. |
| 0:50 | Inference Lab | Change 100 samples to 10,000. Compare likelihood weighting with exact inference. Sampling error varies with the seed. |
| 1:15 | Scenario Simulator | Mark PS1 and PS2 unavailable. Leave acquisition cost at zero. V1 prioritizes PS1 (28.15 simulated units saved). Switch to V2 and it prioritizes PS2 (61.98). Raise the fee to 100 and neither reading pays for itself. |
| 2:00 | Decision Center | Show how continuing, inspecting and replacing have different expected costs. The agent picks the minimum for each component. |
| 2:30 | Evaluation | Use 0% dropout with the ten-cycle exclusion off. Compare V1 macro fault F1 of 84.63% with V2 at 94.53%. Change dropout to 50% and compare 71.92% with 84.57%. |

Close with “These scores come from five grouped development folds on one rig. The live examples illustrate the software, and all costs are simulated. We still need independent rig data.”

Keep the [dashboard screenshot](dashboard.png) and [report](report/BayesGuard.pdf) available as backups.
