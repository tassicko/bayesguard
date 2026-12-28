# BayesGuard requirements analysis

## Purpose and users

The presenter needs a repeatable demonstration of Bayesian reasoning, including the effect of missing evidence. The examiner needs to distinguish a training example from an evaluation result and trace a displayed decision back to its probabilities and costs. A maintainer needs a fresh installation to work without the 531 MB of extracted signals.

The release is a public teaching simulation for one hydraulic test rig. It has no machinery connection, user accounts, uploads, external prediction service or production maintenance authority. V1 and V2 identify model families. Software release 1.0.0 includes both.

## Scope decisions

The baseline had six working views but required switching models and remembering the previous result. The existing evaluation download contained grouped statistics, so it could not preserve the example shown during a viva. The original install also included notebook and test packages in the dashboard environment.

The highest priority is a fair comparison. Both models must see the same physical channels even though they derive different features. The comparison must not use the hidden readings for its recommendations. The second priority is an export that identifies the release and scenario. Reset and a smaller runtime support repeated public demonstrations. Changing the model, refitting the data and claiming new performance are outside this release.

## Acceptance criteria

| ID | User requirement and acceptance check | Verification |
|---|---|---|
| F1 | Open any of 24 examples and inspect all four components and 14 condition states. Removing all four channels returns the priors. | Dashboard, exact and severity tests |
| F2 | Compare V1 and V2 without changing cycle, unavailable channels or acquisition cost. Cycle 1 without PS1 and PS2 should rank PS1 first in V1 and PS2 first in V2 at zero cost. | Model Comparison and test_release.py |
| F3 | Recompute actions and rank missing channels. With a fee of 100 in F2, neither model requests a reading. No unavailable channels means no acquisition. | Decision, information value and release tests |
| F4 | Download a scenario CSV with eight rows, one per component per model. Include the software version, example ID, masked channels, probabilities, action, cost, fee and recommended channel. Do not sum the repeated cycle-level net saving. | Chromium download and release tests |
| F5 | Inspect the graph and probability tables. Compare exact and sampled estimates, and distinguish numerical error from diagnostic accuracy. | Inference Lab, network and inference tests |
| F6 | Show grouped evaluation results independently of the active example. Support four dropout rates and both separation settings. | Evaluation view and dashboard tests |
| F7 | Reset to V1, cycle 1, no missing channels and zero fee without changing another session. | Two independent Streamlit test sessions |
| N1 | Launch on Python 3.11 with dashboard dependencies, bundled JSON and source files only. No UCI download, token or private configuration is required by the app. | Isolated Linux runtime and Streamlit health check |
| N2 | Keep the scenario in session memory. Cache the read-only fitted models across sessions. Display simulated units and label training examples. | Source review and session tests |
| N3 | Keep the original study reproducible. Changes to the dashboard must not alter the models, split, evaluation bundle or recorded metrics. | Release file diff and full test suite |
| N4 | A public visitor must be able to open the deployed app, see the release version and run F2 without signing in. | Separate public deployment smoke test |

## Constraints and residual risks

- The six original views remain available. The comparison adds a seventh view. Its fees are local to that view.
- The default model is V1. The two models' predicted costs are estimates under different distributions. Compare actual policy performance on the Evaluation screen.
- The 24 cycles are training examples. Grouped evaluation covers 1,874 development cycles. Independent rig validation remains open. Order effects and simulated losses limit real-world conclusions.
- Streamlit Community Cloud controls build time, sleeping, resource limits and account permissions. A successful local run does not establish public availability.
- Before a presentation, verify the hosted app and keep the [local instructions](presentation.md) available. For rollback, redeploy a tested revision on a separate branch without rewriting history.

## Recheck

Run `python -m pytest -q tests` after the [data preparation steps](reproducibility.md). The data-free smoke suite is `python -m pytest -q tests/test_dashboard.py tests/test_release.py` with the development dependencies. Follow [deployment checks](deployment.md) for N4.
