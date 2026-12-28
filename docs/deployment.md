# Streamlit Community Cloud

| Setting | Value |
|---|---|
| Repository | tassicko/bayesguard |
| Branch | main |
| Entry point | dashboard/app.py |
| Python | 3.11 |
| Runtime packages | dashboard/requirements.txt |
| Secrets | None |

The dashboard uses the read-only demo.json with two fitted models, 24 derived examples and grouped evaluation results. Source data, notebooks and a training job are unnecessary. Changes to main can update the hosted app. The root requirements file still supports local research and tests.

## Local rehearsal

From the repository root with Python 3.11 active, run

```bash
python -m pip install -r dashboard/requirements.txt
python -m pip check
python -m streamlit run dashboard/app.py
```

## Public acceptance

1. Connect the repository in [Community Cloud](https://share.streamlit.io/). Select the entry point and Python version above. Check build logs for unresolved packages.
2. Open the public app in a signed-out session. Confirm the release number and four component cards.
3. In Model Comparison choose cycle 1, hide PS1 and PS2, and keep the acquisition fee at zero. Check that V1 prioritizes PS1 and V2 prioritizes PS2.
4. Raise the fee to 100. Neither model should request a reading. Download the CSV and verify that it has eight data rows.
5. Reset the demo. Check the Evaluation view separately, with cycle controls disabled.

[Community Cloud deployment documentation](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) · [Dependency resolution](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies)
