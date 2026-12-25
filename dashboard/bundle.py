"""Rebuild a portable demonstration from local fitted models, without raw signals."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pgmpy.factors.discrete import TabularCPD

from src.bayesian_network import PARENTS, build_network
from src.evaluation import OUT
from src.parameters import STATES, fit_network
from src.preprocessing import RAW
from src.severity import SeverityTree, fit_development
from src.splits import MANIFEST

FILE = Path(__file__).with_name("demo.json")


def export():
    model, _ = fit_network()
    trees, x = fit_development()
    ids = pd.read_csv(MANIFEST, index_col=0).query("split == 'train'").index[::65]
    states = pd.read_csv(RAW.parent / "processed/states.csv", index_col=0)
    chosen = sorted({c for tree in trees.values() for c in tree.columns})
    cases = {str(i): {"v1": states.loc[i, list(PARENTS)].to_dict(),
                      "v2": x.loc[i, chosen].to_dict()} for i in ids}
    v2 = {name: dict(codes=t.codes, columns=t.columns, cuts=t.cuts, parents=t.parents,
                     tables={k: v.tolist() for k, v in t.tables.items()}, prior=t.prior.tolist())
          for name, t in trees.items()}
    cv = pd.read_csv(OUT / "severity_cv.csv")
    metrics = ["precision", "recall", "f1", "brier", "ece", "severity_accuracy", "cost"]
    means = cv.groupby(["gap", "dropout", "model", "component"])[metrics].mean().reset_index()
    bundle = dict(cases=cases, v1={t.variable: t.get_values().tolist() for t in model.get_cpds()},
                  v2=v2, evaluation=means.round(8).to_dict("records"))
    FILE.write_text(json.dumps(bundle, separators=(",", ":"), allow_nan=False) + "\n")
    loaded, restored, _, _ = load()
    for name in trees:
        np.testing.assert_allclose(restored[name].joint, trees[name].joint)
    for node in model.nodes:
        np.testing.assert_allclose(loaded.get_cpds(node).values, model.get_cpds(node).values)


def load():
    obj = json.loads(FILE.read_text())
    model = build_network()
    for node, values in obj["v1"].items():
        parents = list(PARENTS.get(node, ()))
        model.add_cpds(TabularCPD(node, len(STATES[node]), values, evidence=parents,
                                  evidence_card=[len(STATES[p]) for p in parents],
                                  state_names={k: STATES[k] for k in [node, *parents]}))
    model.check_model()
    trees = {}
    for name, spec in obj["v2"].items():
        prior = np.array(spec["prior"])
        parents = {int(k): v for k, v in spec["parents"].items()}
        tables = {int(k): np.array(v) for k, v in spec["tables"].items()}
        sizes = [tables[i].shape[-1] for i in range(4)]
        grid = np.indices(sizes)
        joint = np.broadcast_to(prior[:, None, None, None, None], (len(prior), *sizes)).copy()
        for i, table in tables.items():
            joint *= table[:, grid[parents[i]] if i in parents else 0, grid[i]]
        trees[name] = SeverityTree(tuple(spec["codes"]), tuple(spec["columns"]),
                                   spec["cuts"], parents, tables, prior, joint)
    return model, trees, obj["cases"], pd.DataFrame(obj["evaluation"])


if __name__ == "__main__":
    export()
