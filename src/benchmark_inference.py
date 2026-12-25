"""Exhaustive evidence-pattern comparison without evaluation labels."""
from itertools import product
from time import perf_counter_ns

import pandas as pd

from .approximate_inference import likelihood_weighting
from .bayesian_network import PARENTS
from .exact_inference import posterior
from .parameters import fit_network
from .preprocessing import RAW


def benchmark(model, sizes=(100, 1000, 10000), seeds=range(5)):
    posterior(model, {})
    likelihood_weighting(model, {}, 100)
    rows = []
    for pattern in product((None, 0, 1, 2), repeat=len(PARENTS)):
        evidence = {k: v for k, v in zip(PARENTS, pattern) if v is not None}
        start = perf_counter_ns()
        exact = posterior(model, evidence)
        exact_ms = (perf_counter_ns() - start) / 1e6
        for size in sizes:
            for seed in seeds:
                start = perf_counter_ns()
                approx, ess = likelihood_weighting(model, evidence, size, seed)
                elapsed = (perf_counter_ns() - start) / 1e6
                errors = [abs(approx[n][k] - p) for n, dist in exact.items()
                          for k, p in dist.items()]
                rows.append(dict(zip(PARENTS, pattern), samples=size, seed=seed,
                                 exact_ms=exact_ms, lw_ms=elapsed, ess=ess,
                                 mae=sum(errors) / len(errors), worst=max(errors)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    model, _ = fit_network()
    runs = benchmark(model)
    out = RAW.parents[1] / "results" / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out / "inference.csv", index=False)
    print(runs.groupby("samples").agg({"mae": "mean", "worst": "max",
                                       "exact_ms": "median", "lw_ms": "median",
                                       "ess": "median"}))
