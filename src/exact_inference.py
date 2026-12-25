"""Exact component marginals using NumPy factor elimination."""
from argparse import ArgumentParser
from math import prod

import numpy as np
import pandas as pd

from .bayesian_network import PARENTS
from .parameters import fit_network
from .preprocessing import TARGETS

HEALTHY = {"cooler": 100, "valve": 100, "pump": 0, "accumulator": 130}


def clean_evidence(evidence):
    """Accept discrete sensor codes only. Missing readings supply no evidence."""
    observed = {}
    for sensor, value in evidence.items():
        if sensor not in PARENTS:
            raise ValueError(f"Unknown sensor: {sensor}")
        if not pd.api.types.is_scalar(value):
            raise ValueError(f"Expected a single code for {sensor}")
        if pd.isna(value):
            continue
        if isinstance(value, (bool, np.bool_)) or value not in (0, 1, 2):
            raise ValueError(f"Expected 0, 1 or 2 for {sensor}")
        observed[sensor] = int(value)
    return observed


def _factor(cpd, observed):
    # Index observed axes, then align remaining axes to the global target order.
    index = []
    remaining = []
    for node in cpd.variables:
        if node in observed:
            index.append(cpd.state_names[node].index(observed[node]))
        else:
            index.append(slice(None))
            remaining.append(node)
    values = np.asarray(cpd.values)[tuple(index)]
    order = [remaining.index(t) for t in TARGETS if t in remaining]
    shape = [len(cpd.state_names[t]) if t in remaining else 1 for t in TARGETS]
    return values.transpose(order).reshape(shape)


def posterior(model, evidence):
    """Return {component: {UCI state: probability}} for a fitted BayesGuard model."""
    observed = clean_evidence(evidence)
    # Unobserved sensor leaves sum to one for every parent configuration.
    factors = [_factor(model.get_cpds(n), observed) for n in [*TARGETS, *observed]]
    result = {}
    for query in TARGETS:
        work = factors.copy()
        for axis, node in enumerate(TARGETS):
            if node == query:
                continue
            bucket = [f for f in work if f.shape[axis] > 1]
            work = [f for f in work if f.shape[axis] == 1]
            if bucket:
                work.append(prod(bucket).sum(axis=axis, keepdims=True))
        weights = prod(work).ravel()
        total = weights.sum()
        if not np.isfinite(total) or total <= 0:
            raise ValueError("Evidence has zero or invalid probability")
        codes = model.get_cpds(query).state_names[query]
        result[query] = dict(zip(codes, (weights / total).tolist(), strict=True))
    return result


def fault_probabilities(model, evidence):
    distributions = posterior(model, evidence)
    return {node: 1 - states[HEALTHY[node]] for node, states in distributions.items()}


if __name__ == "__main__":
    parser = ArgumentParser(description="Supply discretized sensor codes. Omit missing sensors.")
    for sensor in PARENTS:
        parser.add_argument("--" + sensor, type=int, choices=[0, 1, 2])
    readings = clean_evidence(vars(parser.parse_args()))
    network, _ = fit_network()
    print("Evidence:", readings)
    for name, risk in fault_probabilities(network, readings).items():
        print(f"{name} fault probability: {risk:.2%}")
