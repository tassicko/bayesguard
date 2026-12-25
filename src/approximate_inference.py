"""Vectorized likelihood weighting for the two-layer BayesGuard network."""
from numbers import Integral

import numpy as np

from .exact_inference import HEALTHY, clean_evidence
from .preprocessing import TARGETS


def likelihood_weighting(model, evidence, samples=10000, seed=42):
    """Return component distributions and effective sample size (ESS)."""
    observed = clean_evidence(evidence)
    if isinstance(samples, bool) or not isinstance(samples, Integral) or samples < 1:
        raise ValueError("samples must be a positive integer")
    rng = np.random.default_rng(seed)
    draws = {}
    codes = {}
    for node in TARGETS:
        prior = model.get_cpds(node)
        codes[node] = prior.state_names[node]
        draws[node] = rng.choice(len(codes[node]), size=samples, p=prior.values)

    # Unobserved leaves integrate out. Only the four observed likelihoods
    # can enter this product, all positive under the fitted Laplace model.
    weights = np.ones(samples)
    for sensor, value in observed.items():
        table = model.get_cpds(sensor)
        row = table.state_names[sensor].index(value)
        indices = tuple(draws[p] for p in table.variables[1:])
        weights *= table.values[(row, *indices)]

    total = weights.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("No positive sample weight. Check evidence or increase samples.")
    weights /= total
    result = {}
    for node in TARGETS:
        probs = np.bincount(draws[node], weights=weights, minlength=len(codes[node]))
        result[node] = dict(zip(codes[node], probs.tolist(), strict=True))
    return result, float(1 / np.sum(weights ** 2))


def fault_probabilities(model, evidence, samples=10000, seed=42):
    states, _ = likelihood_weighting(model, evidence, samples, seed)
    return {node: sum(p for code, p in dist.items() if code != HEALTHY[node])
            for node, dist in states.items()}
