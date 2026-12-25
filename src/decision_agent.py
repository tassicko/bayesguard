"""One-cycle maintenance decisions in simulated cost units."""
from argparse import ArgumentParser
from dataclasses import dataclass
from math import fsum, isclose, isfinite

from .bayesian_network import PARENTS
from .exact_inference import posterior
from .parameters import fit_network
from .preprocessing import TARGETS

# Severity classes in ascending order. Keys are UCI condition codes.
SEVERITY = {
    "cooler": {100: 0, 20: 1, 3: 3},
    "valve": {100: 0, 90: 1, 80: 2, 73: 3},
    "pump": {0: 0, 1: 1, 2: 2},
    "accumulator": {130: 0, 115: 1, 100: 2, 90: 3},
}
ACTIONS = ("continue", "inspect", "replace")


@dataclass(frozen=True)
class Costs:
    losses: tuple[float, ...] = (0, 500, 1200, 2000)
    inspection: float = 100
    residual: float = 0.35
    replacement: float = 700

    def __post_init__(self):
        amounts = (*self.losses, self.inspection, self.replacement)
        if len(self.losses) != 4 or not all(isfinite(x) and x >= 0 for x in amounts):
            raise ValueError("Expected four losses and finite nonnegative costs")
        if not 0 <= self.residual <= 1:
            raise ValueError("Residual fraction must be between 0 and 1")


@dataclass(frozen=True)
class Decision:
    action: str
    expected: dict[str, float]
    tied: tuple[str, ...]

    @property
    def cost(self):
        return self.expected[self.action]


def state_costs(component, code, costs=Costs()):
    """Simulated outcomes for one actual component state."""
    loss = costs.losses[SEVERITY[component][code]]
    return {"continue": loss, "inspect": costs.inspection + costs.residual * loss,
            "replace": costs.replacement}


def decide(component, probabilities, costs=Costs()):
    if set(probabilities) != set(SEVERITY[component]):
        raise ValueError("Expected all and only the component's UCI states")
    if not all(isfinite(p) and 0 <= p <= 1 for p in probabilities.values()):
        raise ValueError("Invalid state probability")
    if not isclose(fsum(probabilities.values()), 1, abs_tol=1e-10, rel_tol=0):
        raise ValueError("State probabilities must sum to one")
    outcomes = {code: state_costs(component, code, costs) for code in probabilities}
    expected = {action: fsum(p * outcomes[code][action]
                             for code, p in probabilities.items()) for action in ACTIONS}
    best = min(expected.values())
    tied = tuple(a for a in ACTIONS if isclose(expected[a], best, abs_tol=1e-9, rel_tol=0))
    return Decision(tied[0], expected, tied)


def recommend(model, evidence, costs=Costs()):
    distributions = posterior(model, evidence)
    return {node: decide(node, distributions[node], costs) for node in TARGETS}


if __name__ == "__main__":
    parser = ArgumentParser(description="Simulated decisions from discrete sensor bins")
    for sensor in PARENTS:
        parser.add_argument("--" + sensor, type=int, choices=[0, 1, 2])
    network, _ = fit_network()
    decisions = recommend(network, vars(parser.parse_args()))
    print("Simulation only | expected costs in arbitrary units")
    for name, decision in decisions.items():
        options = ", ".join(f"{a}={v:.2f}" for a, v in decision.expected.items())
        print(f"{name}: {decision.action} ({options})")
