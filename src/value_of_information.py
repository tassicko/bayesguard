"""One-step expected value of observing a missing sensor bin."""
from argparse import ArgumentParser
from dataclasses import dataclass
from math import fsum, isfinite

from pgmpy.inference import VariableElimination

from .bayesian_network import PARENTS
from .decision_agent import Costs, recommend
from .exact_inference import clean_evidence
from .parameters import fit_network


@dataclass(frozen=True)
class SensorValue:
    sensor: str
    probabilities: dict[int, float]
    current_cost: float
    expected_cost_after: float
    value: float
    fee: float

    @property
    def net_value(self):
        return self.value - self.fee


def _risk(model, evidence, costs):
    return fsum(d.cost for d in recommend(model, evidence, costs).values())


def rank_sensors(model, evidence, costs=Costs(), fees=None):
    """Rank missing channels by net expected savings, breaking ties by name."""
    observed = clean_evidence(evidence)
    fees = {} if fees is None else fees
    for name, fee in fees.items():
        if name not in PARENTS or not isfinite(fee) or fee < 0:
            raise ValueError("Expected known sensors and finite nonnegative fees")
    missing = [name for name in PARENTS if name not in observed]
    if not missing:
        return []
    current = _risk(model, observed, costs)
    engine = VariableElimination(model)
    ranking = []
    for sensor in missing:
        # Query jointly over hidden causes to preserve dependencies given evidence.
        prediction = engine.query([sensor], evidence=observed, show_progress=False)
        probabilities = dict(zip(prediction.state_names[sensor],
                                 prediction.values.tolist(), strict=True))
        after = fsum(p * _risk(model, {**observed, sensor: code}, costs)
                     for code, p in probabilities.items() if p > 0)
        gain = current - after
        if gain < -1e-8:
            raise ArithmeticError("Expected information value cannot be negative")
        ranking.append(SensorValue(sensor, probabilities, current, after,
                                   0.0 if abs(gain) < 1e-8 else gain,
                                   fees.get(sensor, 0.0)))
    return sorted(ranking, key=lambda item: (-item.net_value, item.sensor))


def best_sensor(ranking):
    """Prefer no acquisition when the best expected net saving is zero or less."""
    return ranking[0].sensor if ranking and ranking[0].net_value > 1e-8 else None


if __name__ == "__main__":
    parser = ArgumentParser(description="Rank missing sensors in simulated cost units")
    for name in PARENTS:
        parser.add_argument("--" + name, type=int, choices=[0, 1, 2])
    network, _ = fit_network()
    ranked = rank_sensors(network, vars(parser.parse_args()))
    for item in ranked:
        print(f"{item.sensor}: {item.current_cost:.2f} -> {item.expected_cost_after:.2f}"
              f" | expected saving {item.net_value:.2f}")
    print("Next sensor:", best_sensor(ranked) or "none")
