"""Generate the descriptive audit from the local UCI archive."""
from .preprocessing import RATES, iter_sensors, load_profile

CODES = {
    "cooler": {3: "Near failure", 20: "Reduced efficiency", 100: "Full efficiency"},
    "valve": {73: "Near failure", 80: "Severe lag", 90: "Small lag", 100: "Optimal"},
    "pump": {0: "No leakage", 1: "Weak leakage", 2: "Severe leakage"},
    "accumulator": {90: "Near failure", 100: "Severely reduced", 115: "Slightly reduced", 130: "Optimal"},
    "stable_flag": {0: "Stable", 1: "Steady state uncertain"},
}


def report():
    labels = load_profile()
    yield "# Hydraulic cycle audit\n"
    yield f"{len(labels):,} cycles of 60 seconds each. Missing counts refer to individual readings.\n"
    yield "| Channel | Hz | Samples per cycle | Missing |"
    yield "|---|---:|---:|---:|"
    for name, frame in iter_sensors():
        yield f"| {name} | {RATES[name]} | {frame.shape[1]} | {frame.isna().sum().sum()} |"
    yield "\n## Condition codes\n"
    yield "Cooler and valve codes are percentages. Accumulator codes are bar. Pump codes indicate leakage severity. Mappings follow UCI description.txt.\n"
    for col, codes in CODES.items():
        if col == "stable_flag":
            yield "\n## Stability metadata\n"
            yield "Keep this flag separate from component targets and sensor evidence.\n"
        counts = labels[col].value_counts()
        if set(counts.index) - codes.keys():
            raise ValueError(f"Unknown {col} code")
        yield f"\n| {col} | Meaning | Cycles | Share |"
        yield "|---:|---|---:|---:|"
        for code, meaning in codes.items():
            n = counts.get(code, 0)
            yield f"| {code} | {meaning} | {n} | {n / len(labels):.1%} |"


if __name__ == "__main__":
    print("\n".join(report()))
