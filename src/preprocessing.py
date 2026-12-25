"""Read UCI hydraulic cycles in source order, one sensor at a time."""
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
CYCLES = 2205
TARGETS = ["cooler", "valve", "pump", "accumulator"]
RATES = {
    name: hz for hz, names in [
        (100, "PS1 PS2 PS3 PS4 PS5 PS6 EPS1"),
        (10, "FS1 FS2"),
        (1, "TS1 TS2 TS3 TS4 VS1 CE CP SE"),
    ] for name in names.split()
}


def _read(path, width):
    frame = pd.read_csv(path, sep="\t", header=None, skip_blank_lines=False,
                        dtype=np.float64)
    if frame.shape != (CYCLES, width):
        raise ValueError(f"{path}: expected {(CYCLES, width)}, got {frame.shape}")
    frame.index = pd.RangeIndex(1, CYCLES + 1, name="cycle_id")
    return frame


def load_profile(root=RAW):
    profile = _read(Path(root) / "profile.txt", 5)
    profile.columns = TARGETS + ["stable_flag"]
    if not (profile % 1 == 0).all().all():
        raise ValueError("Incomplete or non-integer profile")
    return profile.astype(int)


def iter_sensors(root=RAW):
    """Yield (channel, cycles by samples). Missing readings remain NaN."""
    for name, hz in RATES.items():
        yield name, _read(Path(root) / f"{name}.txt", 60 * hz)


if __name__ == "__main__":
    labels = load_profile()
    for channel, readings in iter_sensors():
        print(channel, readings.shape, "aligned:", readings.index.equals(labels.index))
