# Hydraulic cycle audit

2,205 cycles of 60 seconds each. Missing counts refer to individual readings.

| Channel | Hz | Samples per cycle | Missing |
|---|---:|---:|---:|
| PS1 | 100 | 6000 | 0 |
| PS2 | 100 | 6000 | 0 |
| PS3 | 100 | 6000 | 0 |
| PS4 | 100 | 6000 | 0 |
| PS5 | 100 | 6000 | 0 |
| PS6 | 100 | 6000 | 0 |
| EPS1 | 100 | 6000 | 0 |
| FS1 | 10 | 600 | 0 |
| FS2 | 10 | 600 | 0 |
| TS1 | 1 | 60 | 0 |
| TS2 | 1 | 60 | 0 |
| TS3 | 1 | 60 | 0 |
| TS4 | 1 | 60 | 0 |
| VS1 | 1 | 60 | 0 |
| CE | 1 | 60 | 0 |
| CP | 1 | 60 | 0 |
| SE | 1 | 60 | 0 |

## Condition codes

Cooler and valve codes are percentages. Accumulator codes are bar. Pump codes indicate leakage severity. Mappings follow UCI description.txt.


| cooler | Meaning | Cycles | Share |
|---:|---|---:|---:|
| 3 | Near failure | 732 | 33.2% |
| 20 | Reduced efficiency | 732 | 33.2% |
| 100 | Full efficiency | 741 | 33.6% |

| valve | Meaning | Cycles | Share |
|---:|---|---:|---:|
| 73 | Near failure | 360 | 16.3% |
| 80 | Severe lag | 360 | 16.3% |
| 90 | Small lag | 360 | 16.3% |
| 100 | Optimal | 1125 | 51.0% |

| pump | Meaning | Cycles | Share |
|---:|---|---:|---:|
| 0 | No leakage | 1221 | 55.4% |
| 1 | Weak leakage | 492 | 22.3% |
| 2 | Severe leakage | 492 | 22.3% |

| accumulator | Meaning | Cycles | Share |
|---:|---|---:|---:|
| 90 | Near failure | 808 | 36.6% |
| 100 | Severely reduced | 399 | 18.1% |
| 115 | Slightly reduced | 399 | 18.1% |
| 130 | Optimal | 599 | 27.2% |

## Stability metadata

Keep this flag separate from component targets and sensor evidence.


| stable_flag | Meaning | Cycles | Share |
|---:|---|---:|---:|
| 0 | Stable | 1449 | 65.7% |
| 1 | Steady state uncertain | 756 | 34.3% |
