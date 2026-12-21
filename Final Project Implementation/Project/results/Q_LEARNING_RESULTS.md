# Q-Learning Results (auto-generated)

Training: 800 episodes per run, 3 runs per traffic level.
Test: 10 unseen seeds per controller (Q-Learning: 3 runs x 10 seeds).

Hyper-parameters:

```json
{
  "alpha": 0.3,
  "alpha_final": 0.02,
  "alpha_decay_fraction": 0.8,
  "gamma": 0.6,
  "epsilon_start": 1.0,
  "epsilon_min": 0.1,
  "epsilon_decay_fraction": 0.4,
  "use_waiting": false
}
```

## Final evaluation (average cumulative reward, higher is better)

### Low traffic

| Controller | Avg cumulative reward | Std | Avg queue | Avg wait (s) | Avg trip (s) | Completion |
|---|---:|---:|---:|---:|---:|---:|
| Q-Learning | 278.3 | 24.8 | 1.06 | 9.62 | 19.15 | 0.968 |
| LongestQueue | 275.0 | 16.6 | 1.05 | 9.51 | 18.83 | 0.966 |
| Fixed-15s | 166.0 | 28.0 | 1.46 | 13.25 | 26.21 | 0.959 |
| Fixed-30s | -71.6 | 42.4 | 2.38 | 21.54 | 42.35 | 0.934 |
| Random | 245.0 | 26.8 | 1.16 | 10.46 | 20.89 | 0.959 |

### Medium traffic

| Controller | Avg cumulative reward | Std | Avg queue | Avg wait (s) | Avg trip (s) | Completion |
|---|---:|---:|---:|---:|---:|---:|
| Q-Learning | 471.4 | 40.8 | 2.53 | 11.27 | 22.33 | 0.966 |
| LongestQueue | 519.1 | 40.3 | 2.33 | 10.4 | 20.67 | 0.968 |
| Fixed-15s | 252.5 | 52.7 | 3.35 | 14.89 | 29.32 | 0.955 |
| Fixed-30s | -232.0 | 64.1 | 5.21 | 23.25 | 45.71 | 0.925 |
| Random | 318.9 | 82.3 | 3.1 | 13.63 | 26.97 | 0.955 |

### High traffic

| Controller | Avg cumulative reward | Std | Avg queue | Avg wait (s) | Avg trip (s) | Completion |
|---|---:|---:|---:|---:|---:|---:|
| Q-Learning | 61.4 | 315.6 | 7.11 | 18.3 | 36.03 | 0.919 |
| LongestQueue | -302.9 | 546.1 | 8.43 | 21.8 | 42.36 | 0.895 |
| Fixed-15s | -1343.3 | 533.3 | 12.21 | 32.03 | 60.72 | 0.839 |
| Fixed-30s | -1036.8 | 258.8 | 11.29 | 29.68 | 57.73 | 0.875 |
| Random | -1177.4 | 412.0 | 11.55 | 29.89 | 56.58 | 0.842 |

## Convergence analysis

| Level | Run | Initial | Plateau | Plateau std | Converged at episode (90%) | TD error first→last 10% | Policy change first→last 10% |
|---|---:|---:|---:|---:|---:|---|---|
| low | 0 | -262.1 | 290.4 | 10.1 | 60 | 1.206 → 1.077 | 0.1071 → 0.0079 |
| low | 1 | -262.1 | 282.6 | 8.3 | 60 | 1.218 → 1.077 | 0.1091 → 0.0078 |
| low | 2 | -262.1 | 294.0 | 9.1 | 60 | 1.23 → 1.083 | 0.1004 → 0.008 |
| medium | 0 | -533.6 | 478.9 | 9.8 | 60 | 1.667 → 1.389 | 0.0824 → 0.0042 |
| medium | 1 | -533.6 | 474.4 | 12.3 | 60 | 1.638 → 1.395 | 0.0982 → 0.0052 |
| medium | 2 | -533.6 | 467.4 | 8.8 | 60 | 1.664 → 1.389 | 0.0858 → 0.0044 |
| high | 0 | -1226.2 | 247.4 | 24.2 | 340 | 2.909 → 2.034 | 0.0704 → 0.0016 |
| high | 1 | -1226.2 | 236.6 | 35.9 | 460 | 2.824 → 2.012 | 0.0763 → 0.0013 |
| high | 2 | -1226.2 | 165.9 | 30.3 | 380 | 2.89 → 2.052 | 0.0736 → 0.0023 |

## Decision distribution (medium traffic, share of decisions)

| Controller | Intersection | Keep | Switch | Extend |
|---|---|---:|---:|---:|
| Q-Learning | I1 | 0.35 | 0.34 | 0.31 |
| Q-Learning | I2 | 0.17 | 0.49 | 0.33 |
| Q-Learning | I3 | 0.17 | 0.35 | 0.48 |
| Q-Learning | I4 | 0.12 | 0.60 | 0.28 |
| LongestQueue | I1 | 0.00 | 0.19 | 0.81 |
| LongestQueue | I2 | 0.02 | 0.18 | 0.80 |
| LongestQueue | I3 | 0.03 | 0.18 | 0.79 |
| LongestQueue | I4 | 0.03 | 0.18 | 0.79 |
