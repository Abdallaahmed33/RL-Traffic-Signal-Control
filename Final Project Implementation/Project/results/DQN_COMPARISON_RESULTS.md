# DQN and Comparison Results (auto-generated)

DQN training: 400 episodes per run, 3 runs per traffic level.
Test: 10 unseen seeds per controller (learned controllers: 3 runs x 10 seeds).

DQN hyper-parameters:

```json
{
  "hidden_sizes": [
    64,
    64
  ],
  "learning_rate": 0.0003,
  "gamma": 0.9,
  "batch_size": 64,
  "buffer_size": 20000,
  "warmup_samples": 500,
  "target_update_steps": 200,
  "reward_scale": 0.1,
  "gradient_clip": 5.0,
  "epsilon_start": 1.0,
  "epsilon_min": 0.05,
  "epsilon_decay_fraction": 0.6,
  "double": false,
  "share_parameters": true
}
```

## Evaluation method 2: waiting time and queue length

### Low traffic

| Controller | Avg waiting time (s) | Avg queue length | Avg trip time (s) | Avg cumulative reward | Completion |
|---|---:|---:|---:|---:|---:|
| DQN | 7.06 +/- 0.48 | 0.77 +/- 0.07 | 14.03 | 357.2 +/- 24.0 | 0.973 |
| Q-Learning | 9.62 +/- 0.52 | 1.06 +/- 0.08 | 19.15 | 278.3 +/- 24.8 | 0.968 |
| LongestQueue | 9.51 +/- 0.32 | 1.05 +/- 0.06 | 18.83 | 275.0 +/- 16.6 | 0.966 |
| Fixed-15s | 13.25 +/- 0.55 | 1.46 +/- 0.07 | 26.21 | 166.0 +/- 28.0 | 0.959 |
| Fixed-30s | 21.54 +/- 1.11 | 2.38 +/- 0.18 | 42.35 | -71.6 +/- 42.4 | 0.934 |
| Random | 10.46 +/- 0.63 | 1.16 +/- 0.1 | 20.89 | 245.0 +/- 26.8 | 0.959 |
| DQN (separate nets) | 7.31 +/- 0.69 | 0.8 +/- 0.1 | 14.54 | 349.0 +/- 28.3 | 0.973 |

### Medium traffic

| Controller | Avg waiting time (s) | Avg queue length | Avg trip time (s) | Avg cumulative reward | Completion |
|---|---:|---:|---:|---:|---:|
| DQN | 9.48 +/- 0.83 | 2.12 +/- 0.36 | 18.8 | 577.2 +/- 44.0 | 0.971 |
| Q-Learning | 11.27 +/- 0.89 | 2.53 +/- 0.42 | 22.33 | 471.4 +/- 40.8 | 0.966 |
| LongestQueue | 10.4 +/- 0.95 | 2.33 +/- 0.42 | 20.67 | 519.1 +/- 40.3 | 0.968 |
| Fixed-15s | 14.89 +/- 1.07 | 3.35 +/- 0.56 | 29.32 | 252.5 +/- 52.7 | 0.955 |
| Fixed-30s | 23.25 +/- 0.59 | 5.21 +/- 0.61 | 45.71 | -232.0 +/- 64.1 | 0.925 |
| Random | 13.63 +/- 1.72 | 3.1 +/- 0.68 | 26.97 | 318.9 +/- 82.3 | 0.955 |
| DQN (separate nets) | 9.77 +/- 0.94 | 2.18 +/- 0.4 | 19.35 | 557.6 +/- 48.0 | 0.969 |

### High traffic

| Controller | Avg waiting time (s) | Avg queue length | Avg trip time (s) | Avg cumulative reward | Completion |
|---|---:|---:|---:|---:|---:|
| DQN | 17.01 +/- 2.55 | 6.61 +/- 1.34 | 33.55 | 191.3 +/- 274.8 | 0.925 |
| Q-Learning | 18.3 +/- 2.81 | 7.11 +/- 1.5 | 36.03 | 61.4 +/- 315.6 | 0.919 |
| LongestQueue | 21.8 +/- 4.9 | 8.43 +/- 2.32 | 42.36 | -302.9 +/- 546.1 | 0.895 |
| Fixed-15s | 32.03 +/- 4.68 | 12.21 +/- 2.26 | 60.72 | -1343.3 +/- 533.3 | 0.839 |
| Fixed-30s | 29.68 +/- 2.07 | 11.29 +/- 1.26 | 57.73 | -1036.8 +/- 258.8 | 0.875 |
| Random | 29.89 +/- 3.23 | 11.55 +/- 1.81 | 56.58 | -1177.4 +/- 412.0 | 0.842 |
| DQN (separate nets) | 17.88 +/- 3.23 | 6.95 +/- 1.63 | 35.26 | 100.7 +/- 350.4 | 0.92 |

## Statistical tests (paired t-test over the test seeds)

| Level | Comparison | Metric | Mean difference | p-value | Significant (5%) |
|---|---|---|---:|---:|---|
| low | DQN vs Q-Learning | reward | 78.931 | 0.0 | yes |
| low | DQN vs Q-Learning | waiting time | -2.562 | 0.0 | yes |
| low | DQN vs Q-Learning | queue length | -0.294 | 0.0 | yes |
| low | DQN vs LongestQueue | reward | 82.194 | 0.0 | yes |
| low | DQN vs LongestQueue | waiting time | -2.446 | 0.0 | yes |
| low | DQN vs LongestQueue | queue length | -0.281 | 0.0 | yes |
| low | Q-Learning vs LongestQueue | reward | 3.263 | 0.2677 | no |
| low | Q-Learning vs LongestQueue | waiting time | 0.115 | 0.243 | no |
| low | Q-Learning vs LongestQueue | queue length | 0.013 | 0.2356 | no |
| low | DQN vs Fixed-15s | reward | 191.154 | 0.0 | yes |
| low | DQN vs Fixed-15s | waiting time | -6.19 | 0.0 | yes |
| low | DQN vs Fixed-15s | queue length | -0.697 | 0.0 | yes |
| low | Q-Learning vs Fixed-15s | reward | 112.223 | 0.0 | yes |
| low | Q-Learning vs Fixed-15s | waiting time | -3.628 | 0.0 | yes |
| low | Q-Learning vs Fixed-15s | queue length | -0.404 | 0.0 | yes |
| medium | DQN vs Q-Learning | reward | 105.819 | 0.0 | yes |
| medium | DQN vs Q-Learning | waiting time | -1.795 | 0.0 | yes |
| medium | DQN vs Q-Learning | queue length | -0.414 | 0.0 | yes |
| medium | DQN vs LongestQueue | reward | 58.132 | 0.0063 | yes |
| medium | DQN vs LongestQueue | waiting time | -0.924 | 0.0076 | yes |
| medium | DQN vs LongestQueue | queue length | -0.214 | 0.0079 | yes |
| medium | Q-Learning vs LongestQueue | reward | -47.686 | 0.0077 | yes |
| medium | Q-Learning vs LongestQueue | waiting time | 0.871 | 0.004 | yes |
| medium | Q-Learning vs LongestQueue | queue length | 0.2 | 0.004 | yes |
| medium | DQN vs Fixed-15s | reward | 324.693 | 0.0 | yes |
| medium | DQN vs Fixed-15s | waiting time | -5.414 | 0.0 | yes |
| medium | DQN vs Fixed-15s | queue length | -1.235 | 0.0 | yes |
| medium | Q-Learning vs Fixed-15s | reward | 218.874 | 0.0 | yes |
| medium | Q-Learning vs Fixed-15s | waiting time | -3.619 | 0.0 | yes |
| medium | Q-Learning vs Fixed-15s | queue length | -0.821 | 0.0 | yes |
| high | DQN vs Q-Learning | reward | 129.893 | 0.0001 | yes |
| high | DQN vs Q-Learning | waiting time | -1.282 | 0.0 | yes |
| high | DQN vs Q-Learning | queue length | -0.499 | 0.0 | yes |
| high | DQN vs LongestQueue | reward | 494.201 | 0.0004 | yes |
| high | DQN vs LongestQueue | waiting time | -4.788 | 0.0002 | yes |
| high | DQN vs LongestQueue | queue length | -1.818 | 0.0004 | yes |
| high | Q-Learning vs LongestQueue | reward | 364.308 | 0.0011 | yes |
| high | Q-Learning vs LongestQueue | waiting time | -3.507 | 0.0008 | yes |
| high | Q-Learning vs LongestQueue | queue length | -1.319 | 0.001 | yes |
| high | DQN vs Fixed-15s | reward | 1534.672 | 0.0 | yes |
| high | DQN vs Fixed-15s | waiting time | -15.017 | 0.0 | yes |
| high | DQN vs Fixed-15s | queue length | -5.593 | 0.0 | yes |
| high | Q-Learning vs Fixed-15s | reward | 1404.779 | 0.0 | yes |
| high | Q-Learning vs Fixed-15s | waiting time | -13.735 | 0.0 | yes |
| high | Q-Learning vs Fixed-15s | queue length | -5.094 | 0.0 | yes |

## Convergence (DQN vs Q-Learning)

| Level | Algorithm | Run | Initial | Plateau | Plateau std | Converged at episode (90%) |
|---|---|---:|---:|---:|---:|---:|
| low | DQN | 0 | -92.9 | 366.5 | 8.4 | 60 |
| low | DQN | 1 | 28.8 | 362.7 | 6.7 | 60 |
| low | DQN | 2 | 304.0 | 358.8 | 10.8 | 320 |
| low | Q-Learning | 0 | -262.1 | 290.4 | 10.1 | 60 |
| low | Q-Learning | 1 | -262.1 | 282.6 | 8.3 | 60 |
| low | Q-Learning | 2 | -262.1 | 294.0 | 9.1 | 60 |
| medium | DQN | 0 | -69.3 | 612.8 | 10.8 | 80 |
| medium | DQN | 1 | -864.5 | 614.8 | 13.4 | 60 |
| medium | DQN | 2 | 429.6 | 604.4 | 10.6 | 180 |
| medium | Q-Learning | 0 | -533.6 | 478.9 | 9.8 | 60 |
| medium | Q-Learning | 1 | -533.6 | 474.4 | 12.3 | 60 |
| medium | Q-Learning | 2 | -533.6 | 467.4 | 8.8 | 60 |
| high | DQN | 0 | -1094.3 | 304.7 | 30.9 | 80 |
| high | DQN | 1 | -2783.4 | 303.8 | 38.0 | 60 |
| high | DQN | 2 | -906.9 | 316.9 | 32.3 | 80 |
| high | Q-Learning | 0 | -1226.2 | 247.4 | 24.2 | 340 |
| high | Q-Learning | 1 | -1226.2 | 236.6 | 35.9 | 460 |
| high | Q-Learning | 2 | -1226.2 | 165.9 | 30.3 | 380 |

## Execution time per episode (seconds, 10 test seeds)

| Level | Controller | Time per episode (s) | Std |
|---|---|---:|---:|
| low | DQN | 0.0294 | 0.0135 |
| low | Q-Learning | 0.0184 | 0.0014 |
| low | LongestQueue | 0.0168 | 0.0008 |
| low | Fixed-15s | 0.0187 | 0.001 |
| low | Fixed-30s | 0.0187 | 0.0012 |
| low | Random | 0.0171 | 0.0012 |
| medium | DQN | 0.0286 | 0.0014 |
| medium | Q-Learning | 0.0214 | 0.0011 |
| medium | LongestQueue | 0.0197 | 0.0011 |
| medium | Fixed-15s | 0.0213 | 0.0015 |
| medium | Fixed-30s | 0.0261 | 0.0126 |
| medium | Random | 0.02 | 0.0012 |
| high | DQN | 0.0317 | 0.0011 |
| high | Q-Learning | 0.0251 | 0.0012 |
| high | LongestQueue | 0.0235 | 0.0009 |
| high | Fixed-15s | 0.0258 | 0.0012 |
| high | Fixed-30s | 0.0265 | 0.0018 |
| high | Random | 0.0241 | 0.0093 |

## Resource utilisation

| Algorithm | Training (s/episode) | Decision latency (ms) | Stored values (per agent) | Total stored values | Model memory (KB) |
|---|---:|---:|---:|---:|---:|
| Q-Learning | 0.0241 | 0.002 | 972 | 3888 | 30.4 |
| DQN (shared network) | 0.0637 | 0.0092 | 4931 | 4931 | 19.3 |
| LongestQueue (rule) | 0.0 | 0.0009 | 0 | 0 | 0.0 |

## Decision distribution (medium traffic, share of decisions)

| Controller | Intersection | Keep | Switch | Extend | Rejected (no effect) |
|---|---|---:|---:|---:|---:|
| DQN | I1 | 0.11 | 0.37 | 0.53 | 0.16 |
| DQN | I2 | 0.06 | 0.31 | 0.63 | 0.04 |
| DQN | I3 | 0.15 | 0.33 | 0.52 | 0.14 |
| DQN | I4 | 0.10 | 0.29 | 0.61 | 0.06 |
| Q-Learning | I1 | 0.35 | 0.34 | 0.31 | 0.23 |
| Q-Learning | I2 | 0.17 | 0.49 | 0.33 | 0.31 |
| Q-Learning | I3 | 0.17 | 0.35 | 0.48 | 0.14 |
| Q-Learning | I4 | 0.12 | 0.60 | 0.28 | 0.46 |
| LongestQueue | I1 | 0.00 | 0.19 | 0.81 | 0.02 |
| LongestQueue | I2 | 0.02 | 0.18 | 0.80 | 0.07 |
| LongestQueue | I3 | 0.03 | 0.18 | 0.79 | 0.09 |
| LongestQueue | I4 | 0.03 | 0.18 | 0.79 | 0.08 |
