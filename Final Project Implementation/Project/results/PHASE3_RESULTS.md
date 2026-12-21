# Phase 3 Results (auto-generated)

Variants trained with 3 runs per traffic level; test on 10 unseen seeds.

## Variants on the seen traffic levels

### Low traffic

| Variant | Avg cumulative reward | Avg waiting time (s) | Avg queue length | Avg trip time (s) | Completion |
|---|---:|---:|---:|---:|---:|
| DQN | 357.2 +/- 24.0 | 7.06 | 0.77 | 14.03 | 0.973 |
| DQN (double) | 353.9 +/- 23.8 | 7.14 | 0.77 | 14.18 | 0.973 |
| DQN (masked) | 360.2 +/- 27.0 | 7.04 | 0.76 | 14.01 | 0.976 |
| DQN (mixed traffic) | 335.1 +/- 20.2 | 7.7 | 0.84 | 15.32 | 0.972 |
| Q-Learning | 278.3 +/- 24.8 | 9.62 | 1.06 | 19.15 | 0.968 |
| Q-Learning (masked) | 252.1 +/- 26.0 | 10.67 | 1.18 | 21.18 | 0.966 |
| Q-Learning (mixed traffic) | 274.6 +/- 34.0 | 9.75 | 1.07 | 19.39 | 0.97 |

### Medium traffic

| Variant | Avg cumulative reward | Avg waiting time (s) | Avg queue length | Avg trip time (s) | Completion |
|---|---:|---:|---:|---:|---:|
| DQN | 577.2 +/- 44.0 | 9.48 | 2.12 | 18.8 | 0.971 |
| DQN (double) | 579.6 +/- 50.3 | 9.5 | 2.12 | 18.86 | 0.973 |
| DQN (masked) | 585.3 +/- 37.0 | 9.32 | 2.08 | 18.51 | 0.971 |
| DQN (mixed traffic) | 562.1 +/- 42.9 | 9.7 | 2.17 | 19.23 | 0.969 |
| Q-Learning | 471.4 +/- 40.8 | 11.27 | 2.53 | 22.33 | 0.966 |
| Q-Learning (masked) | 458.6 +/- 42.7 | 11.5 | 2.58 | 22.74 | 0.964 |
| Q-Learning (mixed traffic) | 470.0 +/- 34.8 | 11.3 | 2.54 | 22.39 | 0.967 |

### High traffic

| Variant | Avg cumulative reward | Avg waiting time (s) | Avg queue length | Avg trip time (s) | Completion |
|---|---:|---:|---:|---:|---:|
| DQN | 191.3 +/- 274.8 | 17.01 | 6.61 | 33.55 | 0.925 |
| DQN (double) | 156.2 +/- 320.4 | 17.3 | 6.74 | 34.11 | 0.923 |
| DQN (masked) | 183.2 +/- 244.9 | 17.06 | 6.64 | 33.66 | 0.923 |
| DQN (mixed traffic) | 153.1 +/- 336.5 | 17.4 | 6.77 | 34.36 | 0.923 |
| Q-Learning | 61.4 +/- 315.6 | 18.3 | 7.11 | 36.03 | 0.919 |
| Q-Learning (masked) | 83.9 +/- 315.3 | 18.08 | 7.03 | 35.62 | 0.92 |
| Q-Learning (mixed traffic) | 33.6 +/- 309.3 | 18.59 | 7.22 | 36.64 | 0.919 |

## Statistical tests (paired t-test over the test seeds)

| Level | Comparison | Metric | Mean difference | p-value | Significant (5%) |
|---|---|---|---:|---:|---|
| low | DQN (double) vs DQN | reward | -3.235 | 0.3483 | no |
| low | DQN (double) vs DQN | waiting time | 0.076 | 0.4884 | no |
| low | DQN (masked) vs DQN | reward | 3.068 | 0.3181 | no |
| low | DQN (masked) vs DQN | waiting time | -0.026 | 0.7694 | no |
| low | DQN (mixed traffic) vs DQN | reward | -22.045 | 0.0011 | yes |
| low | DQN (mixed traffic) vs DQN | waiting time | 0.639 | 0.0022 | yes |
| low | Q-Learning (masked) vs Q-Learning | reward | -26.104 | 0.0004 | yes |
| low | Q-Learning (masked) vs Q-Learning | waiting time | 1.042 | 0.0001 | yes |
| low | Q-Learning (mixed traffic) vs Q-Learning | reward | -3.69 | 0.4088 | no |
| low | Q-Learning (mixed traffic) vs Q-Learning | waiting time | 0.128 | 0.3393 | no |
| medium | DQN (double) vs DQN | reward | 2.324 | 0.742 | no |
| medium | DQN (double) vs DQN | waiting time | 0.019 | 0.8653 | no |
| medium | DQN (masked) vs DQN | reward | 8.073 | 0.3454 | no |
| medium | DQN (masked) vs DQN | waiting time | -0.155 | 0.2565 | no |
| medium | DQN (mixed traffic) vs DQN | reward | -15.096 | 0.0131 | yes |
| medium | DQN (mixed traffic) vs DQN | waiting time | 0.225 | 0.0302 | yes |
| medium | Q-Learning (masked) vs Q-Learning | reward | -12.827 | 0.1714 | no |
| medium | Q-Learning (masked) vs Q-Learning | waiting time | 0.222 | 0.1589 | no |
| medium | Q-Learning (mixed traffic) vs Q-Learning | reward | -1.438 | 0.8894 | no |
| medium | Q-Learning (mixed traffic) vs Q-Learning | waiting time | 0.021 | 0.8998 | no |
| high | DQN (double) vs DQN | reward | -35.166 | 0.1198 | no |
| high | DQN (double) vs DQN | waiting time | 0.291 | 0.1727 | no |
| high | DQN (masked) vs DQN | reward | -8.153 | 0.6786 | no |
| high | DQN (masked) vs DQN | waiting time | 0.049 | 0.8103 | no |
| high | DQN (mixed traffic) vs DQN | reward | -38.238 | 0.1635 | no |
| high | DQN (mixed traffic) vs DQN | waiting time | 0.391 | 0.1575 | no |
| high | Q-Learning (masked) vs Q-Learning | reward | 22.45 | 0.1844 | no |
| high | Q-Learning (masked) vs Q-Learning | waiting time | -0.211 | 0.2235 | no |
| high | Q-Learning (mixed traffic) vs Q-Learning | reward | -27.815 | 0.1194 | no |
| high | Q-Learning (mixed traffic) vs Q-Learning | waiting time | 0.296 | 0.1123 | no |

## Decisions ignored by the environment (medium traffic)

| Agent | Decisions counted | Ignored share |
|---|---:|---:|
| DQN | 2363 | 7.5% |
| DQN (masked) | 2330 | 0.3% |
| Q-Learning | 2177 | 20.6% |
| Q-Learning (masked) | 2195 | 0.0% |

## Generalisation to unseen traffic (single best models, 10 seeds)

### light_mid

| Controller | Avg cumulative reward | Avg waiting time (s) | Avg queue length | Avg trip time (s) | Completion |
|---|---:|---:|---:|---:|---:|
| DQN (low model) | 494.5 +/- 16.1 | 8.13 | 1.37 | 16.28 | 0.976 |
| DQN (medium model) | 490.3 +/- 37.6 | 8.22 | 1.38 | 16.4 | 0.973 |
| DQN (high model) | 443.8 +/- 26.0 | 9.17 | 1.54 | 18.35 | 0.97 |
| DQN (mixed traffic) | 472.0 +/- 28.5 | 8.61 | 1.45 | 17.29 | 0.974 |
| Q-Learning (medium model) | 390.6 +/- 25.7 | 10.41 | 1.76 | 20.84 | 0.97 |
| Q-Learning (mixed traffic) | 401.5 +/- 36.5 | 10.09 | 1.7 | 20.22 | 0.968 |
| LongestQueue | 432.5 +/- 26.5 | 9.4 | 1.59 | 18.86 | 0.972 |
| Fixed-15s | 226.1 +/- 21.9 | 13.97 | 2.38 | 27.87 | 0.959 |

### mid_heavy

| Controller | Avg cumulative reward | Avg waiting time (s) | Avg queue length | Avg trip time (s) | Completion |
|---|---:|---:|---:|---:|---:|
| DQN (low model) | 371.0 +/- 187.7 | 14.3 | 4.36 | 27.87 | 0.938 |
| DQN (medium model) | 631.0 +/- 55.3 | 11.25 | 3.39 | 22.03 | 0.953 |
| DQN (high model) | 632.7 +/- 50.9 | 11.27 | 3.4 | 22.02 | 0.954 |
| DQN (mixed traffic) | 628.2 +/- 55.5 | 11.34 | 3.43 | 22.23 | 0.954 |
| Q-Learning (medium model) | 432.9 +/- 178.4 | 13.68 | 4.17 | 26.73 | 0.944 |
| Q-Learning (mixed traffic) | 503.7 +/- 50.4 | 12.92 | 3.91 | 25.36 | 0.95 |
| LongestQueue | 552.6 +/- 61.9 | 12.28 | 3.71 | 24.07 | 0.95 |
| Fixed-15s | 45.8 +/- 270.3 | 18.55 | 5.63 | 36.08 | 0.928 |

### overload

| Controller | Avg cumulative reward | Avg waiting time (s) | Avg queue length | Avg trip time (s) | Completion |
|---|---:|---:|---:|---:|---:|
| DQN (low model) | -3609.5 +/- 781.1 | 49.32 | 21.57 | 87.79 | 0.719 |
| DQN (medium model) | -3419.8 +/- 836.8 | 47.49 | 20.84 | 84.46 | 0.725 |
| DQN (high model) | -1150.5 +/- 673.3 | 28.2 | 12.88 | 54.14 | 0.853 |
| DQN (mixed traffic) | -1233.4 +/- 636.9 | 28.67 | 13.14 | 55.01 | 0.846 |
| Q-Learning (medium model) | -2300.7 +/- 629.4 | 37.75 | 17.12 | 71.46 | 0.805 |
| Q-Learning (mixed traffic) | -1359.3 +/- 599.7 | 29.77 | 13.67 | 57.38 | 0.847 |
| LongestQueue | -2414.1 +/- 808.0 | 38.93 | 17.33 | 71.23 | 0.777 |
| Fixed-15s | -3814.8 +/- 810.0 | 51.52 | 22.4 | 91.97 | 0.718 |

### rush_up

| Controller | Avg cumulative reward | Avg waiting time (s) | Avg queue length | Avg trip time (s) | Completion |
|---|---:|---:|---:|---:|---:|
| DQN (low model) | -7.6 +/- 205.1 | 17.31 | 4.27 | 32.09 | 0.838 |
| DQN (medium model) | 189.3 +/- 243.4 | 14.58 | 3.64 | 27.58 | 0.869 |
| DQN (high model) | 270.9 +/- 161.4 | 13.95 | 3.44 | 26.94 | 0.895 |
| DQN (mixed traffic) | 301.6 +/- 139.7 | 13.48 | 3.33 | 26.17 | 0.899 |
| Q-Learning (medium model) | 36.6 +/- 170.7 | 16.99 | 4.2 | 32.19 | 0.859 |
| Q-Learning (mixed traffic) | 205.6 +/- 143.8 | 14.95 | 3.68 | 28.93 | 0.892 |
| LongestQueue | 166.9 +/- 174.0 | 15.35 | 3.77 | 29.42 | 0.879 |
| Fixed-15s | -261.9 +/- 222.3 | 21.52 | 5.21 | 39.81 | 0.822 |

### rush_down

| Controller | Avg cumulative reward | Avg waiting time (s) | Avg queue length | Avg trip time (s) | Completion |
|---|---:|---:|---:|---:|---:|
| DQN (low model) | -61.1 +/- 221.7 | 20.7 | 5.36 | 41.81 | 0.989 |
| DQN (medium model) | 219.4 +/- 306.0 | 16.23 | 4.2 | 32.76 | 0.989 |
| DQN (high model) | 350.0 +/- 119.2 | 14.22 | 3.63 | 28.68 | 0.986 |
| DQN (mixed traffic) | 339.5 +/- 120.3 | 14.4 | 3.69 | 29.1 | 0.985 |
| Q-Learning (medium model) | 14.7 +/- 211.3 | 19.45 | 5.01 | 39.3 | 0.984 |
| Q-Learning (mixed traffic) | 262.7 +/- 107.1 | 15.62 | 4.01 | 31.56 | 0.987 |
| LongestQueue | 177.2 +/- 192.7 | 16.9 | 4.34 | 34.09 | 0.982 |
| Fixed-15s | -288.4 +/- 205.9 | 24.15 | 6.24 | 48.77 | 0.982 |

## Convergence of the variants

| Variant | Level | Plateau reward (validation) | Convergence episode per run |
|---|---|---:|---|
| DQN (double) | low | 364.2 | [60, 60, 280] |
| DQN (double) | medium | 604.5 | [60, 60, 180] |
| DQN (double) | high | 251.5 | [60, 60, 60] |
| DQN (masked) | low | 369.1 | [60, 60, 120] |
| DQN (masked) | medium | 616.6 | [60, 60, 360] |
| DQN (masked) | high | 286.0 | [60, 60, 60] |
| Q-Learning (masked) | low | 270.0 | [60, 60, 60] |
| Q-Learning (masked) | medium | 484.0 | [60, 60, 60] |
| Q-Learning (masked) | high | 226.1 | [260, 320, 400] |
