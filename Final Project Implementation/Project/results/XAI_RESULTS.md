# XAI Results (auto-generated)

Explained agents: DQN and Q-Learning (best trained models of each traffic level).
Decisions: sampled from the test seeds. Decisions that the environment ignores (yellow light, switch before the minimum green time) are excluded.

## Summary of the checks

| Level | Model | Decisions | SHAP efficiency error | Flip top-1 / random-1 | Flip top-3 / random-3 | Spearman (queue gap vs switch preference) | Opposing queue: value vs SHAP | Active queue: value vs SHAP | Counterfactual found | Features changed | Surrogate fidelity (majority baseline) |
|---|---|---:|---:|---|---|---:|---:|---:|---:|---:|---|
| low | DQN | 150 | 1.8e-07 | 0.173 / 0.107 | 0.317 / 0.243 | 0.81 | 0.847 | -0.516 | 1.0 | 1.0 | 0.885 (0.71) |
| low | Q-Learning | 150 | 1.1e-16 | 0.401 / 0.101 | 0.548 / 0.265 | 0.639 | 0.635 | 0.028 | 1.0 | 1.0 | 0.988 (0.51) |
| medium | DQN | 150 | 4.8e-07 | 0.311 / 0.173 | 0.437 / 0.371 | 0.864 | 0.885 | -0.783 | 1.0 | 1.0 | 0.862 (0.645) |
| medium | Q-Learning | 150 | 8.9e-16 | 0.479 / 0.169 | 0.648 / 0.424 | 0.554 | 0.649 | -0.163 | 1.0 | 1.0 | 0.863 (0.366) |
| high | DQN | 150 | 3.6e-07 | 0.348 / 0.147 | 0.463 / 0.319 | 0.643 | 0.211 | -0.978 | 1.0 | 1.0 | 0.758 (0.707) |
| high | Q-Learning | 150 | 1.8e-15 | 0.367 / 0.153 | 0.485 / 0.308 | 0.669 | 0.148 | -0.819 | 1.0 | 1.05 | 0.893 (0.66) |

## Global feature importance (low traffic)

| Feature | DQN SHAP share | Q-Learning SHAP share | DQN permutation | Q-Learning permutation |
|---|---:|---:|---:|---:|
| queue_north_south | 16.5% | 5.5% | 0.218 | 0.014 |
| queue_east_west | 15.2% | 11.2% | 0.225 | 0.064 |
| waiting_north_south | 7.8% | 0.0% | 0.064 | 0.000 |
| waiting_east_west | 8.6% | 0.0% | 0.067 | 0.000 |
| current_phase | 26.2% | 39.0% | 0.180 | 0.406 |
| is_yellow | 0.7% | 9.2% | 0.000 | 0.000 |
| green_elapsed | 17.8% | 31.9% | 0.182 | 0.289 |
| neighbor_queue_pressure | 7.2% | 3.2% | 0.029 | 0.023 |

## Global feature importance (medium traffic)

| Feature | DQN SHAP share | Q-Learning SHAP share | DQN permutation | Q-Learning permutation |
|---|---:|---:|---:|---:|
| queue_north_south | 26.0% | 15.9% | 0.290 | 0.129 |
| queue_east_west | 17.8% | 20.6% | 0.316 | 0.320 |
| waiting_north_south | 7.4% | 0.0% | 0.105 | 0.000 |
| waiting_east_west | 6.6% | 0.0% | 0.098 | 0.000 |
| current_phase | 25.9% | 30.8% | 0.232 | 0.259 |
| is_yellow | 0.0% | 4.1% | 0.000 | 0.000 |
| green_elapsed | 12.2% | 20.0% | 0.246 | 0.364 |
| neighbor_queue_pressure | 4.1% | 8.5% | 0.067 | 0.169 |

## Global feature importance (high traffic)

| Feature | DQN SHAP share | Q-Learning SHAP share | DQN permutation | Q-Learning permutation |
|---|---:|---:|---:|---:|
| queue_north_south | 19.0% | 26.4% | 0.285 | 0.279 |
| queue_east_west | 21.7% | 23.8% | 0.275 | 0.239 |
| waiting_north_south | 5.3% | 0.0% | 0.095 | 0.000 |
| waiting_east_west | 8.5% | 0.0% | 0.112 | 0.000 |
| current_phase | 17.1% | 20.4% | 0.192 | 0.278 |
| is_yellow | 0.0% | 0.0% | 0.000 | 0.000 |
| green_elapsed | 25.9% | 20.5% | 0.252 | 0.224 |
| neighbor_queue_pressure | 2.4% | 8.9% | 0.056 | 0.077 |

## Surrogate rules (low traffic)

### DQN (fidelity 0.89, majority baseline 0.71)

```
|--- green_elapsed <= 9.5
|   |--- queue_north_south <= 1.5
|   |   |--- waiting_north_south <= 9.5
|   |   |   |--- class: extend
|   |   |--- waiting_north_south >  9.5
|   |   |   |--- class: keep
|   |--- queue_north_south >  1.5
|   |   |--- current_phase <= 0.5
|   |   |   |--- class: keep
|   |   |--- current_phase >  0.5
|   |   |   |--- class: keep
|--- green_elapsed >  9.5
|   |--- waiting_east_west <= 1.5
|   |   |--- queue_north_south <= 0.5
|   |   |   |--- class: extend
|   |   |--- queue_north_south >  0.5
|   |   |   |--- class: switch
|   |--- waiting_east_west >  1.5
|   |   |--- queue_north_south <= 0.5
|   |   |   |--- class: switch
|   |   |--- queue_north_south >  0.5
|   |   |   |--- class: extend
```

### Q-Learning (fidelity 0.99, majority baseline 0.51)

```
|--- current_phase <= 0.5
|   |--- green_elapsed <= 9.5
|   |   |--- queue_east_west <= 1.5
|   |   |   |--- class: extend
|   |   |--- queue_east_west >  1.5
|   |   |   |--- class: keep
|   |--- green_elapsed >  9.5
|   |   |--- queue_north_south <= 1.5
|   |   |   |--- class: switch
|   |   |--- queue_north_south >  1.5
|   |   |   |--- class: keep
|--- current_phase >  0.5
|   |--- green_elapsed <= 9.5
|   |   |--- neighbor_queue_pressure <= 2.8
|   |   |   |--- class: keep
|   |   |--- neighbor_queue_pressure >  2.8
|   |   |   |--- class: extend
|   |--- green_elapsed >  9.5
|   |   |--- class: switch
```


## Surrogate rules (medium traffic)

### DQN (fidelity 0.86, majority baseline 0.65)

```
|--- green_elapsed <= 9.5
|   |--- queue_north_south <= 1.5
|   |   |--- queue_east_west <= 1.5
|   |   |   |--- class: extend
|   |   |--- queue_east_west >  1.5
|   |   |   |--- class: extend
|   |--- queue_north_south >  1.5
|   |   |--- current_phase <= 0.5
|   |   |   |--- class: extend
|   |   |--- current_phase >  0.5
|   |   |   |--- class: keep
|--- green_elapsed >  9.5
|   |--- waiting_east_west <= 1.8
|   |   |--- queue_north_south <= 0.5
|   |   |   |--- class: extend
|   |   |--- queue_north_south >  0.5
|   |   |   |--- class: switch
|   |--- waiting_east_west >  1.8
|   |   |--- queue_north_south <= 0.5
|   |   |   |--- class: switch
|   |   |--- queue_north_south >  0.5
|   |   |   |--- class: extend
```

### Q-Learning (fidelity 0.86, majority baseline 0.37)

```
|--- green_elapsed <= 9.5
|   |--- queue_east_west <= 1.5
|   |   |--- neighbor_queue_pressure <= 2.8
|   |   |   |--- class: keep
|   |   |--- neighbor_queue_pressure >  2.8
|   |   |   |--- class: keep
|   |--- queue_east_west >  1.5
|   |   |--- neighbor_queue_pressure <= 2.8
|   |   |   |--- class: extend
|   |   |--- neighbor_queue_pressure >  2.8
|   |   |   |--- class: extend
|--- green_elapsed >  9.5
|   |--- queue_north_south <= 1.5
|   |   |--- waiting_north_south <= 17.5
|   |   |   |--- class: switch
|   |   |--- waiting_north_south >  17.5
|   |   |   |--- class: switch
|   |--- queue_north_south >  1.5
|   |   |--- queue_east_west <= 1.5
|   |   |   |--- class: switch
|   |   |--- queue_east_west >  1.5
|   |   |   |--- class: extend
```


## Surrogate rules (high traffic)

### DQN (fidelity 0.76, majority baseline 0.71)

```
|--- green_elapsed <= 3.0
|   |--- waiting_north_south <= 5.2
|   |   |--- waiting_east_west <= 10.0
|   |   |   |--- class: extend
|   |   |--- waiting_east_west >  10.0
|   |   |   |--- class: keep
|   |--- waiting_north_south >  5.2
|   |   |--- queue_north_south <= 7.5
|   |   |   |--- class: keep
|   |   |--- queue_north_south >  7.5
|   |   |   |--- class: keep
|--- green_elapsed >  3.0
|   |--- green_elapsed <= 9.5
|   |   |--- queue_north_south <= 0.5
|   |   |   |--- class: extend
|   |   |--- queue_north_south >  0.5
|   |   |   |--- class: extend
|   |--- green_elapsed >  9.5
|   |   |--- queue_east_west <= 0.5
|   |   |   |--- class: switch
|   |   |--- queue_east_west >  0.5
|   |   |   |--- class: extend
```

### Q-Learning (fidelity 0.89, majority baseline 0.66)

```
|--- green_elapsed <= 9.5
|   |--- neighbor_queue_pressure <= 2.8
|   |   |--- queue_north_south <= 1.5
|   |   |   |--- class: keep
|   |   |--- queue_north_south >  1.5
|   |   |   |--- class: extend
|   |--- neighbor_queue_pressure >  2.8
|   |   |--- green_elapsed <= 5.0
|   |   |   |--- class: extend
|   |   |--- green_elapsed >  5.0
|   |   |   |--- class: extend
|--- green_elapsed >  9.5
|   |--- queue_north_south <= 1.5
|   |   |--- current_phase <= 0.5
|   |   |   |--- class: switch
|   |   |--- current_phase >  0.5
|   |   |   |--- class: switch
|   |--- queue_north_south >  1.5
|   |   |--- queue_east_west <= 1.5
|   |   |   |--- class: switch
|   |   |--- queue_east_west >  1.5
|   |   |   |--- class: extend
```


## Local explanations (medium traffic)

### switch: the red direction has a longer queue (I1, step 8)

State: queue_north_south = 0, queue_east_west = 3, waiting_north_south = 0, waiting_east_west = 5.33333, current_phase = 0, is_yellow = 0, green_elapsed = 14, neighbor_queue_pressure = 2.5

**DQN**

```
Decision: 'switch' (Q = 1.381); best alternative 'keep' (Q = 1.176) - clear.
  - queue NS = 0 pushes towards 'switch' (+0.070)
  - phase = 0 pushes towards 'switch' (+0.059)
  - wait NS = 0 pushes towards 'switch' (+0.023)
  Counterfactual: If queue NS were 1 instead of 0, the agent would choose 'extend' instead of 'switch'.
```

**Q-Learning**

```
Decision: 'switch' (Q = 2.608); best alternative 'keep' (Q = 0.769) - clear.
  - green elapsed = 14 pushes towards 'switch' (+0.477)
  - phase = 0 pushes towards 'switch' (+0.358)
  - queue NS = 0 pushes towards 'switch' (+0.295)
  Counterfactual: If green elapsed were 9 instead of 14, the agent would choose 'extend' instead of 'switch'.
```

### extend: the green direction is busy (I2, step 44)

State: queue_north_south = 6, queue_east_west = 1, waiting_north_south = 8.66667, waiting_east_west = 7, current_phase = 0, is_yellow = 0, green_elapsed = 7, neighbor_queue_pressure = 3

**DQN**

```
Decision: 'extend' (Q = 1.736); best alternative 'keep' (Q = 1.439) - clear.
  - phase = 0 pushes towards 'extend' (+0.148)
  - queue NS = 6 pushes towards 'extend' (+0.142)
  - wait NS = 8.66667 pushes against 'extend' (-0.014)
  Counterfactual: If green elapsed were 2 instead of 7, the agent would choose 'keep' instead of 'extend'.
```

**Q-Learning**

```
Decision: 'extend' (Q = 4.374); best alternative 'keep' (Q = 3.090) - clear.
  - queue NS = 6 pushes towards 'extend' (+0.709)
  - neighbour pressure = 3 pushes towards 'extend' (+0.248)
  - phase = 0 pushes towards 'extend' (+0.197)
  Counterfactual: If queue EW were 2 instead of 1, the agent would choose 'keep' instead of 'extend'.
```

### extend: long green, the red direction is waiting (I1, step 92)

State: queue_north_south = 1, queue_east_west = 3, waiting_north_south = 0, waiting_east_west = 5, current_phase = 0, is_yellow = 0, green_elapsed = 17, neighbor_queue_pressure = 1.5

**DQN**

```
Decision: 'extend' (Q = 1.373); best alternative 'keep' (Q = 1.305) - clear.
  - green elapsed = 17 pushes towards 'extend' (+0.031)
  - wait EW = 5 pushes against 'extend' (-0.020)
  - wait NS = 0 pushes towards 'extend' (+0.018)
  Counterfactual: If queue NS were 0 instead of 1, the agent would choose 'switch' instead of 'extend'.
```

**Q-Learning**

```
Decision: 'switch' (Q = 2.608); best alternative 'keep' (Q = 0.769) - clear.
  - green elapsed = 17 pushes towards 'switch' (+0.477)
  - phase = 0 pushes towards 'switch' (+0.358)
  - queue NS = 1 pushes towards 'switch' (+0.295)
  Counterfactual: If queue NS were 2 instead of 1, the agent would choose 'keep' instead of 'switch'.
```

### extend early in the green phase while the red direction is waiting (I1, step 115)

State: queue_north_south = 5, queue_east_west = 3, waiting_north_south = 9.2, waiting_east_west = 4.66667, current_phase = 0, is_yellow = 0, green_elapsed = 7, neighbor_queue_pressure = 3.5

**DQN**

```
Decision: 'extend' (Q = 1.552); best alternative 'keep' (Q = 1.346) - clear.
  - queue NS = 5 pushes towards 'extend' (+0.160)
  - phase = 0 pushes towards 'extend' (+0.068)
  - wait NS = 9.2 pushes against 'extend' (-0.019)
  Counterfactual: If green elapsed were 3 instead of 7, the agent would choose 'keep' instead of 'extend'.
```

**Q-Learning**

```
Decision: 'extend' (Q = 3.849); best alternative 'keep' (Q = 3.219) - clear.
  - queue NS = 5 pushes towards 'extend' (+0.492)
  - green elapsed = 7 pushes against 'extend' (-0.206)
  - queue EW = 3 pushes towards 'extend' (+0.125)
  Counterfactual: If queue NS were 6 instead of 5, the agent would choose 'keep' instead of 'extend'.
```

