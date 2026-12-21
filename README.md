# Adaptive Traffic Signal Control with Multi-Agent RL

A Python simulation and interactive desktop demo for adaptive traffic lights. Four agents control a connected 2×2 intersection network, using local traffic observations and neighboring queue pressure to choose signal actions.

The project compares tabular Q-Learning and a NumPy implementation of DQN, evaluates them against conventional baselines, and explains agent decisions with SHAP and counterfactuals.

## At a glance

| | |
|---|---|
| **Network** | Four connected intersections (2×2) |
| **Agents** | One signal-control agent per intersection |
| **RL methods** | Q-Learning and shared-network DQN |
| **Baselines** | Fixed-time, random, and longest-queue |
| **Explainability** | SHAP and counterfactual explanations |
| **Interface** | Python console demo and Tkinter GUI |

## How it works

```mermaid
flowchart LR
    Traffic["Synthetic traffic"] --> Env["2×2 traffic simulator"]
    Env --> Obs["Local state + neighbor pressure"]
    Obs --> Agents["Four intersection agents"]
    Agents --> Actions["Keep · Switch · Extend"]
    Actions --> Env
    Env --> Metrics["Reward · wait · queues · trip time"]
    Agents --> XAI["SHAP + counterfactuals"]
```

Each agent observes queue lengths and waiting times in both directions, the current signal phase, green-time elapsed, yellow status, and neighboring queue pressure. Every five simulated seconds it chooses to keep, switch, or extend the green phase. A reward penalizes congestion and waiting while rewarding vehicle movement.

### Learning methods

- **Q-Learning:** each intersection has a table of action values over discretized states.
- **DQN:** a NumPy neural network estimates action values from scaled traffic features. The four agents share the network and replay buffer.
- **Masked DQN:** a DQN variant that masks invalid actions, available in the GUI and saved model set.

## Evaluation snapshot

Average waiting time per vehicle on 10 unseen test seeds. Lower is better.

| Traffic | DQN | Q-Learning | Fixed 15 s | DQN reduction vs. Fixed 15 s |
|---|---:|---:|---:|---:|
| Low | 7.06 s | 9.62 s | 13.25 s | 47% |
| Medium | 9.48 s | 11.27 s | 14.89 s | 36% |
| High | 17.01 s | 18.30 s | 32.03 s | 47% |

These results are from the project’s simplified simulator with synthetic traffic; they are not predictions for real roads. Full tables and additional Phase 3 experiments are in [`PHASE3_RESULTS.md`](Final%20Project%20Implementation/Project/results/PHASE3_RESULTS.md) and [`DQN_COMPARISON_RESULTS.md`](Final%20Project%20Implementation/Project/results/DQN_COMPARISON_RESULTS.md).

## Run it

Use Python 3.11 or 3.12. From the repository root, create the project environment and install its dependencies:

```powershell
cd "Final Project Implementation/Project"
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Console demo

```powershell
python demo.py --level medium --seed 1000
```

The demo loads trained models from `results/models/`, shows the environment and controller comparison, then explains real decisions with SHAP and counterfactuals.

### Graphical interface

After creating the environment above, run `Bonus/run_gui.bat` from the repository root. The GUI lets you choose DQN, Masked DQN, Q-Learning, or a baseline; change traffic level and seed; and watch the four queues and signals update during an episode.

## Project structure

```text
├── Bonus/                                  # Tkinter GUI
├── Final Project Implementation/Project/
│   ├── agents/                             # RL agents and baselines
│   ├── environment/                        # Traffic network and simulator
│   ├── evaluation/                         # Metrics and convergence analysis
│   ├── training/                           # Q-Learning and DQN trainers
│   ├── xai/                                # SHAP and counterfactual tools
│   ├── results/models/                     # Trained models used by demos
│   ├── results/*_RESULTS.md                # Experiment summaries
│   └── demo.py                             # Reproducible console walkthrough
└── README.md
```

## Scope and limitations

The environment models a small 2×2 network with synthetic vehicle arrivals. It does not model real road geometry, turning movements, or real-world traffic data. Evaluation measures performance and explanation quality within this simulator.
