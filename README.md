# Adaptive Traffic Signal Control with Multi-Agent RL

A Python simulation and desktop demo for adaptive control of four connected traffic intersections. Each intersection has its own agent; the project compares tabular Q-Learning and a NumPy DQN with fixed-time and rule-based baselines, and explains decisions with SHAP and counterfactuals.

## Highlights

- 2×2 network with low, medium, and high synthetic traffic.
- Four local signal agents; actions are keep, switch, and extend green.
- Q-Learning and DQN, plus fixed-time, random, and longest-queue baselines.
- Explainable decisions with SHAP and counterfactual examples.
- Tkinter GUI in `Bonus/` for live simulation.
- On 10 unseen test seeds, DQN reduced average waiting time versus Fixed-15s by 47% (low), 36% (medium), and 47% (high) in this simulator.

## Run the console demo

Use Python 3.11 or 3.12. From `Final Project Implementation/Project`:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python demo.py --level medium --seed 1000
```

The demo uses the trained models in `results/models/` and writes example output under `results/demo/`.

## Run the GUI

After setting up the same virtual environment, double-click `Bonus/run_gui.bat`. You can select DQN, Masked DQN, Q-Learning, or a baseline and view the signal phases, queues, and episode metrics.

## Repository layout

- `Final Project Implementation/Project/`: simulator, agents, training, evaluation, XAI, trained models, and console demo.
- `Bonus/`: optional GUI and launch instructions.

## Scope

The simulator uses synthetic traffic and a simplified 2×2 road network. Results describe this simulator and are not real-world traffic forecasts.
