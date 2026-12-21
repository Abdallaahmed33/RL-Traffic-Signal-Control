# Bonus GUI

This folder adds a graphical interface for the traffic-signal project. It uses
the existing Phase 3 simulator, trained Q-Learning and DQN models, and baseline
controllers. It does not replace or retrain any project model.

## Run

Open PowerShell in this folder and run:

```powershell
& "..\Final Project Implementation\Project\.venv\Scripts\python.exe" .\traffic_gui.py
```

If the project virtual environment is not available, install the packages from
the final implementation folder, then run the script with that Python:

```powershell
python -m pip install -r "..\Final Project Implementation\Project\requirements.txt"
python .\traffic_gui.py
```

## What it shows

- Select DQN, Masked DQN, Q-Learning, LongestQueue, Fixed-15s, Fixed-30s, or Random.
- Select low, medium, or high traffic and a reproducible random seed.
- Watch all four intersections update during a 600-second simulated episode.
- See each signal phase, both directional queues, neighbor pressure, and the
  agent's last action, including whether the environment applied it.
- Track episode reward, average wait, average queue, trip time, and completion.
- Pause, resume, or restart the episode and adjust its animation speed.

The interface requires the trained model files already present in
`Final Project Implementation/Project/results/models` when DQN or Q-Learning
is selected. Baseline controllers run without trained model files.
