"""Live demonstration of the whole system (Phase 2).

Shows, in about 10 seconds:
  1. the multi-agent environment (four intersections, one agent each),
  2. the two RL techniques (Q-Learning and DQN) against the baselines,
  3. the decisions of two agents (I1 and I2) and how they interact,
  4. the explanation of real decisions with SHAP and counterfactuals,
  5. the quality checks of the explanations.

Run from the project root (the trained models in results/models are needed):

    python demo.py [--level medium] [--seed 1000] [--no-figures]
"""
import argparse
import sys

import numpy as np

from config import (
    TRAFFIC_LEVELS,
    EVALUATION_SEEDS,
    VALIDATION_SEEDS,
    INTERSECTION_IDS,
    STATE_FEATURES,
    MODELS_DIR,
    LOGS_DIR,
    RESULTS_DIR,
    MAX_EPISODE_STEPS,
    create_output_dirs
)
from agents.dqn_agent import load_dqn_agents
from training.q_learning_trainer import load_agents
from evaluation.evaluate import evaluate_controller, summarize, rollout_with_trace
from run_q_learning_experiments import baseline_controllers, read_json
from xai.models import PolicyModel, SHORT_LABELS, action_name
from xai.shap_explainer import ShapExplainer
from xai.narrative import explain_decision

DEMO_DIR = RESULTS_DIR / "demo"


class Tee:
    """Writes everything to the screen and to a text file."""

    def __init__(self, path):
        self.file = open(path, "w", encoding="utf-8")

    def write(self, text):
        sys.__stdout__.write(text)
        self.file.write(text)

    def flush(self):
        sys.__stdout__.flush()
        self.file.flush()


def heading(number, title):
    print("\n" + "=" * 78)
    print(f"[{number}/5] {title}")
    print("=" * 78)


def table(header, rows):
    widths = [max(len(str(item)) for item in column) for column in zip(header, *rows)]

    print("  ".join(str(h).ljust(w) for h, w in zip(header, widths)))
    print("  ".join("-" * w for w in widths))

    for row in rows:
        print("  ".join(str(item).ljust(w) for item, w in zip(row, widths)))


def background_states(agents, level, count=40):
    rows = []

    for seed in VALIDATION_SEEDS[:2]:
        rows += [r["state"] for r in rollout_with_trace(level, agents, seed=seed)]

    rows = np.array(rows, dtype=float)

    return rows[np.random.default_rng(0).choice(len(rows), size=count, replace=False)]


def pick_decisions(trace, models, wanted):
    """For every wanted intersection, a confident, effective decision."""
    picked = []

    for intersection_id, action, label in wanted:
        best = None

        for row in trace:
            state = np.array(row["state"], dtype=float)

            if (
                row["intersection"] == intersection_id
                and row["applied"]
                and state[STATE_FEATURES.index("is_yellow")] == 0
                and row["action"] == action
            ):
                confidence = models[intersection_id].confidence(state)

                if best is None or confidence > best[0]:
                    best = (confidence, row)

        if best is not None:
            picked.append((intersection_id, label, best[1]))

    return picked


def save_explanation_figure(path, title, explanation):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    values = explanation["margin_shap"]
    observation = explanation["observation"]

    order = np.argsort(np.abs(values))

    figure, axis = plt.subplots(figsize=(7, 4))
    axis.barh(
        [f"{SHORT_LABELS[STATE_FEATURES[i]]} = {observation[i]:g}" for i in order],
        values[order],
        color=["#2ca02c" if values[i] > 0 else "#d62728" for i in order]
    )
    axis.axvline(0, color="black", lw=0.8)
    axis.set_xlabel("SHAP contribution (green: towards the chosen action)")
    axis.set_title(title, fontsize=10)
    axis.grid(axis="x", alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--level", choices=TRAFFIC_LEVELS, default="medium")
    parser.add_argument("--seed", type=int, default=EVALUATION_SEEDS[0])
    parser.add_argument("--no-figures", action="store_true")
    arguments = parser.parse_args()

    create_output_dirs()
    DEMO_DIR.mkdir(parents=True, exist_ok=True)

    sys.stdout = Tee(DEMO_DIR / "demo_output.txt")

    level, seed = arguments.level, arguments.seed

    dqn_agents = load_dqn_agents(str(MODELS_DIR / f"dqn_{level}"), INTERSECTION_IDS)
    q_agents = load_agents(MODELS_DIR / f"q_learning_{level}")

    # ------------------------------------------------------------------ 1
    heading(1, "Multi-agent environment")
    print("Network: 2x2 grid of signalised intersections (I1, I2, I3, I4). Every intersection is controlled")
    print("by its own agent. Each agent observes 8 features of its intersection:")
    print("  " + ", ".join(STATE_FEATURES))
    print("and chooses one of three actions: keep, switch (change phase) or extend (+5 s of green).")
    print("Reward: penalty for queues and waiting time, bonus for vehicles that pass.")
    print("Interaction: vehicles leaving one intersection join the queues of its neighbours, and")
    print("the neighbour queue pressure is part of every agent's state and reward.")
    print(f"Scenario: {level} traffic, seed {seed}, {MAX_EPISODE_STEPS} decisions of 5 s per agent.")

    # ------------------------------------------------------------------ 2
    heading(2, "Two RL techniques and the baselines (same traffic, same seed)")

    controllers = {
        "DQN": lambda: dqn_agents,
        "Q-Learning": lambda: q_agents,
        **baseline_controllers()
    }

    rows = []

    for name in ("DQN", "Q-Learning", "LongestQueue", "Fixed-15s", "Fixed-30s", "Random"):
        result = evaluate_controller(level, controllers[name], [seed])[0]

        rows.append([
            name,
            f"{result['reward']:.1f}",
            f"{result['avg_wait']:.2f}",
            f"{result['avg_queue']:.2f}",
            f"{result['avg_trip']:.1f}",
            f"{result['completion_rate']:.3f}",
            f"{result['exec_time']:.3f}",
            "  ".join(f"{result['reward_' + i]:.0f}" for i in INTERSECTION_IDS)
        ])

    table(
        ["Controller", "Reward", "Wait (s)", "Queue", "Trip (s)", "Completed", "Exec (s)", "Reward I1 I2 I3 I4"],
        rows
    )

    print("\nAverage over 10 test seeds (from results/DQN_COMPARISON_RESULTS.md): DQN is the best")
    print("controller at every traffic level, Q-Learning is better than both fixed-time controllers.")

    # ------------------------------------------------------------------ 3
    heading(3, "Decisions of two agents (I1 and I2) and their interaction")

    traces = {
        "DQN": rollout_with_trace(level, dqn_agents, seed=seed),
        "Q-Learning": rollout_with_trace(level, q_agents, seed=seed)
    }

    for name in ("DQN", "Q-Learning"):
        for intersection_id in ("I1", "I2"):
            print(f"\n{name} - agent {intersection_id} (first decisions)")

            selected = [r for r in traces[name] if r["intersection"] == intersection_id][:10]

            table(
                ["t (s)", "queue NS", "queue EW", "phase", "green (s)", "neighbour", "action", "applied", "reward"],
                [
                    [
                        f"{r['time']:g}",
                        f"{r['state'][0]:g}", f"{r['state'][1]:g}",
                        "NS" if r["state"][4] == 0 else "EW",
                        f"{r['state'][6]:g}",
                        f"{r['state'][7]:.1f}",
                        r["action_name"],
                        "yes" if r["applied"] else "no",
                        f"{r['reward']:.2f}"
                    ]
                    for r in selected
                ]
            )

    print("\nThe 'neighbour' column is the queue pressure coming from the neighbouring intersections:")
    print("it is part of each agent's state, so the agents react to each other through the traffic.")

    # ------------------------------------------------------------------ 4
    heading(4, "Explaining real decisions (SHAP + counterfactual explanations)") # Explanation of actual agent decisions using XAI 

    figures = []

    for model_name, agents in (("DQN", dqn_agents), ("Q-Learning", q_agents)):
        background = background_states(agents, level)

        models = {}

        for i in INTERSECTION_IDS:
            models[i] = PolicyModel(agents[i], model_name)
            models[i].calibrate(np.array([r["state"] for r in traces[model_name] if r["intersection"] == i], dtype=float))

        wanted = [("I1", 1, "switch"), ("I2", 2, "extend")]

        for intersection_id, label, row in pick_decisions(traces[model_name], models, wanted):
            state = np.array(row["state"], dtype=float)

            explainer = ShapExplainer(models[intersection_id], background)
            explanation = explain_decision(explainer, state)

            print(f"\n{model_name} - agent {intersection_id}, t = {row['time']:g} s")
            print("State: " + ", ".join(f"{SHORT_LABELS[n]} = {v:g}" for n, v in zip(STATE_FEATURES, state)))
            print(explanation["text"])

            if not arguments.no_figures:
                path = DEMO_DIR / f"explanation_{model_name.replace('-', '').lower()}_{intersection_id}_{label}.png"
                save_explanation_figure(
                    path,
                    f"{model_name}, {intersection_id}: {action_name(explanation['chosen'])} "
                    f"(vs {action_name(explanation['runner_up'])})",
                    explanation
                )
                figures.append(path.name)

    if figures:
        print("\nSHAP figures saved in results/demo/: " + ", ".join(figures))

    # ------------------------------------------------------------------ 5
    heading(5, "Do the explanations deserve trust?")

    cache = read_json(LOGS_DIR / f"xai_{level}.json")

    if cache is None:
        print("Run 'python run_xai_experiments.py analyze' to create the quality checks.")
    else:
        header = ["Check", "DQN", "Q-Learning"]
        d, q = cache["models"]["DQN"], cache["models"]["Q-Learning"]

        table(header, [
            ["SHAP sums to the prediction (max error)", f"{d['efficiency_error']:.1e}", f"{q['efficiency_error']:.1e}"],
            ["Decisions changed by removing the top-1 SHAP feature", f"{100 * d['deletion']['1']['top_shap']:.0f}%", f"{100 * q['deletion']['1']['top_shap']:.0f}%"],
            ["... by removing a random feature", f"{100 * d['deletion']['1']['random']:.0f}%", f"{100 * q['deletion']['1']['random']:.0f}%"],
            ["Counterfactual found for the decision", f"{100 * d['counterfactual']['validity']:.0f}%", f"{100 * q['counterfactual']['validity']:.0f}%"],
            ["Features changed by a counterfactual (mean)", f"{d['counterfactual']['mean_features_changed']:.2f}", f"{q['counterfactual']['mean_features_changed']:.2f}"],
            ["Rule tree reproduces the agent (fidelity)", f"{100 * d['surrogate']['fidelity']:.0f}%", f"{100 * q['surrogate']['fidelity']:.0f}%"],
            ["Waiting-time features: share of SHAP", f"{100 * (d['shap_share']['waiting_north_south'] + d['shap_share']['waiting_east_west']):.1f}%", f"{100 * (q['shap_share']['waiting_north_south'] + q['shap_share']['waiting_east_west']):.1f}%"]
        ])

        print("\nThe Q-Learning agents do not use the waiting-time features (reduced state), and SHAP")
        print("correctly gives them exactly 0%: a built-in check that the explanations are faithful.")

    print("\nDemo finished. The text of this demo is saved in results/demo/demo_output.txt")


if __name__ == "__main__":
    main()
