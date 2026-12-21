"""Phase 3 experiments: improvements suggested by the Phase 2 results.

    python run_phase3_experiments.py train  [--budget 240]
    python run_phase3_experiments.py report

Variants (all compared with the Phase 2 agents):
  double_dqn : Double DQN (the online network selects, the target network evaluates)
  masked_dqn : DQN that never chooses an action the environment ignores
  masked_q   : Q-Learning that never chooses an action the environment ignores
  mixed_dqn / mixed_q : agents trained on a cycle of all traffic levels, tested on
               seen levels, unseen levels (lighter, heavier and overloaded traffic) and
               traffic that changes during the episode (rush hour).
"""
import argparse
import json
import time

import numpy as np
from scipy import stats

from config import (
    TRAFFIC_LEVELS,
    GENERALIZATION_ARRIVAL_PROBABILITIES,
    EVALUATION_SEEDS,
    INTERSECTION_IDS,
    LOGS_DIR,
    FIGURES_DIR,
    MODELS_DIR,
    RESULTS_DIR,
    create_output_dirs
)
from agents.rule_based_agent import LongestQueueAgent
from agents.fixed_time_agent import FixedTimeAgent
from agents.dqn_agent import save_dqn_agents, load_dqn_agents
from environment.traffic_env import TrafficSignalEnv
from environment.scenarios import ShiftingTrafficEnv
from training.episode_runner import build_agents
from training.dqn_trainer import train_dqn
from training.q_learning_trainer import train_q_learning, save_agents, load_agents
from training.mixed_trainer import train_mixed
from evaluation.evaluate import evaluate_controller, evaluate_environment, summarize, rollout_with_trace
from evaluation.convergence import analyze_checkpoints
from run_dqn_experiments import get_best_params as best_dqn_params, serializable
from run_q_learning_experiments import get_best_params as best_q_params, read_json, write_json, write_csv

DQN_EPISODES = 400
Q_EPISODES = 800
MIXED_DQN_EPISODES = 900
MIXED_Q_EPISODES = 1200
RUNS = 3

VARIANTS = {
    "double_dqn": {"kind": "dqn", "update": {"double": True}, "episodes": DQN_EPISODES, "label": "DQN (double)"},
    "masked_dqn": {"kind": "dqn", "update": {"mask_invalid": True}, "episodes": DQN_EPISODES, "label": "DQN (masked)"},
    "masked_q": {"kind": "q", "update": {"mask_invalid": True}, "episodes": Q_EPISODES, "label": "Q-Learning (masked)"}
}

SCENARIOS = {
    **{level: (lambda seed, level=level: TrafficSignalEnv(level, seed=seed)) for level in TRAFFIC_LEVELS},
    **{
        level: (lambda seed, level=level: TrafficSignalEnv(level, seed=seed))
        for level in GENERALIZATION_ARRIVAL_PROBABILITIES
    },
    "rush_up": lambda seed: ShiftingTrafficEnv("low", "high", seed=seed),
    "rush_down": lambda seed: ShiftingTrafficEnv("high", "low", seed=seed)
}

UNSEEN = ("light_mid", "mid_heavy", "overload", "rush_up", "rush_down")


def cache_path(name):
    return LOGS_DIR / f"phase3_{name}.json"


# ---------------------------------------------------------------- training
def train_variant(name, level):
    spec = VARIANTS[name]

    if spec["kind"] == "dqn":
        params = {**best_dqn_params(), **spec["update"]}
    else:
        params = {**best_q_params(), **spec["update"]}

    runs = []
    best = None

    for run in range(RUNS):
        start = time.time()

        if spec["kind"] == "dqn":
            result = train_dqn(level, spec["episodes"], params, run_seed=run, eval_every=20)
        else:
            result = train_q_learning(level, spec["episodes"], params, run_seed=run, eval_every=20)

        analysis = analyze_checkpoints(*zip(*result["checkpoints"]))
        rows = evaluate_controller(level, lambda: result["agents"], EVALUATION_SEEDS)

        runs.append({
            "run": run,
            "checkpoints": result["checkpoints"],
            "test_rows": rows,
            "plateau": analysis["plateau"],
            "convergence_episode": analysis["convergence_episode"]
        })

        if best is None or analysis["plateau"] > best:
            best = analysis["plateau"]

            if spec["kind"] == "dqn":
                save_dqn_agents(result["agents"], str(MODELS_DIR / f"{name}_{level}"))
            else:
                save_agents(result["agents"], MODELS_DIR / f"{name}_{level}")

        print(f"{name} {level} run {run}: test reward {summarize(rows)['reward']:.1f} ({time.time() - start:.0f}s)")

    write_json(cache_path(f"{name}_{level}"), {"variant": name, "level": level, "runs": runs})


def train_mixed_variant(kind):
    name = f"mixed_{kind}"
    params = best_dqn_params() if kind == "dqn" else best_q_params()
    episodes = MIXED_DQN_EPISODES if kind == "dqn" else MIXED_Q_EPISODES

    runs = []
    best = None

    for run in range(RUNS):
        start = time.time()

        result = train_mixed(kind, episodes, params, run_seed=run)

        analysis = analyze_checkpoints(*zip(*result["checkpoints"]))

        scenario_rows = {
            scenario: evaluate_environment(make_env, lambda: result["agents"], EVALUATION_SEEDS)
            for scenario, make_env in SCENARIOS.items()
        }

        runs.append({
            "run": run,
            "checkpoints": result["checkpoints"],
            "plateau": analysis["plateau"],
            "scenario_rows": scenario_rows
        })

        if best is None or analysis["plateau"] > best:
            best = analysis["plateau"]

            if kind == "dqn":
                save_dqn_agents(result["agents"], str(MODELS_DIR / "mixed_dqn"))
            else:
                save_agents(result["agents"], MODELS_DIR / "mixed_q")

        print(f"{name} run {run}: mean test reward over seen levels "
              f"{np.mean([summarize(scenario_rows[l])['reward'] for l in TRAFFIC_LEVELS]):.1f} ({time.time() - start:.0f}s)")

    write_json(cache_path(name), {"variant": name, "runs": runs})


def stage_train(budget):
    create_output_dirs()

    deadline = time.time() + budget

    jobs = [(name, level) for name in VARIANTS for level in TRAFFIC_LEVELS]
    jobs += [("mixed", "dqn"), ("mixed", "q")]

    for name, detail in jobs:
        key = f"{name}_{detail}"

        if cache_path(key).exists():
            continue

        if time.time() > deadline:
            print("Time budget reached. Re-run the same command to continue.")
            return

        if name == "mixed":
            train_mixed_variant(detail)
        else:
            train_variant(name, detail)

    print("All Phase 3 training finished.")


# ------------------------------------------------------------------ report
def pooled(rows_by_run_key):
    return [row for run in rows_by_run_key for row in run]


def per_seed(rows, key):
    grouped = {}

    for row in rows:
        grouped.setdefault(row["seed"], []).append(row[key])

    return np.array([np.mean(grouped[seed]) for seed in sorted(grouped)])


def paired(rows_a, rows_b, key):
    a, b = per_seed(rows_a, key), per_seed(rows_b, key)
    difference = a - b

    if np.allclose(difference, 0):
        return float(difference.mean()), 1.0

    return float(difference.mean()), float(stats.ttest_rel(a, b).pvalue)


def load_rows():
    """Test rows of every variant and level (3 runs x 10 seeds)."""
    rows = {}

    for level in TRAFFIC_LEVELS:
        dqn = read_json(LOGS_DIR / f"dqn_train_{level}.json")
        q = read_json(LOGS_DIR / f"q_learning_train_{level}.json")

        rows[("DQN", level)] = pooled([r["test_rows"] for r in dqn["runs"]])
        rows[("Q-Learning", level)] = pooled([r["test_rows"] for r in q["runs"]])

        for name, spec in VARIANTS.items():
            cache = read_json(cache_path(f"{name}_{level}"))
            rows[(spec["label"], level)] = pooled([r["test_rows"] for r in cache["runs"]])

    for kind, label in (("dqn", "DQN (mixed traffic)"), ("q", "Q-Learning (mixed traffic)")):
        cache = read_json(cache_path(f"mixed_{kind}"))

        for scenario in SCENARIOS:
            rows[(label, scenario)] = pooled([r["scenario_rows"][scenario] for r in cache["runs"]])

    return rows


def stage_report():
    create_output_dirs()

    for key in [f"{n}_{l}" for n in VARIANTS for l in TRAFFIC_LEVELS] + ["mixed_dqn", "mixed_q"]:
        if not cache_path(key).exists():
            raise SystemExit(f"Run the 'train' stage first (missing {key}).")

    rows = load_rows()

    # ---------------- table A: variants on the seen levels
    variant_labels = ["DQN", "DQN (double)", "DQN (masked)", "DQN (mixed traffic)",
                      "Q-Learning", "Q-Learning (masked)", "Q-Learning (mixed traffic)"]

    table_rows = []

    for level in TRAFFIC_LEVELS:
        for label in variant_labels:
            s = summarize(rows[(label, level)])

            table_rows.append({
                "level": level,
                "variant": label,
                "episodes": len(rows[(label, level)]),
                "avg_cumulative_reward": round(s["reward"], 1),
                "reward_std": round(s["reward_std"], 1),
                "avg_waiting_time": round(s["avg_wait"], 2),
                "avg_queue_length": round(s["avg_queue"], 2),
                "avg_trip_time": round(s["avg_trip"], 2),
                "completion_rate": round(s["completion_rate"], 3)
            })

    write_csv(LOGS_DIR / "phase3_variants.csv", table_rows)

    # ---------------- statistical tests
    comparisons = [
        ("DQN (double)", "DQN"),
        ("DQN (masked)", "DQN"),
        ("DQN (mixed traffic)", "DQN"),
        ("Q-Learning (masked)", "Q-Learning"),
        ("Q-Learning (mixed traffic)", "Q-Learning")
    ]

    tests = []

    for level in TRAFFIC_LEVELS:
        for first, second in comparisons:
            for key, name in (("reward", "reward"), ("avg_wait", "waiting time")):
                difference, p_value = paired(rows[(first, level)], rows[(second, level)], key)

                tests.append({
                    "level": level,
                    "comparison": f"{first} vs {second}",
                    "metric": name,
                    "mean_difference": round(difference, 3),
                    "p_value": round(p_value, 4),
                    "significant_5pct": p_value < 0.05
                })

    write_csv(LOGS_DIR / "phase3_statistical_tests.csv", tests)

    # ---------------- convergence of the variants
    convergence_rows = []

    for name, spec in VARIANTS.items():
        for level in TRAFFIC_LEVELS:
            cache = read_json(cache_path(f"{name}_{level}"))

            convergence_rows.append({
                "variant": spec["label"],
                "level": level,
                "plateau_reward": round(float(np.mean([r["plateau"] for r in cache["runs"]])), 1),
                "convergence_episodes": [r["convergence_episode"] for r in cache["runs"]]
            })

    write_csv(LOGS_DIR / "phase3_convergence.csv", convergence_rows)

    # ---------------- rejected decisions (masking)
    models = {
        "DQN": load_dqn_agents(str(MODELS_DIR / "dqn_medium"), INTERSECTION_IDS),
        "DQN (masked)": load_dqn_agents(str(MODELS_DIR / "masked_dqn_medium"), INTERSECTION_IDS),
        "Q-Learning": load_agents(MODELS_DIR / "q_learning_medium"),
        "Q-Learning (masked)": load_agents(MODELS_DIR / "masked_q_medium")
    }

    rejected_rows = []

    for name, agents in models.items():
        rejected = []

        for seed in EVALUATION_SEEDS[:5]:
            trace = rollout_with_trace("medium", agents, seed=seed)

            # yellow decisions are always ignored; count the other ones
            rejected += [
                not row["applied"] for row in trace if row["state"][5] == 0
            ]

        rejected_rows.append({
            "agent": name,
            "decisions_counted": len(rejected),
            "rejected_share": round(float(np.mean(rejected)), 4)
        })

    write_csv(LOGS_DIR / "phase3_rejected_decisions.csv", rejected_rows)

    # ---------------- generalisation (single best models)
    specialists = {
        "DQN (low model)": lambda: load_dqn_agents(str(MODELS_DIR / "dqn_low"), INTERSECTION_IDS),
        "DQN (medium model)": lambda: load_dqn_agents(str(MODELS_DIR / "dqn_medium"), INTERSECTION_IDS),
        "DQN (high model)": lambda: load_dqn_agents(str(MODELS_DIR / "dqn_high"), INTERSECTION_IDS),
        "DQN (mixed traffic)": lambda: load_dqn_agents(str(MODELS_DIR / "mixed_dqn"), INTERSECTION_IDS),
        "Q-Learning (medium model)": lambda: load_agents(MODELS_DIR / "q_learning_medium"),
        "Q-Learning (mixed traffic)": lambda: load_agents(MODELS_DIR / "mixed_q"),
        "LongestQueue": lambda: build_agents(LongestQueueAgent),
        "Fixed-15s": lambda: FixedTimeAgent(15)
    }

    generalization_rows = []

    for scenario in UNSEEN:
        for name, factory in specialists.items():
            agents = factory()

            if hasattr(agents, "items"):
                for agent in agents.values():
                    if hasattr(agent, "set_training"):
                        agent.set_training(False)

            result = evaluate_environment(SCENARIOS[scenario], lambda: agents, EVALUATION_SEEDS)
            s = summarize(result)

            generalization_rows.append({
                "scenario": scenario,
                "controller": name,
                "avg_cumulative_reward": round(s["reward"], 1),
                "reward_std": round(s["reward_std"], 1),
                "avg_waiting_time": round(s["avg_wait"], 2),
                "avg_queue_length": round(s["avg_queue"], 2),
                "avg_trip_time": round(s["avg_trip"], 2),
                "completion_rate": round(s["completion_rate"], 3)
            })

    write_csv(LOGS_DIR / "phase3_generalization.csv", generalization_rows)

    make_figures(table_rows, generalization_rows, rejected_rows)
    write_markdown(table_rows, tests, convergence_rows, rejected_rows, generalization_rows)

    print("Report stage finished. See results/logs/phase3_*.csv, results/figures/phase3_*.png and results/PHASE3_RESULTS.md")


def make_figures(table_rows, generalization_rows, rejected_rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {
        "DQN": "#9467bd", "DQN (double)": "#c5b0d5", "DQN (masked)": "#7f3fbf", "DQN (mixed traffic)": "#e377c2",
        "Q-Learning": "#1f77b4", "Q-Learning (masked)": "#17becf", "Q-Learning (mixed traffic)": "#aec7e8"
    }

    figure, axes = plt.subplots(1, 3, figsize=(18, 5))

    labels = ["DQN", "DQN (double)", "DQN (masked)", "DQN (mixed traffic)",
              "Q-Learning", "Q-Learning (masked)", "Q-Learning (mixed traffic)"]

    for axis, level in zip(axes, TRAFFIC_LEVELS):
        selected = {r["variant"]: r for r in table_rows if r["level"] == level}

        axis.bar(range(len(labels)), [selected[l]["avg_cumulative_reward"] for l in labels],
                 yerr=[selected[l]["reward_std"] for l in labels], capsize=3,
                 color=[colors[l] for l in labels])
        axis.set_xticks(range(len(labels)))
        axis.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
        axis.set_title(f"{level.capitalize()} traffic")
        axis.set_ylabel("Average cumulative reward")
        axis.grid(axis="y", alpha=0.3)

    figure.suptitle("Phase 3 variants on the seen traffic levels (3 runs x 10 test seeds)")
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "phase3_variants_reward.png", dpi=150)
    plt.close(figure)

    # generalisation
    controllers = []

    for row in generalization_rows:
        if row["controller"] not in controllers:
            controllers.append(row["controller"])

    figure, axes = plt.subplots(1, len(UNSEEN), figsize=(22, 5))

    palette = plt.get_cmap("tab10")

    for axis, scenario in zip(axes, UNSEEN):
        selected = {r["controller"]: r for r in generalization_rows if r["scenario"] == scenario}

        axis.bar(range(len(controllers)), [selected[c]["avg_waiting_time"] for c in controllers],
                 color=[palette(i) for i in range(len(controllers))])
        axis.set_xticks(range(len(controllers)))
        axis.set_xticklabels(controllers, rotation=45, ha="right", fontsize=7)
        axis.set_title(scenario)
        axis.set_ylabel("Average waiting time (s)")
        axis.grid(axis="y", alpha=0.3)

    figure.suptitle("Generalisation to unseen traffic (lower waiting time is better)")
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "phase3_generalization.png", dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7, 4))

    axis.bar([r["agent"] for r in rejected_rows], [100 * r["rejected_share"] for r in rejected_rows],
             color=["#9467bd", "#7f3fbf", "#1f77b4", "#17becf"])
    axis.set_ylabel("Decisions ignored by the environment (%)")
    axis.set_title("Effect of action masking (medium traffic)")
    axis.tick_params(axis="x", rotation=20)
    axis.grid(axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "phase3_action_masking.png", dpi=150)
    plt.close(figure)


def write_markdown(table_rows, tests, convergence_rows, rejected_rows, generalization_rows):
    lines = [
        "# Phase 3 Results (auto-generated)",
        "",
        f"Variants trained with {RUNS} runs per traffic level; test on {len(EVALUATION_SEEDS)} unseen seeds.",
        "",
        "## Variants on the seen traffic levels",
        ""
    ]

    for level in TRAFFIC_LEVELS:
        lines += [f"### {level.capitalize()} traffic", "",
                  "| Variant | Avg cumulative reward | Avg waiting time (s) | Avg queue length | Avg trip time (s) | Completion |",
                  "|---|---:|---:|---:|---:|---:|"]

        for r in table_rows:
            if r["level"] == level:
                lines.append(
                    f"| {r['variant']} | {r['avg_cumulative_reward']} +/- {r['reward_std']} | {r['avg_waiting_time']} "
                    f"| {r['avg_queue_length']} | {r['avg_trip_time']} | {r['completion_rate']} |"
                )

        lines.append("")

    lines += ["## Statistical tests (paired t-test over the test seeds)", "",
              "| Level | Comparison | Metric | Mean difference | p-value | Significant (5%) |",
              "|---|---|---|---:|---:|---|"]

    for r in tests:
        lines.append(f"| {r['level']} | {r['comparison']} | {r['metric']} | {r['mean_difference']} | {r['p_value']} | {'yes' if r['significant_5pct'] else 'no'} |")

    lines += ["", "## Decisions ignored by the environment (medium traffic)", "",
              "| Agent | Decisions counted | Ignored share |", "|---|---:|---:|"]

    for r in rejected_rows:
        lines.append(f"| {r['agent']} | {r['decisions_counted']} | {100 * r['rejected_share']:.1f}% |")

    lines += ["", "## Generalisation to unseen traffic (single best models, 10 seeds)", ""]

    for scenario in UNSEEN:
        lines += [f"### {scenario}", "",
                  "| Controller | Avg cumulative reward | Avg waiting time (s) | Avg queue length | Avg trip time (s) | Completion |",
                  "|---|---:|---:|---:|---:|---:|"]

        for r in generalization_rows:
            if r["scenario"] == scenario:
                lines.append(
                    f"| {r['controller']} | {r['avg_cumulative_reward']} +/- {r['reward_std']} | {r['avg_waiting_time']} "
                    f"| {r['avg_queue_length']} | {r['avg_trip_time']} | {r['completion_rate']} |"
                )

        lines.append("")

    lines += ["## Convergence of the variants", "",
              "| Variant | Level | Plateau reward (validation) | Convergence episode per run |", "|---|---|---:|---|"]

    for r in convergence_rows:
        lines.append(f"| {r['variant']} | {r['level']} | {r['plateau_reward']} | {r['convergence_episodes']} |")

    with open(RESULTS_DIR / "PHASE3_RESULTS.md", "w", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("train", "report"))
    parser.add_argument("--budget", type=float, default=240)
    arguments = parser.parse_args()

    if arguments.stage == "train":
        stage_train(arguments.budget)
    else:
        stage_report()


if __name__ == "__main__":
    main()
