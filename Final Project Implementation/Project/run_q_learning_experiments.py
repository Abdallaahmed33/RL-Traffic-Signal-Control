"""Q-Learning experiments (Person 2): tuning, training, evaluation, convergence.

Run from the project root, one stage at a time (every stage caches its results
in results/logs, so a stage that hits its time budget can simply be re-run):

    python run_q_learning_experiments.py tune   [--budget 240]
    python run_q_learning_experiments.py train  [--budget 240] [--episodes 800] [--runs 3]
    python run_q_learning_experiments.py report

tune   : grid search of alpha / gamma / state representation / epsilon schedule
         on validation seeds.
train  : trains independent Q-Learning agents for each traffic level
         (several runs), evaluates them on the test seeds and saves the models.
report : evaluates the baselines, runs the convergence analysis, and creates the
         tables (CSV + Markdown) and the figures.
"""
import argparse
import csv
import itertools
import json
import time

import numpy as np

from config import (
    TRAFFIC_LEVELS,
    EVALUATION_SEEDS,
    VALIDATION_SEEDS,
    FIXED_BASELINE_GREEN_TIMES,
    INTERSECTION_IDS,
    LOGS_DIR,
    FIGURES_DIR,
    MODELS_DIR,
    ACTION_NAMES,
    Q_LEARNING_PARAMS,
    RESULTS_DIR,
    create_output_dirs
)
from agents.fixed_time_agent import FixedTimeAgent
from agents.random_agent import RandomAgent
from agents.rule_based_agent import LongestQueueAgent
from training.episode_runner import build_agents
from training.q_learning_trainer import (
    train_q_learning,
    save_agents,
    load_agents
)
from evaluation.evaluate import (
    evaluate_controller,
    summarize,
    rollout_with_trace
)
from evaluation.convergence import (
    analyze_checkpoints,
    analyze_stability,
    moving_average
)

TUNING_LEVELS = ("medium", "high")
TUNING_SEEDS = (1, 2)
TUNING_EPISODES = 300
TUNING_EVAL_EVERY = 50

TUNING_CACHE = LOGS_DIR / "q_learning_tuning_cache.json"
BEST_PARAMS_FILE = LOGS_DIR / "q_learning_best_params.json"

CONTROLLER_ORDER = (
    "Q-Learning",
    "LongestQueue",
    "Fixed-15s",
    "Fixed-30s",
    "Random"
)


# ----------------------------------------------------------------- helpers
def read_json(path, default=None):
    if path.exists():
        with open(path, encoding="utf-8") as file:
            return json.load(file)

    return default


def write_json(path, data):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def params_key(params):
    return json.dumps(params, sort_keys=True)


def get_best_params():
    stored = read_json(BEST_PARAMS_FILE)

    if stored is None:
        return dict(Q_LEARNING_PARAMS)

    return {**Q_LEARNING_PARAMS, **stored["params"]}


def baseline_controllers():
    controllers = {}

    for green_time in FIXED_BASELINE_GREEN_TIMES:
        controllers[f"Fixed-{green_time}s"] = (
            lambda green_time=green_time: FixedTimeAgent(green_time)
        )

    controllers["Random"] = lambda: build_agents(RandomAgent, seed=0)
    controllers["LongestQueue"] = lambda: build_agents(LongestQueueAgent)

    return controllers


# ------------------------------------------------------------------ tuning
def tuning_configs():
    configs = []

    for alpha, gamma, use_waiting in itertools.product(
        (0.1, 0.3), (0.6, 0.9, 0.95), (True, False)
    ):
        configs.append({
            **Q_LEARNING_PARAMS,
            "alpha": alpha,
            "gamma": gamma,
            "use_waiting": use_waiting
        })

    return configs


def epsilon_configs(base):
    configs = []

    for epsilon_min, fraction in itertools.product((0.02, 0.1), (0.4, 0.7)):
        configs.append({
            **base,
            "epsilon_min": epsilon_min,
            "epsilon_decay_fraction": fraction
        })

    return configs


def run_tuning_config(params):
    scores = {}

    for level in TUNING_LEVELS:
        scores[level] = []

        for seed in TUNING_SEEDS:
            result = train_q_learning(
                level,
                TUNING_EPISODES,
                params,
                run_seed=seed,
                eval_every=TUNING_EVAL_EVERY,
                eval_seeds=VALIDATION_SEEDS
            )

            last = [reward for _, reward in result["checkpoints"][-3:]]
            scores[level].append(float(np.mean(last)))

    return scores


def rank_configs(cache):
    entries = list(cache.values())

    ranks = np.zeros(len(entries))
    normalized = np.zeros(len(entries))

    for level in TUNING_LEVELS:
        means = np.array([np.mean(entry["scores"][level]) for entry in entries])
        order = np.argsort(-means)

        level_ranks = np.empty(len(entries))
        level_ranks[order] = np.arange(1, len(entries) + 1)

        ranks += level_ranks / len(TUNING_LEVELS)

        spread = means.max() - means.min()
        normalized += (means - means.min()) / (spread if spread else 1) / len(TUNING_LEVELS)

    rows = []

    for index, entry in enumerate(entries):
        params = entry["params"]

        row = {
            "alpha": params["alpha"],
            "gamma": params["gamma"],
            "state": "full (2916)" if params["use_waiting"] else "reduced (324)",
            "epsilon_min": params["epsilon_min"],
            "epsilon_decay_fraction": params["epsilon_decay_fraction"]
        }

        for level in TUNING_LEVELS:
            row[f"{level}_reward"] = round(float(np.mean(entry["scores"][level])), 1)

        row["mean_rank"] = round(float(ranks[index]), 2)
        row["normalized_score"] = round(float(normalized[index]), 3)
        row["_params"] = params

        rows.append(row)

    rows.sort(key=lambda row: (row["mean_rank"], -row["normalized_score"]))

    return rows


def stage_tune(budget):
    create_output_dirs()

    cache = read_json(TUNING_CACHE, {})
    deadline = time.time() + budget

    def run_missing(configs):
        for params in configs:
            key = params_key(params)

            if key in cache:
                continue

            if time.time() > deadline:
                return False

            start = time.time()
            cache[key] = {"params": params, "scores": run_tuning_config(params)}
            write_json(TUNING_CACHE, cache)

            print(
                f"[{len(cache)}] alpha={params['alpha']} gamma={params['gamma']} "
                f"waiting={params['use_waiting']} eps_min={params['epsilon_min']} "
                f"eps_frac={params['epsilon_decay_fraction']} "
                f"-> {({lvl: round(float(np.mean(s)), 1) for lvl, s in cache[key]['scores'].items()})} "
                f"({time.time() - start:.0f}s)"
            )

        return True

    grid = tuning_configs()

    if not run_missing(grid):
        print("Time budget reached. Re-run the same command to continue.")
        return

    best_so_far = rank_configs({params_key(p): cache[params_key(p)] for p in grid})[0]["_params"]

    if not run_missing(epsilon_configs(best_so_far)):
        print("Time budget reached. Re-run the same command to continue.")
        return

    rows = rank_configs(cache)

    best = rows[0]["_params"]
    write_json(BEST_PARAMS_FILE, {"params": best, "mean_rank": rows[0]["mean_rank"]})

    write_csv(
        LOGS_DIR / "q_learning_tuning.csv",
        [{k: v for k, v in row.items() if k != "_params"} for row in rows]
    )

    print("\nTuning finished. Best parameters:")
    print(json.dumps(best, indent=2))


# ---------------------------------------------------------------- training
def train_cache_path(level):
    return LOGS_DIR / f"q_learning_train_{level}.json"


def stage_train(budget, episodes, runs):
    create_output_dirs()

    params = get_best_params()
    deadline = time.time() + budget

    print("Using parameters:", json.dumps(params))

    for level in TRAFFIC_LEVELS:
        if train_cache_path(level).exists():
            print(f"{level}: already trained (delete {train_cache_path(level).name} to retrain)")
            continue

        if time.time() > deadline:
            print("Time budget reached. Re-run the same command to continue.")
            return

        run_results = []
        best_plateau = None

        for run in range(runs):
            start = time.time()

            result = train_q_learning(
                level, episodes, params, run_seed=run, eval_every=20
            )

            analysis = analyze_checkpoints(*zip(*result["checkpoints"]))

            rows = evaluate_controller(level, lambda: result["agents"], EVALUATION_SEEDS)

            run_results.append({
                "run": run,
                "checkpoints": result["checkpoints"],
                "history": result["history"],
                "test_rows": rows
            })

            if best_plateau is None or analysis["plateau"] > best_plateau:
                best_plateau = analysis["plateau"]
                save_agents(result["agents"], MODELS_DIR / f"q_learning_{level}")

            print(
                f"{level} run {run}: plateau(validation)={analysis['plateau']:.1f} "
                f"test reward={summarize(rows)['reward']:.1f} ({time.time() - start:.0f}s)"
            )

        write_json(train_cache_path(level), {
            "level": level,
            "episodes": episodes,
            "params": params,
            "runs": run_results
        })

    print("Training finished for all levels.")


# ------------------------------------------------------------------ report
def evaluate_all(level, trained):
    """Test-seed evaluation rows for every controller."""
    rows = {}

    rows["Q-Learning"] = [
        row for run in trained["runs"] for row in run["test_rows"]
    ]

    for name, factory in baseline_controllers().items():
        rows[name] = evaluate_controller(level, factory, EVALUATION_SEEDS)

    return rows


def make_figures(trained_by_level, test_rows, validation_baselines, analyses):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {
        "Q-Learning": "#1f77b4",
        "LongestQueue": "#2ca02c",
        "Fixed-15s": "#ff7f0e",
        "Fixed-30s": "#d62728",
        "Random": "#7f7f7f"
    }

    # ---- learning curves (one figure per level + combined)
    def draw_curve(axis, level):
        trained = trained_by_level[level]

        histories = np.array([
            [row["reward"] for row in run["history"]] for run in trained["runs"]
        ])

        smooth = np.array([moving_average(h, 20) for h in histories])
        episodes = np.arange(1, histories.shape[1] + 1)

        axis.plot(episodes, smooth.mean(axis=0), color="#9ecae1", lw=1.5,
                  label="Training reward (smoothed, with exploration)")
        axis.fill_between(episodes, smooth.min(axis=0), smooth.max(axis=0),
                          color="#9ecae1", alpha=0.3)

        checkpoint_episodes = [c[0] for c in trained["runs"][0]["checkpoints"]]
        checkpoint_rewards = np.array([
            [c[1] for c in run["checkpoints"]] for run in trained["runs"]
        ])

        axis.errorbar(checkpoint_episodes, checkpoint_rewards.mean(axis=0),
                      yerr=checkpoint_rewards.std(axis=0), color="#08519c",
                      marker="o", ms=3, lw=1.8, capsize=2,
                      label="Greedy policy (validation seeds)")

        for name in ("LongestQueue", "Fixed-15s", "Fixed-30s", "Random"):
            axis.axhline(validation_baselines[level][name], color=colors[name],
                         ls="--", lw=1.2, label=f"{name} (baseline)")

        convergence = analyses[level]["mean_convergence_episode"]

        if convergence is not None:
            axis.axvline(convergence, color="black", ls=":", lw=1.2,
                         label=f"Convergence (~episode {convergence:.0f})")

        axis.set_title(f"{level.capitalize()} traffic")
        axis.set_xlabel("Training episode")
        axis.set_ylabel("Total reward (4 intersections)")
        axis.grid(alpha=0.3)

    figure, axes = plt.subplots(1, 3, figsize=(18, 5))

    for axis, level in zip(axes, TRAFFIC_LEVELS):
        draw_curve(axis, level)

    axes[0].legend(fontsize=7, loc="lower right")
    figure.suptitle("Q-Learning learning curves (mean of runs; band = min/max)")
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "q_learning_learning_curves.png", dpi=150)
    plt.close(figure)

    for level in TRAFFIC_LEVELS:
        figure, axis = plt.subplots(figsize=(8, 5))
        draw_curve(axis, level)
        axis.legend(fontsize=8, loc="lower right")
        figure.tight_layout()
        figure.savefig(FIGURES_DIR / f"q_learning_learning_curve_{level}.png", dpi=150)
        plt.close(figure)

    # ---- convergence diagnostics
    figure, axes = plt.subplots(2, 3, figsize=(18, 8))

    for column, level in enumerate(TRAFFIC_LEVELS):
        runs = trained_by_level[level]["runs"]

        td = np.array([[r["mean_abs_td_error"] for r in run["history"]] for run in runs])
        change = np.array([[r["policy_change_rate"] for r in run["history"]] for run in runs])

        episodes = np.arange(1, td.shape[1] + 1)

        axes[0, column].plot(episodes, moving_average(td.mean(axis=0), 10), color="#d62728")
        axes[0, column].set_yscale("log")
        axes[0, column].set_title(f"{level.capitalize()}: mean |TD error|")
        axes[0, column].set_xlabel("Training episode")
        axes[0, column].grid(alpha=0.3)

        axes[1, column].plot(episodes[1:], moving_average(change.mean(axis=0)[1:], 10), color="#2ca02c")
        axes[1, column].set_yscale("log")
        axes[1, column].set_title(f"{level.capitalize()}: fraction of states whose greedy action changed")
        axes[1, column].set_xlabel("Training episode")
        axes[1, column].grid(alpha=0.3)

    figure.suptitle("Convergence diagnostics (Q-table stabilises as both curves fall)")
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "q_learning_convergence_diagnostics.png", dpi=150)
    plt.close(figure)

    # ---- final comparison
    figure, axes = plt.subplots(1, 3, figsize=(18, 5))

    for axis, level in zip(axes, TRAFFIC_LEVELS):
        means = [np.mean([r["reward"] for r in test_rows[level][name]]) for name in CONTROLLER_ORDER]
        stds = [np.std([r["reward"] for r in test_rows[level][name]]) for name in CONTROLLER_ORDER]

        axis.bar(CONTROLLER_ORDER, means, yerr=stds, capsize=4,
                 color=[colors[name] for name in CONTROLLER_ORDER])
        axis.set_title(f"{level.capitalize()} traffic")
        axis.set_ylabel("Average cumulative reward (test seeds)")
        axis.tick_params(axis="x", rotation=30)
        axis.grid(axis="y", alpha=0.3)

    figure.suptitle("Average cumulative reward on the test seeds (higher is better)")
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "q_learning_reward_comparison.png", dpi=150)
    plt.close(figure)


def make_tuning_figure():
    rows = read_json(TUNING_CACHE)

    if not rows:
        return

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ranked = rank_configs(rows)[:12]

    labels = [
        f"a={r['alpha']} g={r['gamma']} {'full' if 'full' in r['state'] else 'reduced'} "
        f"e_min={r['epsilon_min']} f={r['epsilon_decay_fraction']}"
        for r in ranked
    ]

    figure, axis = plt.subplots(figsize=(10, 6))
    axis.barh(labels[::-1], [r["mean_rank"] for r in ranked][::-1], color="#1f77b4")
    axis.set_xlabel("Mean rank over medium/high traffic (lower is better)")
    axis.set_title("Hyper-parameter tuning: 12 best configurations")
    axis.grid(axis="x", alpha=0.3)
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "q_learning_tuning.png", dpi=150)
    plt.close(figure)


def make_action_figure(action_stats):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)

    for axis, name in zip(axes, ("Q-Learning", "LongestQueue")):
        width = 0.25

        for offset, action in enumerate(ACTION_NAMES):
            values = [action_stats[name][i][action] for i in INTERSECTION_IDS]
            axis.bar(np.arange(len(INTERSECTION_IDS)) + offset * width, values, width,
                     label=ACTION_NAMES[action])

        axis.set_xticks(np.arange(len(INTERSECTION_IDS)) + width)
        axis.set_xticklabels(INTERSECTION_IDS)
        axis.set_title(name)
        axis.grid(axis="y", alpha=0.3)

    axes[0].set_ylabel("Share of decisions (medium traffic)")
    axes[0].legend()
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "q_learning_action_distribution.png", dpi=150)
    plt.close(figure)


def action_statistics(trace):
    stats = {i: {a: 0 for a in ACTION_NAMES} for i in INTERSECTION_IDS}

    for row in trace:
        stats[row["intersection"]][row["action"]] += 1

    for intersection_id in INTERSECTION_IDS:
        total = sum(stats[intersection_id].values())

        for action in ACTION_NAMES:
            stats[intersection_id][action] /= max(1, total)

    return stats


def stage_report():
    create_output_dirs()

    trained_by_level = {}

    for level in TRAFFIC_LEVELS:
        trained = read_json(train_cache_path(level))

        if trained is None:
            raise SystemExit(f"Run the 'train' stage first (missing {level}).")

        trained_by_level[level] = trained

    # --- test evaluation of every controller
    test_rows = {level: evaluate_all(level, trained_by_level[level]) for level in TRAFFIC_LEVELS}

    # --- baselines on validation seeds (reference lines of the learning curves)
    validation_baselines = {}

    for level in TRAFFIC_LEVELS:
        validation_baselines[level] = {
            name: float(np.mean([
                r["reward"] for r in evaluate_controller(level, factory, VALIDATION_SEEDS[:3])
            ]))
            for name, factory in baseline_controllers().items()
        }

    # --- convergence analysis
    convergence_rows = []
    analyses = {}

    for level in TRAFFIC_LEVELS:
        episodes_list = []

        for run in trained_by_level[level]["runs"]:
            analysis = analyze_checkpoints(*zip(*run["checkpoints"]))
            stability = analyze_stability(run["history"])

            convergence_rows.append({
                "level": level,
                "run": run["run"],
                "initial_reward": round(analysis["initial"], 1),
                "plateau_reward": round(analysis["plateau"], 1),
                "plateau_std": round(analysis["plateau_std"], 1),
                "convergence_episode_90pct": analysis["convergence_episode"],
                "td_error_first_10pct": round(stability["td_error_first"], 3),
                "td_error_last_10pct": round(stability["td_error_last"], 3),
                "policy_change_first_10pct": round(stability["policy_change_first"], 4),
                "policy_change_last_10pct": round(stability["policy_change_last"], 4),
                "visited_states": stability["visited_states_final"]
            })

            if analysis["convergence_episode"] is not None:
                episodes_list.append(analysis["convergence_episode"])

        analyses[level] = {
            "mean_convergence_episode": float(np.mean(episodes_list)) if episodes_list else None
        }

    write_csv(LOGS_DIR / "q_learning_convergence.csv", convergence_rows)

    # --- results table
    result_rows = []

    for level in TRAFFIC_LEVELS:
        for name in CONTROLLER_ORDER:
            summary = summarize(test_rows[level][name])

            result_rows.append({
                "level": level,
                "controller": name,
                "episodes": len(test_rows[level][name]),
                "avg_cumulative_reward": round(summary["reward"], 1),
                "reward_std": round(summary["reward_std"], 1),
                "avg_queue": round(summary["avg_queue"], 2),
                "avg_wait": round(summary["avg_wait"], 2),
                "avg_trip": round(summary["avg_trip"], 2),
                "completion_rate": round(summary["completion_rate"], 3),
                "exec_time_sec": round(summary["exec_time"], 3),
                **{
                    f"reward_{i}": round(summary[f"reward_{i}"], 1)
                    for i in INTERSECTION_IDS
                }
            })

    write_csv(LOGS_DIR / "q_learning_evaluation.csv", result_rows)

    # --- agent decisions / interaction evidence (medium traffic, best models)
    agents = load_agents(MODELS_DIR / "q_learning_medium")
    trace = rollout_with_trace("medium", agents, seed=EVALUATION_SEEDS[0])

    lq_agents = build_agents(LongestQueueAgent)
    lq_trace = rollout_with_trace("medium", lq_agents, seed=EVALUATION_SEEDS[0])

    action_stats = {
        "Q-Learning": action_statistics(trace),
        "LongestQueue": action_statistics(lq_trace)
    }

    examples = []

    for row in trace:
        if row["intersection"] == "I1" and row["step"] % 4 == 0 and len(examples) < 30:
            q = row["q_values"]

            examples.append({
                "step": row["step"],
                "time_sec": row["time"],
                **{f"state_{k}": v for k, v in row["description"].items()},
                "queue_ns": row["state"][0],
                "queue_ew": row["state"][1],
                "q_keep": round(float(q[0]), 2),
                "q_switch": round(float(q[1]), 2),
                "q_extend": round(float(q[2]), 2),
                "chosen_action": row["action_name"],
                "applied": row["applied"],
                "reward": round(row["reward"], 2)
            })

    write_csv(LOGS_DIR / "q_learning_decision_examples.csv", examples)

    # --- figures
    make_figures(trained_by_level, test_rows, validation_baselines, analyses)
    make_tuning_figure()
    make_action_figure(action_stats)

    # --- markdown summary for the report
    write_markdown(result_rows, convergence_rows, action_stats, trained_by_level)

    print("Report stage finished. See results/logs, results/figures and results/Q_LEARNING_RESULTS.md")


def write_markdown(result_rows, convergence_rows, action_stats, trained_by_level):
    params = trained_by_level[TRAFFIC_LEVELS[0]]["params"]
    episodes = trained_by_level[TRAFFIC_LEVELS[0]]["episodes"]
    runs = len(trained_by_level[TRAFFIC_LEVELS[0]]["runs"])

    lines = [
        "# Q-Learning Results (auto-generated)",
        "",
        f"Training: {episodes} episodes per run, {runs} runs per traffic level.",
        f"Test: {len(EVALUATION_SEEDS)} unseen seeds per controller "
        f"(Q-Learning: {runs} runs x {len(EVALUATION_SEEDS)} seeds).",
        "",
        "Hyper-parameters:",
        "",
        "```json",
        json.dumps(params, indent=2),
        "```",
        "",
        "## Final evaluation (average cumulative reward, higher is better)",
        ""
    ]

    for level in TRAFFIC_LEVELS:
        lines += [
            f"### {level.capitalize()} traffic",
            "",
            "| Controller | Avg cumulative reward | Std | Avg queue | Avg wait (s) | Avg trip (s) | Completion |",
            "|---|---:|---:|---:|---:|---:|---:|"
        ]

        for row in result_rows:
            if row["level"] == level:
                lines.append(
                    f"| {row['controller']} | {row['avg_cumulative_reward']} | {row['reward_std']} "
                    f"| {row['avg_queue']} | {row['avg_wait']} | {row['avg_trip']} "
                    f"| {row['completion_rate']} |"
                )

        lines.append("")

    lines += [
        "## Convergence analysis",
        "",
        "| Level | Run | Initial | Plateau | Plateau std | Converged at episode (90%) | TD error first→last 10% | Policy change first→last 10% |",
        "|---|---:|---:|---:|---:|---:|---|---|"
    ]

    for row in convergence_rows:
        lines.append(
            f"| {row['level']} | {row['run']} | {row['initial_reward']} | {row['plateau_reward']} "
            f"| {row['plateau_std']} | {row['convergence_episode_90pct']} "
            f"| {row['td_error_first_10pct']} → {row['td_error_last_10pct']} "
            f"| {row['policy_change_first_10pct']} → {row['policy_change_last_10pct']} |"
        )

    lines += [
        "",
        "## Decision distribution (medium traffic, share of decisions)",
        "",
        "| Controller | Intersection | Keep | Switch | Extend |",
        "|---|---|---:|---:|---:|"
    ]

    for name, stats in action_stats.items():
        for intersection_id in INTERSECTION_IDS:
            lines.append(
                f"| {name} | {intersection_id} | "
                + " | ".join(f"{stats[intersection_id][a]:.2f}" for a in ACTION_NAMES)
                + " |"
            )

    with open(RESULTS_DIR / "Q_LEARNING_RESULTS.md", "w", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")


# --------------------------------------------------------------------- CLI
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("tune", "train", "report"))
    parser.add_argument("--budget", type=float, default=240, help="time budget in seconds for tune/train")
    parser.add_argument("--episodes", type=int, default=800)
    parser.add_argument("--runs", type=int, default=3)
    arguments = parser.parse_args()

    if arguments.stage == "tune":
        stage_tune(arguments.budget)
    elif arguments.stage == "train":
        stage_train(arguments.budget, arguments.episodes, arguments.runs)
    else:
        stage_report()


if __name__ == "__main__":
    main()
