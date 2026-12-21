"""DQN experiments (Person 3): tuning, training, evaluation method 2, comparison.

Run from the project root, one stage at a time (every stage caches its results
in results/logs, so a stage that reaches its time budget can be re-run):

    python run_dqn_experiments.py tune     [--budget 240]
    python run_dqn_experiments.py train    [--budget 240] [--episodes 400] [--runs 3]
    python run_dqn_experiments.py ablation [--budget 240] [--episodes 400] [--runs 2]
    python run_dqn_experiments.py report

The Q-Learning results (run_q_learning_experiments.py) must exist before the
'report' stage, because the report compares DQN with Q-Learning and the baselines.

tune     : grid search of the DQN hyper-parameters on validation seeds.
train    : trains the DQN agents (shared network) for every traffic level.
ablation : trains DQN agents with a separate network per intersection.
report   : evaluation method 2 (waiting time, queue length, execution time),
           statistical tests, convergence/resource comparison, figures, tables.
"""
import argparse
import itertools
import json
import time

import numpy as np
from scipy import stats

from config import (
    TRAFFIC_LEVELS,
    EVALUATION_SEEDS,
    VALIDATION_SEEDS,
    INTERSECTION_IDS,
    LOGS_DIR,
    FIGURES_DIR,
    MODELS_DIR,
    RESULTS_DIR,
    ACTION_NAMES,
    STATE_FEATURES,
    DQN_PARAMS,
    create_output_dirs
)
from agents.rule_based_agent import LongestQueueAgent
from training.episode_runner import build_agents
from training.dqn_trainer import train_dqn, build_dqn_agents
from training.q_learning_trainer import train_q_learning, load_agents
from agents.dqn_agent import save_dqn_agents, load_dqn_agents
from evaluation.evaluate import evaluate_controller, summarize, rollout_with_trace
from evaluation.convergence import analyze_checkpoints, moving_average
from run_q_learning_experiments import (
    read_json,
    write_json,
    write_csv,
    params_key,
    baseline_controllers
)

TUNING_LEVELS = ("medium", "high")
TUNING_SEEDS = (1, 2)
TUNING_EPISODES = 200
TUNING_EVAL_EVERY = 50

TUNING_CACHE = LOGS_DIR / "dqn_tuning_cache.json"
BEST_PARAMS_FILE = LOGS_DIR / "dqn_best_params.json"

CONTROLLER_ORDER = (
    "DQN",
    "Q-Learning",
    "LongestQueue",
    "Fixed-15s",
    "Fixed-30s",
    "Random"
)

COLORS = {
    "DQN": "#9467bd",
    "DQN (separate nets)": "#c5b0d5",
    "Q-Learning": "#1f77b4",
    "LongestQueue": "#2ca02c",
    "Fixed-15s": "#ff7f0e",
    "Fixed-30s": "#d62728",
    "Random": "#7f7f7f"
}


# ----------------------------------------------------------------- helpers
def get_best_params():
    stored = read_json(BEST_PARAMS_FILE)

    if stored is None:
        return dict(DQN_PARAMS)

    params = {**DQN_PARAMS, **stored["params"]}
    params["hidden_sizes"] = tuple(params["hidden_sizes"])

    return params


def serializable(params):
    return {**params, "hidden_sizes": list(params["hidden_sizes"])}


def train_cache_path(level, separate=False):
    prefix = "dqn_separate_train" if separate else "dqn_train"

    return LOGS_DIR / f"{prefix}_{level}.json"


# ------------------------------------------------------------------ tuning
def tuning_configs():
    return [
        {**DQN_PARAMS, "learning_rate": learning_rate, "gamma": gamma}
        for learning_rate, gamma in itertools.product(
            (0.001, 0.0003), (0.6, 0.9, 0.95)
        )
    ]


def architecture_configs(base):
    return [
        {**base, "target_update_steps": target_update, "hidden_sizes": hidden}
        for target_update, hidden in itertools.product(
            (100, 500), ((32, 32), (128, 128))
        )
    ]


def run_tuning_config(params):
    scores = {}

    for level in TUNING_LEVELS:
        scores[level] = []

        for seed in TUNING_SEEDS:
            result = train_dqn(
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
            "learning_rate": params["learning_rate"],
            "gamma": params["gamma"],
            "target_update_steps": params["target_update_steps"],
            "hidden_sizes": "x".join(str(size) for size in params["hidden_sizes"])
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
            key = params_key(serializable(params))

            if key in cache:
                continue

            if time.time() > deadline:
                return False

            start = time.time()
            cache[key] = {
                "params": serializable(params),
                "scores": run_tuning_config(params)
            }
            write_json(TUNING_CACHE, cache)

            print(
                f"[{len(cache)}] lr={params['learning_rate']} gamma={params['gamma']} "
                f"target_update={params['target_update_steps']} hidden={params['hidden_sizes']} "
                f"-> {({lvl: round(float(np.mean(s)), 1) for lvl, s in cache[key]['scores'].items()})} "
                f"({time.time() - start:.0f}s)"
            )

        return True

    grid = tuning_configs()

    if not run_missing(grid):
        print("Time budget reached. Re-run the same command to continue.")
        return

    first_stage = {
        params_key(serializable(p)): cache[params_key(serializable(p))] for p in grid
    }

    best_so_far = rank_configs(first_stage)[0]["_params"]
    best_so_far["hidden_sizes"] = tuple(best_so_far["hidden_sizes"])

    if not run_missing(architecture_configs(best_so_far)):
        print("Time budget reached. Re-run the same command to continue.")
        return

    rows = rank_configs(cache)

    write_json(BEST_PARAMS_FILE, {
        "params": rows[0]["_params"],
        "mean_rank": rows[0]["mean_rank"]
    })

    write_csv(
        LOGS_DIR / "dqn_tuning.csv",
        [{k: v for k, v in row.items() if k != "_params"} for row in rows]
    )

    print("\nTuning finished. Best parameters:")
    print(json.dumps(rows[0]["_params"], indent=2))


# ---------------------------------------------------------------- training
def stage_train(budget, episodes, runs, separate=False):
    create_output_dirs()

    params = get_best_params()

    if separate:
        params["share_parameters"] = False

    deadline = time.time() + budget

    print("Using parameters:", json.dumps(serializable(params)))

    for level in TRAFFIC_LEVELS:
        path = train_cache_path(level, separate)

        if path.exists():
            print(f"{level}: already trained (delete {path.name} to retrain)")
            continue

        if time.time() > deadline:
            print("Time budget reached. Re-run the same command to continue.")
            return

        run_results = []
        best_plateau = None

        for run in range(runs):
            start = time.time()

            result = train_dqn(level, episodes, params, run_seed=run, eval_every=20)

            analysis = analyze_checkpoints(*zip(*result["checkpoints"]))

            rows = evaluate_controller(level, lambda: result["agents"], EVALUATION_SEEDS)

            run_results.append({
                "run": run,
                "checkpoints": result["checkpoints"],
                "history": result["history"],
                "test_rows": rows,
                "training_time": result["training_time"]
            })

            if not separate and (best_plateau is None or analysis["plateau"] > best_plateau):
                best_plateau = analysis["plateau"]
                save_dqn_agents(result["agents"], str(MODELS_DIR / f"dqn_{level}"))

            print(
                f"{level} run {run}: plateau(validation)={analysis['plateau']:.1f} "
                f"test reward={summarize(rows)['reward']:.1f} "
                f"train time={result['training_time']:.0f}s ({time.time() - start:.0f}s total)"
            )

        write_json(path, {
            "level": level,
            "episodes": episodes,
            "params": serializable(params),
            "runs": run_results
        })

    print("Training finished for all levels.")


# ------------------------------------------------------------------ report
def per_seed_means(rows, key):
    """Mean of a metric per test seed (averaged over the training runs)."""
    grouped = {}

    for row in rows:
        grouped.setdefault(row["seed"], []).append(row[key])

    return np.array([np.mean(grouped[seed]) for seed in sorted(grouped)])


def paired_test(rows_a, rows_b, key):
    a = per_seed_means(rows_a, key)
    b = per_seed_means(rows_b, key)

    difference = a - b

    if np.allclose(difference, 0):
        return float(difference.mean()), 1.0

    return float(difference.mean()), float(stats.ttest_rel(a, b).pvalue)


def measure_decision_latency(controller_factories, samples=3000):
    """Average time of one action selection (milliseconds)."""
    rng = np.random.default_rng(0)

    observations = [
        (
            int(rng.integers(0, 12)), int(rng.integers(0, 12)),
            float(rng.uniform(0, 40)), float(rng.uniform(0, 40)),
            int(rng.integers(0, 2)), int(rng.integers(0, 2)),
            int(rng.integers(0, 40)), float(rng.uniform(0, 15))
        )
        for _ in range(samples)
    ]

    latencies = {}

    for name, factory in controller_factories.items():
        agents = factory()
        agent = agents["I1"]
        agent.set_training(False)

        start = time.perf_counter()

        for observation in observations:
            agent.select_action(observation)

        latencies[name] = (time.perf_counter() - start) / samples * 1000

    return latencies


def measure_q_training_time(level="medium", episodes=60):
    start = time.perf_counter()
    train_q_learning(level, episodes, run_seed=0, eval_every=episodes)
    return (time.perf_counter() - start) / episodes


def effective_action_stats(trace):
    stats_ = {i: {"keep": 0, "switch": 0, "extend": 0, "rejected": 0, "n": 0} for i in INTERSECTION_IDS}

    for row in trace:
        entry = stats_[row["intersection"]]
        entry["n"] += 1
        entry[("keep", "switch", "extend")[row["action"]]] += 1

        if not row["applied"]:
            entry["rejected"] += 1

    return {
        i: {k: (v / max(1, e["n"])) for k, v in e.items() if k != "n"}
        for i, e in stats_.items()
    }


def stage_report():
    create_output_dirs()

    best_params = get_best_params()
    dqn = {}
    separate = {}
    q_cache = {}

    for level in TRAFFIC_LEVELS:
        dqn[level] = read_json(train_cache_path(level))
        q_cache[level] = read_json(LOGS_DIR / f"q_learning_train_{level}.json")
        separate[level] = read_json(train_cache_path(level, separate=True))

        if dqn[level] is None:
            raise SystemExit(f"Run the 'train' stage first (missing {level}).")

        if q_cache[level] is None:
            raise SystemExit("Run run_q_learning_experiments.py first (Q-Learning results missing).")

    has_separate = all(separate[level] is not None for level in TRAFFIC_LEVELS)

    order = list(CONTROLLER_ORDER) + (["DQN (separate nets)"] if has_separate else [])

    # ---------------- test rows of every controller
    rows = {}

    for level in TRAFFIC_LEVELS:
        rows[level] = {
            "DQN": [r for run in dqn[level]["runs"] for r in run["test_rows"]],
            "Q-Learning": [r for run in q_cache[level]["runs"] for r in run["test_rows"]]
        }

        if has_separate:
            rows[level]["DQN (separate nets)"] = [
                r for run in separate[level]["runs"] for r in run["test_rows"]
            ]

        for name, factory in baseline_controllers().items():
            rows[level][name] = evaluate_controller(level, factory, EVALUATION_SEEDS)

    # ---------------- evaluation method 2 table
    evaluation_rows = []

    for level in TRAFFIC_LEVELS:
        for name in order:
            s = summarize(rows[level][name])

            evaluation_rows.append({
                "level": level,
                "controller": name,
                "episodes": len(rows[level][name]),
                "avg_waiting_time": round(s["avg_wait"], 2),
                "waiting_time_std": round(s["avg_wait_std"], 2),
                "avg_queue_length": round(s["avg_queue"], 2),
                "queue_length_std": round(s["avg_queue_std"], 2),
                "avg_trip_time": round(s["avg_trip"], 2),
                "avg_cumulative_reward": round(s["reward"], 1),
                "reward_std": round(s["reward_std"], 1),
                "completion_rate": round(s["completion_rate"], 3)
            })

    write_csv(LOGS_DIR / "comparison_evaluation.csv", evaluation_rows)

    # ---------------- statistical tests (paired by test seed)
    test_rows = []

    comparisons = [
        ("DQN", "Q-Learning"),
        ("DQN", "LongestQueue"),
        ("Q-Learning", "LongestQueue"),
        ("DQN", "Fixed-15s"),
        ("Q-Learning", "Fixed-15s")
    ]

    metric_names = {"reward": "reward", "avg_wait": "waiting time", "avg_queue": "queue length"}

    for level in TRAFFIC_LEVELS:
        for first, second in comparisons:
            for key, label in metric_names.items():
                difference, p_value = paired_test(rows[level][first], rows[level][second], key)

                test_rows.append({
                    "level": level,
                    "comparison": f"{first} vs {second}",
                    "metric": label,
                    "mean_difference": round(difference, 3),
                    "p_value": round(p_value, 4),
                    "significant_5pct": p_value < 0.05
                })

    write_csv(LOGS_DIR / "comparison_statistical_tests.csv", test_rows)

    # ---------------- convergence comparison
    convergence_rows = []
    mean_convergence = {}

    for level in TRAFFIC_LEVELS:
        for name, cache in (("DQN", dqn[level]), ("Q-Learning", q_cache[level])):
            episodes_list = []

            for run in cache["runs"]:
                analysis = analyze_checkpoints(*zip(*run["checkpoints"]))

                if analysis["convergence_episode"] is not None:
                    episodes_list.append(analysis["convergence_episode"])

                history = run["history"]
                td = [h["mean_abs_td_error"] for h in history]

                convergence_rows.append({
                    "level": level,
                    "algorithm": name,
                    "run": run["run"],
                    "initial_reward": round(analysis["initial"], 1),
                    "plateau_reward": round(analysis["plateau"], 1),
                    "plateau_std": round(analysis["plateau_std"], 1),
                    "convergence_episode_90pct": analysis["convergence_episode"],
                    "td_error_first_10pct": round(float(np.mean(td[:max(1, len(td) // 10)])), 3),
                    "td_error_last_10pct": round(float(np.mean(td[-max(1, len(td) // 10):])), 3)
                })

            mean_convergence[(level, name)] = (
                float(np.mean(episodes_list)) if episodes_list else None
            )

    write_csv(LOGS_DIR / "comparison_convergence.csv", convergence_rows)

    # ---------------- execution time and resource utilisation
    q_agents = {level: load_agents(MODELS_DIR / f"q_learning_{level}") for level in TRAFFIC_LEVELS}
    dqn_agents = {level: load_dqn_agents(str(MODELS_DIR / f"dqn_{level}"), INTERSECTION_IDS) for level in TRAFFIC_LEVELS}

    timing_controllers = {
        "DQN": lambda level: dqn_agents[level],
        "Q-Learning": lambda level: q_agents[level],
        **{
            name: (lambda level, factory=factory: factory())
            for name, factory in baseline_controllers().items()
        }
    }

    timing_rows = []

    for level in TRAFFIC_LEVELS:
        for name in CONTROLLER_ORDER:
            factory = timing_controllers[name]

            # one warm-up episode, then the measured episodes
            evaluate_controller(level, lambda: factory(level), EVALUATION_SEEDS[:1])
            measured = evaluate_controller(level, lambda: factory(level), EVALUATION_SEEDS)

            timing_rows.append({
                "level": level,
                "controller": name,
                "exec_time_per_episode_sec": round(float(np.mean([r["exec_time"] for r in measured])), 4),
                "exec_time_std": round(float(np.std([r["exec_time"] for r in measured])), 4)
            })

    latency = measure_decision_latency({
        "DQN": lambda: dqn_agents["medium"],
        "Q-Learning": lambda: q_agents["medium"],
        "LongestQueue": lambda: build_agents(LongestQueueAgent)
    })

    q_train_per_episode = measure_q_training_time()
    dqn_train_per_episode = float(np.mean([
        run["training_time"] / dqn[level]["episodes"]
        for level in TRAFFIC_LEVELS for run in dqn[level]["runs"]
    ]))

    q_agent = q_agents["medium"]["I1"]
    dqn_agent = dqn_agents["medium"]["I1"]

    resource_rows = [
        {
            "algorithm": "Q-Learning",
            "training_sec_per_episode": round(q_train_per_episode, 4),
            "decision_latency_ms": round(latency["Q-Learning"], 4),
            "stored_values_per_agent": int(q_agent.q_table.size),
            "networks_or_tables": "4 independent Q-tables",
            "total_stored_values": int(q_agent.q_table.size * len(INTERSECTION_IDS)),
            "model_memory_kb": round(q_agent.q_table.nbytes * len(INTERSECTION_IDS) / 1024, 1)
        },
        {
            "algorithm": "DQN (shared network)",
            "training_sec_per_episode": round(dqn_train_per_episode, 4),
            "decision_latency_ms": round(latency["DQN"], 4),
            "stored_values_per_agent": int(dqn_agent.parameter_count()),
            "networks_or_tables": "1 shared network (online)",
            "total_stored_values": int(dqn_agent.parameter_count()),
            "model_memory_kb": round(dqn_agent.parameter_count() * 4 / 1024, 1)
        },
        {
            "algorithm": "LongestQueue (rule)",
            "training_sec_per_episode": 0.0,
            "decision_latency_ms": round(latency["LongestQueue"], 4),
            "stored_values_per_agent": 0,
            "networks_or_tables": "none",
            "total_stored_values": 0,
            "model_memory_kb": 0.0
        }
    ]

    write_csv(LOGS_DIR / "comparison_execution_time.csv", timing_rows)
    write_csv(LOGS_DIR / "comparison_resources.csv", resource_rows)

    # ---------------- decisions of the agents (medium traffic)
    trace_agents = {
        "DQN": dqn_agents["medium"],
        "Q-Learning": q_agents["medium"],
        "LongestQueue": build_agents(LongestQueueAgent)
    }

    traces = {
        name: rollout_with_trace("medium", agents, seed=EVALUATION_SEEDS[0])
        for name, agents in trace_agents.items()
    }

    action_stats = {name: effective_action_stats(trace) for name, trace in traces.items()}

    examples = []

    for row in traces["DQN"]:
        if row["intersection"] == "I1" and row["step"] % 4 == 0 and len(examples) < 30:
            q = row["q_values"]

            examples.append({
                "step": row["step"],
                "time_sec": row["time"],
                **{name: round(float(value), 2) for name, value in zip(STATE_FEATURES, row["state"])},
                "q_keep": round(float(q[0]), 3),
                "q_switch": round(float(q[1]), 3),
                "q_extend": round(float(q[2]), 3),
                "chosen_action": row["action_name"],
                "applied": row["applied"],
                "reward": round(row["reward"], 2)
            })

    write_csv(LOGS_DIR / "dqn_decision_examples.csv", examples)

    # ---------------- figures
    make_figures(dqn, q_cache, separate if has_separate else None, rows, order,
                 timing_rows, latency, action_stats, mean_convergence)

    write_markdown(
        best_params, dqn, evaluation_rows, test_rows, convergence_rows,
        timing_rows, resource_rows, action_stats, has_separate
    )

    print("Report stage finished. See results/logs, results/figures and results/DQN_COMPARISON_RESULTS.md")


def validation_baselines(level):
    return {
        name: float(np.mean([
            r["reward"] for r in evaluate_controller(level, factory, VALIDATION_SEEDS[:3])
        ]))
        for name, factory in baseline_controllers().items()
    }


def make_figures(dqn, q_cache, separate, rows, order, timing_rows, latency,
                 action_stats, mean_convergence):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # ---- learning curves: DQN vs Q-Learning
    figure, axes = plt.subplots(1, 3, figsize=(18, 5))

    for axis, level in zip(axes, TRAFFIC_LEVELS):
        for name, cache in (("Q-Learning", q_cache[level]), ("DQN", dqn[level])):
            episodes = [c[0] for c in cache["runs"][0]["checkpoints"]]
            rewards = np.array([[c[1] for c in run["checkpoints"]] for run in cache["runs"]])

            axis.errorbar(episodes, rewards.mean(axis=0), yerr=rewards.std(axis=0),
                          color=COLORS[name], marker="o", ms=3, lw=1.8, capsize=2,
                          label=f"{name} (greedy, validation seeds)")

            convergence = mean_convergence[(level, name)]

            if convergence is not None:
                axis.axvline(convergence, color=COLORS[name], ls=":", lw=1.2)

        for name, value in validation_baselines(level).items():
            if name in ("LongestQueue", "Fixed-15s", "Random"):
                axis.axhline(value, color=COLORS[name], ls="--", lw=1.1, label=f"{name} (baseline)")

        axis.set_title(f"{level.capitalize()} traffic")
        axis.set_xlabel("Training episode")
        axis.set_ylabel("Total reward (4 intersections)")
        axis.grid(alpha=0.3)

    axes[0].legend(fontsize=7, loc="lower right")
    figure.suptitle("DQN vs Q-Learning learning curves (dotted lines: convergence episode)")
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "dqn_learning_curves.png", dpi=150)
    plt.close(figure)

    # ---- DQN training diagnostics
    figure, axes = plt.subplots(2, 3, figsize=(18, 8))

    for column, level in enumerate(TRAFFIC_LEVELS):
        runs = dqn[level]["runs"]

        loss = np.array([[h["loss"] for h in run["history"]] for run in runs])
        q_max = np.array([[h["mean_max_q"] for h in run["history"]] for run in runs])

        episodes = np.arange(1, loss.shape[1] + 1)

        axes[0, column].plot(episodes, moving_average(loss.mean(axis=0), 5), color="#d62728")
        axes[0, column].set_yscale("log")
        axes[0, column].set_title(f"{level.capitalize()}: Huber loss")
        axes[0, column].grid(alpha=0.3)

        axes[1, column].plot(episodes, moving_average(q_max.mean(axis=0), 5), color="#2ca02c")
        axes[1, column].set_title(f"{level.capitalize()}: mean max Q-value")
        axes[1, column].set_xlabel("Training episode")
        axes[1, column].grid(alpha=0.3)

    figure.suptitle("DQN training diagnostics (mean of runs)")
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "dqn_training_diagnostics.png", dpi=150)
    plt.close(figure)

    # ---- comparison bar charts
    def bars(metric, ylabel, filename, title):
        figure, axes = plt.subplots(1, 3, figsize=(18, 5))

        for axis, level in zip(axes, TRAFFIC_LEVELS):
            means = [np.mean([r[metric] for r in rows[level][name]]) for name in order]
            errors = [np.std([r[metric] for r in rows[level][name]]) for name in order]

            axis.bar(range(len(order)), means, yerr=errors, capsize=4,
                     color=[COLORS[name] for name in order])
            axis.set_xticks(range(len(order)))
            axis.set_xticklabels(order, rotation=35, ha="right")
            axis.set_title(f"{level.capitalize()} traffic")
            axis.set_ylabel(ylabel)
            axis.grid(axis="y", alpha=0.3)

        figure.suptitle(title)
        figure.tight_layout()
        figure.savefig(FIGURES_DIR / filename, dpi=150)
        plt.close(figure)

    bars("avg_wait", "Average waiting time (s)", "comparison_waiting_time.png",
         "Average waiting time per vehicle at an intersection (lower is better)")
    bars("avg_queue", "Average queue length (vehicles)", "comparison_queue_length.png",
         "Average queue length over the episode (lower is better)")
    bars("reward", "Average cumulative reward", "comparison_reward.png",
         "Average cumulative reward on the test seeds (higher is better)")
    bars("avg_trip", "Average trip time (s)", "comparison_trip_time.png",
         "Average trip time (lower is better)")

    # ---- execution time and decision latency
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    width = 0.13

    for index, name in enumerate(CONTROLLER_ORDER):
        values = [
            next(r["exec_time_per_episode_sec"] for r in timing_rows
                 if r["level"] == level and r["controller"] == name)
            for level in TRAFFIC_LEVELS
        ]

        axes[0].bar(np.arange(3) + index * width, values, width, color=COLORS[name], label=name)

    axes[0].set_xticks(np.arange(3) + 2.5 * width)
    axes[0].set_xticklabels([level.capitalize() for level in TRAFFIC_LEVELS])
    axes[0].set_ylabel("Execution time per episode (s)")
    axes[0].set_title("Simulation + decisions of one episode")
    axes[0].legend(fontsize=7)
    axes[0].grid(axis="y", alpha=0.3)

    names = list(latency)
    axes[1].bar(names, [latency[n] for n in names], color=[COLORS[n] for n in names])
    axes[1].set_ylabel("Time per decision (ms)")
    axes[1].set_title("Decision latency of one agent")
    axes[1].grid(axis="y", alpha=0.3)

    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "comparison_execution_time.png", dpi=150)
    plt.close(figure)

    # ---- action distribution
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharey=True)

    for axis, name in zip(axes, ("DQN", "Q-Learning", "LongestQueue")):
        width = 0.2

        for offset, key in enumerate(("keep", "switch", "extend", "rejected")):
            values = [action_stats[name][i][key] for i in INTERSECTION_IDS]
            axis.bar(np.arange(len(INTERSECTION_IDS)) + offset * width, values, width, label=key)

        axis.set_xticks(np.arange(len(INTERSECTION_IDS)) + 1.5 * width)
        axis.set_xticklabels(INTERSECTION_IDS)
        axis.set_title(name)
        axis.grid(axis="y", alpha=0.3)

    axes[0].set_ylabel("Share of decisions (medium traffic)")
    axes[0].legend()
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "comparison_action_distribution.png", dpi=150)
    plt.close(figure)

    # ---- tuning
    cache = read_json(TUNING_CACHE)

    if cache:
        ranked = rank_configs(cache)[:10]

        labels = [
            f"lr={r['learning_rate']} g={r['gamma']} tu={r['target_update_steps']} h={r['hidden_sizes']}"
            for r in ranked
        ]

        figure, axis = plt.subplots(figsize=(10, 5.5))
        axis.barh(labels[::-1], [r["mean_rank"] for r in ranked][::-1], color=COLORS["DQN"])
        axis.set_xlabel("Mean rank over medium/high traffic (lower is better)")
        axis.set_title("DQN hyper-parameter tuning: 10 best configurations")
        axis.grid(axis="x", alpha=0.3)
        figure.tight_layout()
        figure.savefig(FIGURES_DIR / "dqn_tuning.png", dpi=150)
        plt.close(figure)


def write_markdown(params, dqn, evaluation_rows, test_rows, convergence_rows,
                   timing_rows, resource_rows, action_stats, has_separate):
    episodes = dqn[TRAFFIC_LEVELS[0]]["episodes"]
    runs = len(dqn[TRAFFIC_LEVELS[0]]["runs"])

    lines = [
        "# DQN and Comparison Results (auto-generated)",
        "",
        f"DQN training: {episodes} episodes per run, {runs} runs per traffic level.",
        f"Test: {len(EVALUATION_SEEDS)} unseen seeds per controller "
        f"(learned controllers: {runs} runs x {len(EVALUATION_SEEDS)} seeds).",
        "",
        "DQN hyper-parameters:",
        "",
        "```json",
        json.dumps(serializable(params), indent=2),
        "```",
        "",
        "## Evaluation method 2: waiting time and queue length",
        ""
    ]

    for level in TRAFFIC_LEVELS:
        lines += [
            f"### {level.capitalize()} traffic",
            "",
            "| Controller | Avg waiting time (s) | Avg queue length | Avg trip time (s) | Avg cumulative reward | Completion |",
            "|---|---:|---:|---:|---:|---:|"
        ]

        for row in evaluation_rows:
            if row["level"] == level:
                lines.append(
                    f"| {row['controller']} | {row['avg_waiting_time']} +/- {row['waiting_time_std']} "
                    f"| {row['avg_queue_length']} +/- {row['queue_length_std']} | {row['avg_trip_time']} "
                    f"| {row['avg_cumulative_reward']} +/- {row['reward_std']} | {row['completion_rate']} |"
                )

        lines.append("")

    lines += [
        "## Statistical tests (paired t-test over the test seeds)",
        "",
        "| Level | Comparison | Metric | Mean difference | p-value | Significant (5%) |",
        "|---|---|---|---:|---:|---|"
    ]

    for row in test_rows:
        lines.append(
            f"| {row['level']} | {row['comparison']} | {row['metric']} | {row['mean_difference']} "
            f"| {row['p_value']} | {'yes' if row['significant_5pct'] else 'no'} |"
        )

    lines += [
        "",
        "## Convergence (DQN vs Q-Learning)",
        "",
        "| Level | Algorithm | Run | Initial | Plateau | Plateau std | Converged at episode (90%) |",
        "|---|---|---:|---:|---:|---:|---:|"
    ]

    for row in convergence_rows:
        lines.append(
            f"| {row['level']} | {row['algorithm']} | {row['run']} | {row['initial_reward']} "
            f"| {row['plateau_reward']} | {row['plateau_std']} | {row['convergence_episode_90pct']} |"
        )

    lines += [
        "",
        "## Execution time per episode (seconds, 10 test seeds)",
        "",
        "| Level | Controller | Time per episode (s) | Std |",
        "|---|---|---:|---:|"
    ]

    for row in timing_rows:
        lines.append(
            f"| {row['level']} | {row['controller']} | {row['exec_time_per_episode_sec']} | {row['exec_time_std']} |"
        )

    lines += [
        "",
        "## Resource utilisation",
        "",
        "| Algorithm | Training (s/episode) | Decision latency (ms) | Stored values (per agent) | Total stored values | Model memory (KB) |",
        "|---|---:|---:|---:|---:|---:|"
    ]

    for row in resource_rows:
        lines.append(
            f"| {row['algorithm']} | {row['training_sec_per_episode']} | {row['decision_latency_ms']} "
            f"| {row['stored_values_per_agent']} | {row['total_stored_values']} | {row['model_memory_kb']} |"
        )

    lines += [
        "",
        "## Decision distribution (medium traffic, share of decisions)",
        "",
        "| Controller | Intersection | Keep | Switch | Extend | Rejected (no effect) |",
        "|---|---|---:|---:|---:|---:|"
    ]

    for name, stats_ in action_stats.items():
        for intersection_id in INTERSECTION_IDS:
            e = stats_[intersection_id]
            lines.append(
                f"| {name} | {intersection_id} | {e['keep']:.2f} | {e['switch']:.2f} | {e['extend']:.2f} | {e['rejected']:.2f} |"
            )

    with open(RESULTS_DIR / "DQN_COMPARISON_RESULTS.md", "w", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")


# --------------------------------------------------------------------- CLI
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("tune", "train", "ablation", "report"))
    parser.add_argument("--budget", type=float, default=240, help="time budget in seconds")
    parser.add_argument("--episodes", type=int, default=400)
    parser.add_argument("--runs", type=int, default=None)
    arguments = parser.parse_args()

    if arguments.stage == "tune":
        stage_tune(arguments.budget)
    elif arguments.stage == "train":
        stage_train(arguments.budget, arguments.episodes, arguments.runs or 3)
    elif arguments.stage == "ablation":
        stage_train(arguments.budget, arguments.episodes, arguments.runs or 2, separate=True)
    else:
        stage_report()


if __name__ == "__main__":
    main()
