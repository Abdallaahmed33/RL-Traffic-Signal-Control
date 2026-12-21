"""Compare the baseline controllers under all traffic levels.

Baselines: Fixed-Time (several green durations), Random, Longest-Queue.
Results are averaged over EVALUATION_SEEDS and saved to
results/logs/baseline_comparison.csv.

Run from the project root:  python compare_baselines.py
"""
import csv
import statistics

from config import (
    TRAFFIC_LEVELS,
    EVALUATION_SEEDS,
    FIXED_BASELINE_GREEN_TIMES,
    LOGS_DIR,
    create_output_dirs
)
from environment.traffic_env import TrafficSignalEnv
from agents.fixed_time_agent import FixedTimeAgent
from agents.random_agent import RandomAgent
from agents.rule_based_agent import LongestQueueAgent
from training.episode_runner import run_episode, build_agents


def get_controllers():
    controllers = {}

    for green_time in FIXED_BASELINE_GREEN_TIMES:
        controllers[f"Fixed-{green_time}s"] = (
            lambda green_time=green_time: FixedTimeAgent(green_time)
        )

    controllers["Random"] = lambda: build_agents(RandomAgent, seed=0)
    controllers["LongestQueue"] = lambda: build_agents(LongestQueueAgent)

    return controllers


def evaluate(level, make_controller):
    rows = []

    for seed in EVALUATION_SEEDS:
        env = TrafficSignalEnv(traffic_level=level, seed=seed)
        result = run_episode(env, make_controller(), seed=seed, training=False)
        metrics = result["network_metrics"]

        rows.append({
            "reward": result["episode_reward"],
            "avg_queue": metrics["episode_average_queue_length"],
            "avg_wait": metrics["average_waiting_time"],
            "avg_trip": metrics["average_trip_time"],
            "arrived": metrics["total_vehicles_arrived"],
            "generated": metrics["total_vehicles_generated"]
        })

    summary = {}

    for key in rows[0]:
        values = [row[key] for row in rows]
        summary[key] = statistics.mean(values)
        summary[key + "_std"] = (
            statistics.stdev(values) if len(values) > 1 else 0.0
        )

    return summary


def main():
    create_output_dirs()

    output_rows = []

    header = (
        f"{'Level':<8}{'Controller':<14}{'Reward':>10}{'AvgQueue':>10}"
        f"{'AvgWait':>10}{'AvgTrip':>10}{'Arrived':>10}"
    )

    print(header)
    print("-" * len(header))

    for level in TRAFFIC_LEVELS:
        for name, make_controller in get_controllers().items():
            s = evaluate(level, make_controller)

            print(
                f"{level:<8}{name:<14}{s['reward']:>10.1f}"
                f"{s['avg_queue']:>10.2f}{s['avg_wait']:>10.2f}"
                f"{s['avg_trip']:>10.2f}{s['arrived']:>10.1f}"
            )

            output_rows.append({"level": level, "controller": name, **s})

    path = LOGS_DIR / "baseline_comparison.csv"

    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(output_rows[0].keys()))
        writer.writeheader()
        writer.writerows(output_rows)

    print(f"\nSaved: {path}")


if __name__ == "__main__":
    main()
