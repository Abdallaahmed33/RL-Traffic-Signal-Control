"""Evaluation helpers shared by all controllers (baselines, Q-Learning, DQN)."""
import statistics
import time

from environment.traffic_env import TrafficSignalEnv
from training.episode_runner import run_episode

from config import ACTION_NAMES, INTERSECTION_IDS, MAX_EPISODE_STEPS

METRIC_KEYS = (
    "reward",
    "avg_queue",
    "avg_wait",
    "avg_trip",
    "arrived",
    "generated",
    "completion_rate",
    "exec_time"
)


def evaluate_controller(level, make_controller, seeds): # Implementation of at least two evaluation methods with results
    """Run one greedy/evaluation episode per seed and collect the metrics."""
    rows = []

    for seed in seeds:
        env = TrafficSignalEnv(traffic_level=level, seed=seed)
        controller = make_controller()

        start = time.perf_counter()
        result = run_episode(env, controller, seed=seed, training=False)
        elapsed = time.perf_counter() - start

        metrics = result["network_metrics"]

        rows.append({
            "seed": seed,
            "reward": result["episode_reward"],
            "avg_queue": metrics["episode_average_queue_length"],
            "avg_wait": metrics["average_waiting_time"],
            "avg_trip": metrics["average_trip_time"],
            "arrived": metrics["total_vehicles_arrived"],
            "generated": metrics["total_vehicles_generated"],
            "completion_rate": (
                metrics["total_vehicles_arrived"]
                / max(1, metrics["total_vehicles_generated"])
            ),
            "exec_time": elapsed,
            **{
                f"reward_{intersection_id}": result["rewards_by_intersection"][
                    intersection_id
                ]
                for intersection_id in INTERSECTION_IDS
            }
        })

    return rows


def evaluate_environment(make_env, make_controller, seeds):
    """Like ``evaluate_controller`` but for any environment (for example a
    traffic scenario that changes during the episode)."""
    rows = []

    for seed in seeds:
        env = make_env(seed)

        start = time.perf_counter()
        result = run_episode(env, make_controller(), seed=seed, training=False)
        elapsed = time.perf_counter() - start

        metrics = result["network_metrics"]

        rows.append({
            "seed": seed,
            "reward": result["episode_reward"],
            "avg_queue": metrics["episode_average_queue_length"],
            "avg_wait": metrics["average_waiting_time"],
            "avg_trip": metrics["average_trip_time"],
            "arrived": metrics["total_vehicles_arrived"],
            "generated": metrics["total_vehicles_generated"],
            "completion_rate": (
                metrics["total_vehicles_arrived"]
                / max(1, metrics["total_vehicles_generated"])
            ),
            "exec_time": elapsed
        })

    return rows


def summarize(rows):
    """Mean and standard deviation of every numeric column."""
    summary = {}

    for key in rows[0]:
        if key == "seed":
            continue

        values = [row[key] for row in rows]

        summary[key] = statistics.mean(values)
        summary[key + "_std"] = (
            statistics.stdev(values) if len(values) > 1 else 0.0
        )

    return summary


def rollout_with_trace(level, agents, seed, steps=MAX_EPISODE_STEPS):
    """Greedy rollout that records every decision (state, Q-values, action).

    Used to show how the agents decide and interact, and as input for the
    explainability (XAI) part.
    """
    env = TrafficSignalEnv(traffic_level=level, seed=seed)
    states, _ = env.reset(seed=seed)

    for agent in agents.values():
        agent.set_training(False)

    trace = []

    for step in range(steps):
        actions = {
            intersection_id: agents[intersection_id].select_action(
                states[intersection_id]
            )
            for intersection_id in INTERSECTION_IDS
        }

        q_values = {}

        for intersection_id in INTERSECTION_IDS:
            getter = getattr(agents[intersection_id], "get_q_values", None)
            q_values[intersection_id] = getter(states[intersection_id]) if getter else None

        next_states, rewards, terminated, truncated, info = env.step(actions)

        for intersection_id in INTERSECTION_IDS:
            row = {
                "step": step,
                "time": info["simulation_time"],
                "intersection": intersection_id,
                "state": states[intersection_id],
                "action": actions[intersection_id],
                "action_name": ACTION_NAMES[actions[intersection_id]],
                "applied": info["actions_applied"][intersection_id],
                "reward": rewards[intersection_id],
                "q_values": q_values[intersection_id]
            }

            describer = getattr(
                agents[intersection_id].discretizer, "describe", None
            ) if hasattr(agents[intersection_id], "discretizer") else None

            row["description"] = describer(states[intersection_id]) if describer else None

            trace.append(row)

        states = next_states

        if terminated or truncated:
            break

    return trace
