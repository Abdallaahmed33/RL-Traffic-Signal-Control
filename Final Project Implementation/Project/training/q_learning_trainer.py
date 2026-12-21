"""Training loop for the independent tabular Q-Learning agents."""
import numpy as np

from agents.q_learning_agent import QLearningAgent
from environment.traffic_env import TrafficSignalEnv
from training.episode_runner import run_episode, build_agents

from config import (
    INTERSECTION_IDS,
    Q_LEARNING_PARAMS,
    TRAINING_SEED_BASE,
    VALIDATION_SEEDS
)


def exponential_decay_rate(start, end, episodes, fraction):
    """Per-episode multiplier that goes from ``start`` to ``end`` in
    ``fraction * episodes`` episodes."""
    if end >= start:
        return 1.0

    steps = max(1, int(episodes * fraction))

    return (max(end, 1e-6) / start) ** (1.0 / steps)


def build_q_agents(params, episodes, seed=0):
    params = {**Q_LEARNING_PARAMS, **(params or {})}

    return build_agents(
        QLearningAgent,
        seed=seed,
        alpha=params["alpha"],
        alpha_min=params["alpha_final"],
        alpha_decay=exponential_decay_rate(
            params["alpha"],
            params["alpha_final"],
            episodes,
            params["alpha_decay_fraction"]
        ),
        gamma=params["gamma"],
        epsilon_start=params["epsilon_start"],
        epsilon_min=params["epsilon_min"],
        epsilon_decay=exponential_decay_rate(
            params["epsilon_start"],
            params["epsilon_min"],
            episodes,
            params["epsilon_decay_fraction"]
        ),
        use_waiting=params["use_waiting"],
        mask_invalid=params.get("mask_invalid", False)
    )


def greedy_reward(env, agents, seeds):
    """Mean episode reward of the greedy policy (no exploration, no learning)."""
    rewards = [
        run_episode(env, agents, seed=seed, training=False)["episode_reward"]
        for seed in seeds
    ]

    return float(np.mean(rewards))


def train_q_learning( # Implementation of the first RL algorithm 
    level,
    episodes,
    params=None,
    run_seed=0,
    eval_every=20,
    eval_seeds=VALIDATION_SEEDS[:3],
    on_progress=None
):
    """Train one independent Q-Learning agent per intersection.

    Returns a dict with the trained ``agents``, the per-episode ``history``
    (training reward, exploration, TD error, policy change ...) and the
    ``checkpoints`` list of (episode, greedy validation reward).
    """
    if episodes <= 0:
        raise ValueError("episodes must be positive")

    params = {**Q_LEARNING_PARAMS, **(params or {})}

    agents = build_q_agents(params, episodes, seed=run_seed * 100)

    env = TrafficSignalEnv(level, seed=TRAINING_SEED_BASE + run_seed)

    history = []
    checkpoints = [(0, greedy_reward(env, agents, eval_seeds))]

    for episode in range(1, episodes + 1):
        episode_seed = TRAINING_SEED_BASE + run_seed * 10000 + episode

        result = run_episode(env, agents, seed=episode_seed, training=True)

        stats = [agent.end_episode() for agent in agents.values()]

        metrics = result["network_metrics"]

        history.append({
            "episode": episode,
            "reward": result["episode_reward"],
            **{
                f"reward_{intersection_id}": result["rewards_by_intersection"][
                    intersection_id
                ]
                for intersection_id in INTERSECTION_IDS
            },
            "epsilon": stats[0]["epsilon"],
            "alpha": stats[0]["alpha"],
            "mean_abs_td_error": float(
                np.mean([item["mean_abs_td_error"] for item in stats])
            ),
            "policy_change_rate": float(
                np.mean([item["policy_change_rate"] for item in stats])
            ),
            "visited_states": float(
                np.mean([item["visited_states"] for item in stats])
            ),
            "avg_queue": metrics["episode_average_queue_length"],
            "avg_trip": metrics["average_trip_time"]
        })

        if episode % eval_every == 0 or episode == episodes:
            checkpoints.append(
                (episode, greedy_reward(env, agents, eval_seeds))
            )

        if on_progress is not None:
            on_progress(episode, history[-1])

    return {
        "agents": agents,
        "history": history,
        "checkpoints": checkpoints,
        "params": params
    }


def save_agents(agents, path_prefix):
    for intersection_id, agent in agents.items():
        agent.save(f"{path_prefix}_{intersection_id}.npz")


def load_agents(path_prefix):
    return {
        intersection_id: QLearningAgent.load(f"{path_prefix}_{intersection_id}.npz")
        for intersection_id in INTERSECTION_IDS
    }
