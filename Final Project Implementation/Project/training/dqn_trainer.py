"""Training loop for the DQN agents."""
import time

import numpy as np

from agents.dqn_agent import DQNAgent, DQNCore
from environment.traffic_env import TrafficSignalEnv
from training.episode_runner import run_episode
from training.q_learning_trainer import exponential_decay_rate, greedy_reward

from config import (
    INTERSECTION_IDS,
    DQN_PARAMS,
    TRAINING_SEED_BASE,
    VALIDATION_SEEDS
)


def build_dqn_agents(params, episodes, seed=0):
    """One DQN agent per intersection (shared or separate networks)."""
    params = {**DQN_PARAMS, **(params or {})}

    epsilon_decay = exponential_decay_rate(
        params["epsilon_start"],
        params["epsilon_min"],
        episodes,
        params["epsilon_decay_fraction"]
    )

    if params["share_parameters"]:
        core = DQNCore(params, seed=seed, n_agents=len(INTERSECTION_IDS))
        cores = [core] * len(INTERSECTION_IDS)
    else:
        cores = [
            DQNCore(params, seed=seed + index, n_agents=1)
            for index in range(len(INTERSECTION_IDS))
        ]

    return {
        intersection_id: DQNAgent(
            core=core,
            epsilon_decay=epsilon_decay,
            seed=seed * 100 + index
        )
        for index, (intersection_id, core) in enumerate(zip(INTERSECTION_IDS, cores))
    }


def train_dqn( # Implementation of the second RL algorithm 
    level,
    episodes,
    params=None,
    run_seed=0,
    eval_every=20,
    eval_seeds=VALIDATION_SEEDS[:3],
    on_progress=None
):
    """Train the DQN agents.

    Returns the trained ``agents``, the per-episode ``history``, the greedy
    validation ``checkpoints`` and the wall-clock ``training_time``.
    """
    if episodes <= 0:
        raise ValueError("episodes must be positive")

    params = {**DQN_PARAMS, **(params or {})}

    agents = build_dqn_agents(params, episodes, seed=run_seed)

    env = TrafficSignalEnv(level, seed=TRAINING_SEED_BASE + run_seed)

    history = []
    checkpoints = [(0, greedy_reward(env, agents, eval_seeds))]

    training_time = 0.0

    for episode in range(1, episodes + 1):
        episode_seed = TRAINING_SEED_BASE + run_seed * 10000 + episode

        start = time.perf_counter()

        result = run_episode(env, agents, seed=episode_seed, training=True)

        stats = [agent.end_episode() for agent in agents.values()]

        training_time += time.perf_counter() - start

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
            "loss": float(np.mean([item["loss"] for item in stats])),
            "mean_abs_td_error": float(
                np.mean([item["mean_abs_td_error"] for item in stats])
            ),
            "mean_max_q": float(np.mean([item["mean_max_q"] for item in stats])),
            "avg_queue": metrics["episode_average_queue_length"],
            "avg_trip": metrics["average_trip_time"]
        })

        if episode % eval_every == 0 or episode == episodes:
            checkpoints.append((episode, greedy_reward(env, agents, eval_seeds)))

        if on_progress is not None:
            on_progress(episode, history[-1])

    return {
        "agents": agents,
        "history": history,
        "checkpoints": checkpoints,
        "params": {**params, "hidden_sizes": list(params["hidden_sizes"])},
        "training_time": training_time
    }
