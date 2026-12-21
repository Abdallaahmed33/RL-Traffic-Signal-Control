"""Training on a mixture of traffic levels (to test generalisation)."""
import numpy as np

from environment.traffic_env import TrafficSignalEnv
from training.episode_runner import run_episode
from training.q_learning_trainer import build_q_agents, greedy_reward
from training.dqn_trainer import build_dqn_agents

from config import (
    TRAFFIC_LEVELS,
    INTERSECTION_IDS,
    TRAINING_SEED_BASE,
    VALIDATION_SEEDS
)


def train_mixed(
    kind,
    episodes,
    params=None,
    run_seed=0,
    levels=TRAFFIC_LEVELS,
    eval_every=40,
    eval_seeds=VALIDATION_SEEDS[:2]
):
    """Train Q-Learning (``kind='q'``) or DQN (``kind='dqn'``) agents on a
    cycle of traffic levels: every episode uses the next level."""
    if kind not in ("q", "dqn"):
        raise ValueError("kind must be 'q' or 'dqn'")

    if episodes <= 0:
        raise ValueError("episodes must be positive")

    builder = build_q_agents if kind == "q" else build_dqn_agents

    agents = builder(params, episodes, seed=run_seed * 100)

    envs = {
        level: TrafficSignalEnv(level, seed=TRAINING_SEED_BASE + run_seed)
        for level in levels
    }

    def mixed_validation():
        return float(np.mean([
            greedy_reward(envs[level], agents, eval_seeds) for level in levels
        ]))

    history = []
    checkpoints = [(0, mixed_validation())]

    for episode in range(1, episodes + 1):
        level = levels[(episode - 1) % len(levels)]

        result = run_episode(
            envs[level],
            agents,
            seed=TRAINING_SEED_BASE + run_seed * 10000 + episode,
            training=True
        )

        for agent in agents.values():
            agent.end_episode()

        history.append({
            "episode": episode,
            "level": level,
            "reward": result["episode_reward"]
        })

        if episode % eval_every == 0 or episode == episodes:
            checkpoints.append((episode, mixed_validation()))

    return {"agents": agents, "history": history, "checkpoints": checkpoints}
