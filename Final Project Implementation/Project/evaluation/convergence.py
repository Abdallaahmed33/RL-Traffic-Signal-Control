"""Convergence analysis of the learning curves."""
import numpy as np


def moving_average(values, window):
    """Trailing moving average (same length as the input)."""
    values = np.asarray(values, dtype=float)

    if window <= 1 or len(values) == 0:
        return values.copy()

    cumulative = np.cumsum(np.insert(values, 0, 0.0))
    result = np.empty_like(values)

    for index in range(len(values)):
        start = max(0, index - window + 1)
        result[index] = (cumulative[index + 1] - cumulative[start]) / (index + 1 - start)

    return result


def analyze_checkpoints(episodes, rewards, fraction=0.9, window=3, final_points=5): # Implementation of at least two evaluation methods with results
    """Convergence statistics of a greedy-evaluation curve.

    * ``initial``  - reward before training (episode 0).
    * ``plateau``  - mean of the last ``final_points`` checkpoints.
    * ``convergence_episode`` - first checkpoint from which the smoothed curve
      stays above ``initial + fraction * (plateau - initial)``.
    * ``plateau_std`` - standard deviation of the last checkpoints
      (how stable the final policy is).
    """
    episodes = np.asarray(episodes, dtype=float)
    rewards = np.asarray(rewards, dtype=float)

    if len(rewards) < 3:
        raise ValueError("At least 3 checkpoints are required")

    smoothed = moving_average(rewards, window)

    initial = float(rewards[0])
    final_points = min(final_points, len(rewards))
    plateau = float(rewards[-final_points:].mean())
    plateau_std = float(rewards[-final_points:].std())

    improvement = plateau - initial

    convergence_episode = None

    if improvement > 0:
        target = initial + fraction * improvement
        above = smoothed >= target

        for index in range(len(above)):
            if above[index:].all():
                convergence_episode = int(episodes[index])
                break

    return {
        "initial": initial,
        "plateau": plateau,
        "plateau_std": plateau_std,
        "improvement": improvement,
        "convergence_episode": convergence_episode,
        "best_checkpoint": float(rewards.max()),
        "best_checkpoint_episode": int(episodes[int(rewards.argmax())])
    }


def analyze_stability(history, fraction=0.1):
    """Q-table stability: TD error and policy change early vs late."""
    count = max(1, int(len(history) * fraction))

    td = np.array([row["mean_abs_td_error"] for row in history])
    change = np.array([row["policy_change_rate"] for row in history])

    return {
        "td_error_first": float(td[:count].mean()),
        "td_error_last": float(td[-count:].mean()),
        "policy_change_first": float(change[1:count + 1].mean()) if len(change) > count else float(change[:count].mean()),
        "policy_change_last": float(change[-count:].mean()),
        "visited_states_final": float(history[-1]["visited_states"])
    }
