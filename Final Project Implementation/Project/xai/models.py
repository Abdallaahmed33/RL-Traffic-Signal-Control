"""A common interface for the explainers.

``PolicyModel`` wraps a trained agent (DQN or Q-Learning) so that the
explanation methods can query its Q-values and its greedy action for any raw
observation, without knowing the type of the agent.
"""
import numpy as np

from config import (
    STATE_FEATURES,
    ACTION_NAMES,
    DQN_STATE_SCALES,
    MIN_GREEN_TIME_SECONDS,
    ACTION_KEEP,
    ACTION_SWITCH,
    ACTION_EXTEND
)

FEATURE_LABELS = {
    "queue_north_south": "queue north-south (vehicles)",
    "queue_east_west": "queue east-west (vehicles)",
    "waiting_north_south": "waiting time north-south (s)",
    "waiting_east_west": "waiting time east-west (s)",
    "current_phase": "current green phase (0 = north-south, 1 = east-west)",
    "is_yellow": "yellow light (0/1)",
    "green_elapsed": "green time elapsed (s)",
    "neighbor_queue_pressure": "neighbour queue pressure"
}

SHORT_LABELS = {
    "queue_north_south": "queue NS",
    "queue_east_west": "queue EW",
    "waiting_north_south": "wait NS",
    "waiting_east_west": "wait EW",
    "current_phase": "phase",
    "is_yellow": "yellow",
    "green_elapsed": "green elapsed",
    "neighbor_queue_pressure": "neighbour pressure"
}

FEATURE_SCALES = dict(zip(STATE_FEATURES, DQN_STATE_SCALES))

GREEN = STATE_FEATURES.index("green_elapsed")
YELLOW = STATE_FEATURES.index("is_yellow")


def effective_actions(actions, observations):
    """Action that really happens in the environment.

    A switch before the minimum green time and every action during a yellow
    light are ignored by the environment, so they behave like ``keep``.
    """
    observations = np.atleast_2d(np.asarray(observations, dtype=float))
    actions = np.asarray(actions)

    ignored = (observations[:, YELLOW] == 1) | (
        (actions == ACTION_SWITCH) & (observations[:, GREEN] < MIN_GREEN_TIME_SECONDS)
    )

    return np.where(ignored, ACTION_KEEP, actions)


def valid_actions(observation):
    """Actions that make a real difference in a state."""
    observation = np.asarray(observation, dtype=float)

    if observation[YELLOW] == 1:
        return [ACTION_KEEP]

    if observation[GREEN] < MIN_GREEN_TIME_SECONDS:
        return [ACTION_KEEP, ACTION_EXTEND]

    return [ACTION_KEEP, ACTION_SWITCH, ACTION_EXTEND]


class PolicyModel:
    """Greedy policy and Q-values of a trained agent on raw observations."""

    def __init__(self, agent, name):
        self.agent = agent
        self.name = name
        self.is_table = hasattr(agent, "q_table")
        self.median_gap = 1.0

    def q_values(self, observations):
        observations = np.atleast_2d(np.asarray(observations, dtype=float))

        if not self.is_table:
            return np.asarray(self.agent.predict_q(observations), dtype=float)

        encode = self.agent.discretizer.encode

        return np.array([
            self.agent.q_table[encode(tuple(row))] for row in observations
        ])

    def act(self, observations):
        observations = np.atleast_2d(np.asarray(observations, dtype=float))

        if not self.is_table:
            return self.q_values(observations).argmax(axis=1)

        encode = self.agent.discretizer.encode

        return np.array([
            self.agent.greedy_action(encode(tuple(row))) for row in observations
        ])

    def act_effective(self, observations):
        """Greedy action after removing the actions the environment ignores."""
        observations = np.atleast_2d(np.asarray(observations, dtype=float))

        return effective_actions(self.act(observations), observations)

    def decision_gap(self, observation):
        """Q-value gap between the best and the second best valid action."""
        observation = np.asarray(observation, dtype=float)

        valid = valid_actions(observation)

        if len(valid) < 2:
            return float("inf")

        values = np.sort(self.q_values(observation)[0][valid])[::-1]

        return float(values[0] - values[1])

    def calibrate(self, observations):
        """Learn the typical gap of this agent from a sample of its states."""
        gaps = [self.decision_gap(row) for row in np.atleast_2d(observations)]
        gaps = [gap for gap in gaps if np.isfinite(gap)]

        self.median_gap = float(np.median(gaps)) if gaps else 1.0

        return self.median_gap

    def confidence(self, observation):
        """Decision gap divided by the typical gap of the agent.

        Below 0.25 the decision is a close call, above 1 it is clearer than a
        typical decision of this agent.
        """
        gap = self.decision_gap(observation)

        if not np.isfinite(gap):
            return float("inf")

        return gap / max(self.median_gap, 1e-9)


def action_name(action):
    return ACTION_NAMES[int(action)]
