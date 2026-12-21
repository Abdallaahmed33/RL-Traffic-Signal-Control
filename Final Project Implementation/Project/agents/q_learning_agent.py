import json
from bisect import bisect_right

import numpy as np

from agents.base_agent import BaseAgent
from agents.action_mask import valid_action_mask

from config import (
    STATE_FEATURES,
    QUEUE_THRESHOLDS,
    WAITING_TIME_THRESHOLDS,
    GREEN_ELAPSED_THRESHOLDS,
    NEIGHBOR_PRESSURE_THRESHOLDS,
    ACTION_KEEP,
    ACTION_SWITCH,
    ACTION_EXTEND,
    ACTION_NAMES,
    Q_LEARNING_PARAMS
)

LEVEL_LABELS = ("low", "medium", "high")

# Used to break ties between equal Q-values (e.g. in states never visited).
ACTION_TIE_PRIORITY = (ACTION_EXTEND, ACTION_KEEP, ACTION_SWITCH)


class StateDiscretizer:
    """Converts the 8 raw state features into a single integer state index.

    Continuous features (queues, waiting times, green elapsed, neighbour
    pressure) are split into buckets using thresholds from ``config.py``.
    ``current_phase`` (2 values) and ``is_yellow`` (2 values) are kept as is.
    With ``use_waiting=False`` the two waiting-time features are dropped,
    which gives a much smaller state space (324 instead of 2916 states).
    """

    def __init__(self, use_waiting=True):
        self.use_waiting = use_waiting

        thresholds = {
            "queue_north_south": QUEUE_THRESHOLDS,
            "queue_east_west": QUEUE_THRESHOLDS,
            "waiting_north_south": WAITING_TIME_THRESHOLDS,
            "waiting_east_west": WAITING_TIME_THRESHOLDS,
            "current_phase": None,
            "is_yellow": None,
            "green_elapsed": GREEN_ELAPSED_THRESHOLDS,
            "neighbor_queue_pressure": NEIGHBOR_PRESSURE_THRESHOLDS
        }

        self.features = [
            feature for feature in STATE_FEATURES
            if use_waiting or not feature.startswith("waiting_")
        ]

        self.feature_index = {
            feature: STATE_FEATURES.index(feature)
            for feature in self.features
        }

        self.thresholds = {
            feature: thresholds[feature] for feature in self.features
        }

        self.sizes = [
            2 if self.thresholds[feature] is None
            else len(self.thresholds[feature]) + 1
            for feature in self.features
        ]

        self.n_states = int(np.prod(self.sizes))

    def bucket(self, feature, value):
        thresholds = self.thresholds[feature]

        if thresholds is None:
            return int(value)

        return bisect_right(thresholds, value)

    def encode(self, observation):
        index = 0

        for feature, size in zip(self.features, self.sizes):
            value = observation[self.feature_index[feature]]
            index = index * size + self.bucket(feature, value)

        return index

    def decode(self, state_index):
        buckets = []

        for size in reversed(self.sizes):
            buckets.append(state_index % size)
            state_index //= size

        return dict(zip(self.features, reversed(buckets)))

    def describe(self, observation):
        """Human readable description of the discretized state."""
        description = {}

        for feature in self.features:
            bucket = self.bucket(
                feature, observation[self.feature_index[feature]]
            )

            if feature == "current_phase":
                description[feature] = (
                    "north_south" if bucket == 0 else "east_west"
                )
            elif feature == "is_yellow":
                description[feature] = "yes" if bucket else "no"
            else:
                description[feature] = LEVEL_LABELS[bucket]

        return description


class QLearningAgent(BaseAgent): # Implementation of the first RL algorithm 
    """Tabular Q-Learning agent controlling a single intersection.

    Each intersection gets its own independent agent and Q-table
    (independent Q-learners). The agents interact only through the
    environment: the neighbour queue pressure is part of every agent's state
    and reward.
    """

    def __init__(
        self,
        alpha=Q_LEARNING_PARAMS["alpha"],
        gamma=Q_LEARNING_PARAMS["gamma"],
        epsilon_start=Q_LEARNING_PARAMS["epsilon_start"],
        epsilon_min=Q_LEARNING_PARAMS["epsilon_min"],
        epsilon_decay=0.995,
        alpha_min=None,
        alpha_decay=1.0,
        use_waiting=True,
        mask_invalid=False,
        seed=None
    ):
        super().__init__()

        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")

        if not 0 <= gamma <= 1:
            raise ValueError("gamma must be in [0, 1]")

        if not 0 <= epsilon_min <= epsilon_start <= 1:
            raise ValueError("Require 0 <= epsilon_min <= epsilon_start <= 1")

        if not 0 < epsilon_decay <= 1:
            raise ValueError("epsilon_decay must be in (0, 1]")

        if not 0 < alpha_decay <= 1:
            raise ValueError("alpha_decay must be in (0, 1]")

        self.alpha_start = alpha
        self.alpha = alpha
        # By default the learning rate is constant (alpha_min == alpha).
        self.alpha_min = alpha if alpha_min is None else alpha_min
        self.alpha_decay = alpha_decay
        self.gamma = gamma
        self.epsilon_start = epsilon_start
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.use_waiting = use_waiting
        self.mask_invalid = mask_invalid

        self.rng = np.random.default_rng(seed)

        self.discretizer = StateDiscretizer(use_waiting=use_waiting)

        self.q_table = np.zeros((self.discretizer.n_states, self.action_dim))
        self.visits = np.zeros(
            (self.discretizer.n_states, self.action_dim), dtype=np.int64
        )

        self.episodes_trained = 0

        self._abs_delta_sum = 0.0
        self._abs_delta_max = 0.0
        self._updates = 0
        self._previous_policy = None

    # ---------- acting ----------
    def get_q_values(self, observation):
        self.validate_observation(observation)
        return self.q_table[self.discretizer.encode(observation)].copy()

    def greedy_action(self, state_index, valid=None):
        q_values = self.q_table[state_index]

        if valid is None:
            valid = np.ones(len(q_values), dtype=bool)

        best = q_values[valid].max()

        for action in ACTION_TIE_PRIORITY:
            if valid[action] and q_values[action] == best:
                return action

        return ACTION_KEEP

    def _select_action(self, observation): # Defining agents' roles and responsibilities 
        state_index = self.discretizer.encode(observation)

        if self.mask_invalid:
            valid = valid_action_mask(observation)

            if self.training and self.rng.random() < self.epsilon:
                return int(self.rng.choice(np.flatnonzero(valid)))

            return self.greedy_action(state_index, valid)

        if self.training and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.action_dim))

        return self.greedy_action(state_index)

    def get_policy(self):
        """Greedy action for every discretized state (vectorised)."""
        best = self.q_table.max(axis=1, keepdims=True)
        is_best = self.q_table == best

        policy = np.full(self.q_table.shape[0], ACTION_KEEP, dtype=np.int64)

        # Assign in reverse priority so the highest priority action wins ties.
        for action in reversed(ACTION_TIE_PRIORITY):
            policy[is_best[:, action]] = action

        return policy

    # ---------- learning ----------
    def update(self, state, action, reward, next_state, done):
        if not self.training:
            return None

        state_index = self.discretizer.encode(state)
        next_index = self.discretizer.encode(next_state)

        # ``done`` is a time-limit truncation, so the future value is kept.
        if self.mask_invalid:
            next_value = self.q_table[next_index][valid_action_mask(next_state)].max()
        else:
            next_value = self.q_table[next_index].max()

        target = reward + self.gamma * next_value

        delta = target - self.q_table[state_index, action]

        self.q_table[state_index, action] += self.alpha * delta
        self.visits[state_index, action] += 1

        self._abs_delta_sum += abs(delta)
        self._abs_delta_max = max(self._abs_delta_max, abs(delta))
        self._updates += 1

        return delta

    def end_episode(self):
        """Decay epsilon and return convergence statistics of the episode."""
        self.episodes_trained += 1
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        self.alpha = max(self.alpha_min, self.alpha * self.alpha_decay)

        policy = self.get_policy()
        visited = self.visits.sum(axis=1) > 0

        if self._previous_policy is None:
            policy_change = 1.0
        elif visited.any():
            policy_change = float(
                (policy[visited] != self._previous_policy[visited]).mean()
            )
        else:
            policy_change = 0.0

        self._previous_policy = policy

        stats = {
            "mean_abs_td_error": (
                self._abs_delta_sum / self._updates if self._updates else 0.0
            ),
            "max_abs_td_error": self._abs_delta_max,
            "policy_change_rate": policy_change,
            "visited_states": int(visited.sum()),
            "epsilon": self.epsilon,
            "alpha": self.alpha
        }

        self._abs_delta_sum = 0.0
        self._abs_delta_max = 0.0
        self._updates = 0

        return stats

    def reset(self):
        # Learning state (Q-table, epsilon) persists between episodes.
        pass

    # ---------- persistence ----------
    def get_hyperparameters(self):
        return {
            "alpha": self.alpha_start,
            "alpha_min": self.alpha_min,
            "alpha_decay": self.alpha_decay,
            "gamma": self.gamma,
            "epsilon_start": self.epsilon_start,
            "epsilon_min": self.epsilon_min,
            "epsilon_decay": self.epsilon_decay,
            "use_waiting": self.use_waiting,
            "mask_invalid": self.mask_invalid
        }

    def save(self, path):
        np.savez(
            path,
            q_table=self.q_table,
            visits=self.visits,
            hyperparameters=json.dumps(self.get_hyperparameters()),
            episodes_trained=self.episodes_trained,
            epsilon=self.epsilon
        )

    @classmethod
    def load(cls, path, seed=None):
        data = np.load(path, allow_pickle=False)
        hyperparameters = json.loads(str(data["hyperparameters"]))

        agent = cls(seed=seed, **hyperparameters)
        agent.q_table = data["q_table"].copy()
        agent.visits = data["visits"].copy()
        agent.episodes_trained = int(data["episodes_trained"])
        agent.epsilon = float(data["epsilon"])
        agent.set_training(False)

        return agent

    def action_name(self, action):
        return ACTION_NAMES[action]
