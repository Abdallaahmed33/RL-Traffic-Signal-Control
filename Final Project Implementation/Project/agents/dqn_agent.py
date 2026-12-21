"""Deep Q-Network (DQN) agents implemented with NumPy.

The network, the Adam optimiser and the back-propagation are written with
NumPy only, so the project does not depend on PyTorch. The algorithm is the
standard DQN:

* an online network Q(s, a; theta) approximating the action values,
* a replay buffer sampled uniformly,
* a target network copied from the online network every few learning steps,
* epsilon-greedy exploration,
* the Huber loss on the temporal-difference error and gradient clipping.

Every intersection is controlled by its own ``DQNAgent`` object that decides
from the local observation of its intersection. By default the agents share
one network and one replay buffer (``share_parameters=True``), which is a
common choice in multi-intersection traffic control because the four
intersections have the same structure and the shared network learns from four
times more data. ``share_parameters=False`` gives every agent its own network.
"""
import json

import numpy as np

from agents.base_agent import BaseAgent
from agents.action_mask import valid_action_mask

from config import (
    STATE_DIM,
    ACTION_DIM,
    STATE_FEATURES,
    DQN_STATE_SCALES,
    DQN_PARAMS
)


class NumpyMLP:
    """Fully connected network with ReLU hidden layers and a linear output."""

    def __init__(self, sizes, rng=None):
        self.sizes = tuple(int(size) for size in sizes)
        self.weights = []
        self.biases = []

        rng = rng if rng is not None else np.random.default_rng(0)

        for fan_in, fan_out in zip(self.sizes[:-1], self.sizes[1:]):
            limit = np.sqrt(2.0 / fan_in)  # He initialisation

            self.weights.append(
                (rng.standard_normal((fan_in, fan_out)) * limit).astype(np.float32)
            )
            self.biases.append(np.zeros(fan_out, dtype=np.float32))

    def parameters(self):
        parameters = []

        for weight, bias in zip(self.weights, self.biases):
            parameters += [weight, bias]

        return parameters

    def parameter_count(self):
        return int(sum(parameter.size for parameter in self.parameters()))

    def forward(self, inputs, keep_cache=False):
        activations = [inputs]
        values = inputs

        last = len(self.weights) - 1

        for index, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            values = values @ weight + bias

            if index < last:
                values = np.maximum(values, 0.0)

            activations.append(values)

        if keep_cache:
            return values, activations

        return values

    def backward(self, activations, grad_output):
        """Gradients of every parameter given the gradient of the output."""
        gradients = [None] * (2 * len(self.weights))
        grad = grad_output

        for index in reversed(range(len(self.weights))):
            gradients[2 * index] = activations[index].T @ grad
            gradients[2 * index + 1] = grad.sum(axis=0)

            if index > 0:
                grad = grad @ self.weights[index].T
                grad = grad * (activations[index] > 0)

        return gradients

    def copy_from(self, other):
        for target, source in zip(self.parameters(), other.parameters()):
            target[...] = source


class DQNCore:
    """Network, target network, optimiser and replay buffer."""

    def __init__(self, params=None, seed=None, n_agents=1):
        self.params = {**DQN_PARAMS, **(params or {})}
        self.n_agents = n_agents

        self.rng = np.random.default_rng(seed)

        sizes = (STATE_DIM, *self.params["hidden_sizes"], ACTION_DIM)

        self.online = NumpyMLP(sizes, self.rng)
        self.target = NumpyMLP(sizes, self.rng)
        self.target.copy_from(self.online)

        capacity = self.params["buffer_size"]

        self.states = np.zeros((capacity, STATE_DIM), dtype=np.float32)
        self.next_states = np.zeros((capacity, STATE_DIM), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_valid = np.ones((capacity, ACTION_DIM), dtype=bool)

        self.size = 0
        self.position = 0

        # Adam state
        self.m = [np.zeros_like(p) for p in self.online.parameters()]
        self.v = [np.zeros_like(p) for p in self.online.parameters()]
        self.adam_step = 0

        self.pushes = 0
        self.learn_steps = 0

        # statistics of the current episode
        self._loss_sum = 0.0
        self._td_sum = 0.0
        self._q_sum = 0.0
        self._learn_count = 0
        self._stats_snapshot = None
        self._stats_calls = 0

    # ------------------------------------------------------------ replay
    def push(self, state, action, reward, next_state, next_valid=None):
        index = self.position

        self.states[index] = state
        self.next_states[index] = next_state
        self.actions[index] = action
        self.rewards[index] = reward

        if next_valid is not None:
            self.next_valid[index] = next_valid

        self.position = (self.position + 1) % self.params["buffer_size"]
        self.size = min(self.size + 1, self.params["buffer_size"])

        self.pushes += 1

        # one learning step per environment step (all agents have pushed)
        if self.pushes % self.n_agents == 0:
            self.learn()

    # ---------------------------------------------------------- learning
    def learn(self):
        batch_size = self.params["batch_size"]

        if self.size < max(batch_size, self.params["warmup_samples"]):
            return None

        indices = self.rng.integers(0, self.size, batch_size)

        states = self.states[indices]
        next_states = self.next_states[indices]
        actions = self.actions[indices]
        rewards = self.rewards[indices] * self.params["reward_scale"]

        rows = np.arange(batch_size)

        if self.params["mask_invalid"]:
            valid = self.next_valid[indices]

            target_next = np.where(valid, self.target.forward(next_states), -np.inf)

            if self.params["double"]:
                online_next = np.where(valid, self.online.forward(next_states), -np.inf)
                next_values = target_next[rows, online_next.argmax(axis=1)]
            else:
                next_values = target_next.max(axis=1)
        elif self.params["double"]:
            best_next = self.online.forward(next_states).argmax(axis=1)
            next_values = self.target.forward(next_states)[rows, best_next]
        else:
            next_values = self.target.forward(next_states).max(axis=1)

        # done is a time-limit truncation, so the future value is always kept
        targets = rewards + self.params["gamma"] * next_values

        q_values, activations = self.online.forward(states, keep_cache=True)
        predictions = q_values[rows, actions]

        errors = predictions - targets

        # Huber loss (delta = 1)
        absolute = np.abs(errors)
        loss = float(np.where(
            absolute <= 1.0, 0.5 * errors ** 2, absolute - 0.5
        ).mean())

        grad_output = np.zeros_like(q_values)
        grad_output[rows, actions] = np.clip(errors, -1.0, 1.0) / batch_size

        gradients = self.online.backward(activations, grad_output)

        norm = float(np.sqrt(sum(float((g ** 2).sum()) for g in gradients)))
        clip = self.params["gradient_clip"]

        if norm > clip:
            gradients = [g * (clip / norm) for g in gradients]

        self._adam_update(gradients)

        self.learn_steps += 1

        if self.learn_steps % self.params["target_update_steps"] == 0:
            self.target.copy_from(self.online)

        self._loss_sum += loss
        self._td_sum += float(absolute.mean())
        self._q_sum += float(q_values.max(axis=1).mean())
        self._learn_count += 1

        return loss

    def _adam_update(self, gradients, beta1=0.9, beta2=0.999, eps=1e-8):
        self.adam_step += 1

        learning_rate = self.params["learning_rate"]

        correction1 = 1 - beta1 ** self.adam_step
        correction2 = 1 - beta2 ** self.adam_step

        for parameter, gradient, m, v in zip(
            self.online.parameters(), gradients, self.m, self.v
        ):
            m *= beta1
            m += (1 - beta1) * gradient
            v *= beta2
            v += (1 - beta2) * gradient ** 2

            parameter -= (
                learning_rate * (m / correction1)
                / (np.sqrt(v / correction2) + eps)
            )

    # ---------------------------------------------------------- statistics
    def episode_statistics(self):
        """Statistics of the finished episode (shared by all agents)."""
        if self._stats_calls == 0:
            count = max(1, self._learn_count)

            self._stats_snapshot = {
                "loss": self._loss_sum / count,
                "mean_abs_td_error": self._td_sum / count,
                "mean_max_q": self._q_sum / count,
                "learn_steps": self.learn_steps,
                "buffer_size": self.size
            }

            self._loss_sum = 0.0
            self._td_sum = 0.0
            self._q_sum = 0.0
            self._learn_count = 0

        self._stats_calls = (self._stats_calls + 1) % self.n_agents

        return self._stats_snapshot

    def predict(self, normalized_states):
        return self.online.forward(np.asarray(normalized_states, dtype=np.float32))


class DQNAgent(BaseAgent): # Implementation of the second RL algorithm 
    """DQN agent controlling one intersection."""

    feature_names = STATE_FEATURES

    def __init__(self, core=None, params=None, epsilon_decay=0.995, seed=None):
        super().__init__()

        self.core = core if core is not None else DQNCore(params, seed=seed)
        self.params = self.core.params

        self.epsilon_start = self.params["epsilon_start"]
        self.epsilon_min = self.params["epsilon_min"]
        self.epsilon = self.epsilon_start
        self.epsilon_decay = epsilon_decay

        if not 0 < epsilon_decay <= 1:
            raise ValueError("epsilon_decay must be in (0, 1]")

        self.rng = np.random.default_rng(seed)
        self.scales = np.asarray(DQN_STATE_SCALES, dtype=np.float32)
        self.episodes_trained = 0

    # ----------------------------------------------------------- helpers
    def normalize(self, observations):
        return np.asarray(observations, dtype=np.float32) / self.scales

    def predict_q(self, raw_observations):
        """Q-values for raw (unnormalised) observations.

        Accepts one observation or an array of shape (n, 8) and returns an
        array of shape (n, 3). Useful for explainability (SHAP, LIME, ...).
        """
        raw = np.atleast_2d(np.asarray(raw_observations, dtype=np.float32))

        return self.core.predict(self.normalize(raw))

    def get_q_values(self, observation):
        self.validate_observation(observation)

        return self.predict_q(observation)[0]

    # ------------------------------------------------------------ acting
    def _select_action(self, observation): # Defining agents' roles and responsibilities 
        if self.params["mask_invalid"]:
            valid = valid_action_mask(observation)

            if self.training and self.rng.random() < self.epsilon:
                return int(self.rng.choice(np.flatnonzero(valid)))

            q_values = self.core.predict(self.normalize(observation)[None, :])[0]

            return int(np.where(valid, q_values, -np.inf).argmax())

        if self.training and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.action_dim))

        return int(self.core.predict(self.normalize(observation)[None, :])[0].argmax())

    # ---------------------------------------------------------- learning
    def update(self, state, action, reward, next_state, done):
        if not self.training:
            return None

        next_valid = (
            valid_action_mask(next_state) if self.params["mask_invalid"] else None
        )

        self.core.push(
            self.normalize(state), action, reward, self.normalize(next_state), next_valid
        )

        return None

    def end_episode(self):
        self.episodes_trained += 1
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        return {**self.core.episode_statistics(), "epsilon": self.epsilon}

    def reset(self):
        pass

    # ------------------------------------------------------- persistence
    def parameter_count(self):
        return self.core.online.parameter_count()


def save_dqn_agents(agents, path_prefix):
    """Saves the agents. Shared agents are stored once in ``_shared.npz``."""
    first = next(iter(agents.values()))
    shared = all(agent.core is first.core for agent in agents.values())

    def write(path, core):
        arrays = {
            f"p{index}": parameter
            for index, parameter in enumerate(core.online.parameters())
        }

        np.savez(
            path,
            hyperparameters=json.dumps(
                {**core.params, "hidden_sizes": list(core.params["hidden_sizes"])}
            ),
            **arrays
        )

    if shared:
        write(f"{path_prefix}_shared.npz", first.core)
    else:
        for intersection_id, agent in agents.items():
            write(f"{path_prefix}_{intersection_id}.npz", agent.core)


def _load_core(path):
    data = np.load(path, allow_pickle=False)

    params = json.loads(str(data["hyperparameters"]))
    params["hidden_sizes"] = tuple(params["hidden_sizes"])

    core = DQNCore(params, seed=0)

    for index, parameter in enumerate(core.online.parameters()):
        parameter[...] = data[f"p{index}"]

    core.target.copy_from(core.online)

    return core


def load_dqn_agents(path_prefix, intersection_ids):
    """Loads evaluation-mode agents saved by ``save_dqn_agents``."""
    import os

    shared_path = f"{path_prefix}_shared.npz"

    agents = {}

    if os.path.exists(shared_path):
        core = _load_core(shared_path)
        core.n_agents = len(intersection_ids)

        for intersection_id in intersection_ids:
            agents[intersection_id] = DQNAgent(core=core, seed=0)
    else:
        for intersection_id in intersection_ids:
            core = _load_core(f"{path_prefix}_{intersection_id}.npz")
            agents[intersection_id] = DQNAgent(core=core, seed=0)

    for agent in agents.values():
        agent.set_training(False)

    return agents
