from abc import ABC, abstractmethod
from collections.abc import Mapping
from operator import index

from config import STATE_DIM, ACTION_DIM


class BaseAgent(ABC):
    def __init__(self):
        self.state_dim = STATE_DIM
        self.action_dim = ACTION_DIM
        self.training = True

    def validate_observation(self, observation):
        if observation is None:
            raise ValueError("Observation cannot be None")

        if isinstance(observation, (str, bytes, bytearray, Mapping)):
            raise TypeError("Observation must be a sequence of features")

        try:
            observation_length = len(observation)
        except TypeError as error:
            raise TypeError(
                "Observation must be a sequence of features"
            ) from error

        if observation_length != self.state_dim:
            raise ValueError(
                f"Expected {self.state_dim} state features, "
                f"received {observation_length}"
            )

    def validate_action(self, action):
        if isinstance(action, bool):
            raise ValueError("Action cannot be a boolean")

        try:
            action = index(action)
        except TypeError as error:
            raise TypeError("Action must be an integer") from error

        if not 0 <= action < self.action_dim:
            raise ValueError(
                f"Action must be between 0 and {self.action_dim - 1}"
            )

        return action

    def select_action(self, observation):
        self.validate_observation(observation)

        action = self._select_action(observation)

        return self.validate_action(action)

    @abstractmethod
    def _select_action(self, observation):
        pass

    def set_training(self, mode=True):
        """Switch between training (exploration/learning) and evaluation mode.

        Learning agents should disable exploration (epsilon) and learning
        updates when ``self.training`` is False.
        """
        self.training = bool(mode)

    def update(self, state, action, reward, next_state, done):
        """Called after every environment step by ``run_episode``.

        Note: ``done`` is True on the last step of an episode because the
        episode is cut by the time limit (truncation), not because a terminal
        state was reached. Learning agents should NOT zero the bootstrapped
        future value on that step.
        """
        return None

    def reset(self):
        pass