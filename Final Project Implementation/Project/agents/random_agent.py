import random

from agents.base_agent import BaseAgent


class RandomAgent(BaseAgent):
    """Chooses a uniformly random action. Used as a sanity-check baseline."""

    def __init__(self, seed=None):
        super().__init__()

        self.random = random.Random(seed)

    def _select_action(self, observation):
        return self.random.randrange(self.action_dim)
