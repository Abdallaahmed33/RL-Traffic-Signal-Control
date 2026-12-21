"""Traffic scenarios that change during the episode (used to test generalisation)."""
from config import ALL_TRAFFIC_LEVELS, EPISODE_DURATION_SECONDS
from environment.traffic_env import TrafficSignalEnv


class ShiftingTrafficEnv(TrafficSignalEnv):
    """The traffic level changes once during the episode.

    Example: ``ShiftingTrafficEnv("low", "high")`` is a morning rush hour: the
    first half of the episode has low traffic and the second half high traffic.
    """

    def __init__(self, first_level, second_level, shift_time=EPISODE_DURATION_SECONDS // 2, seed=0):
        for level in (first_level, second_level):
            if level not in ALL_TRAFFIC_LEVELS:
                raise ValueError(f"Invalid traffic level: {level}")

        if not 0 < shift_time < EPISODE_DURATION_SECONDS:
            raise ValueError("shift_time must be inside the episode")

        self.first_level = first_level
        self.second_level = second_level
        self.shift_time = shift_time
        self._shifted = False

        super().__init__(traffic_level=first_level, seed=seed)

    def reset(self, seed=None, traffic_level=None):
        self._shifted = False

        # an episode always starts with the first level
        return super().reset(seed=seed, traffic_level=self.first_level)

    def step(self, actions):
        if not self._shifted and self.current_time >= self.shift_time:
            for generator in self.generators.values():
                generator.set_traffic_level(self.second_level)

            self._shifted = True

        return super().step(actions)
