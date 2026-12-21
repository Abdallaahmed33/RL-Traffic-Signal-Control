from collections.abc import Mapping
from operator import index

from config import (
    INTERSECTION_IDS,
    MIN_GREEN_TIME_SECONDS,
    MAX_GREEN_TIME_SECONDS,
    FIXED_GREEN_TIME_SECONDS,
    SIMULATION_STEP_SECONDS,
    YELLOW_TIME_SECONDS,
    ACTION_KEEP
)

from agents.base_agent import BaseAgent


class FixedTimeAgent(BaseAgent):
    def __init__(self, green_time=FIXED_GREEN_TIME_SECONDS):
        super().__init__()

        if SIMULATION_STEP_SECONDS <= 0:
            raise ValueError("Simulation step must be positive")

        if isinstance(green_time, bool):
            raise TypeError("Green time must be an integer")

        try:
            green_time = index(green_time)
        except TypeError as error:
            raise TypeError("Green time must be an integer") from error

        if green_time < MIN_GREEN_TIME_SECONDS:
            raise ValueError(
                f"Green time must be at least {MIN_GREEN_TIME_SECONDS} seconds"
            )

        if green_time > MAX_GREEN_TIME_SECONDS:
            raise ValueError(
                f"Green time cannot exceed {MAX_GREEN_TIME_SECONDS} seconds"
            )

        if green_time % SIMULATION_STEP_SECONDS != 0:
            raise ValueError(
                "Green time must be divisible by simulation step"
            )

        self.green_time = green_time

    def _select_action(self, observation):
        return ACTION_KEEP

    def get_actions(self, env):
        intersections = getattr(env, "intersections", None)

        if not isinstance(intersections, Mapping):
            raise TypeError("Invalid traffic environment")

        expected_ids = set(INTERSECTION_IDS)

        if set(intersections.keys()) != expected_ids:
            raise ValueError(
                "Environment intersections do not match configuration"
            )

        get_observations = getattr(env, "get_observations", None)

        if not callable(get_observations):
            raise TypeError("Environment must provide get_observations()")

        observations = get_observations()

        if not isinstance(observations, Mapping):
            raise TypeError("Environment observations must be a mapping")

        if set(observations.keys()) != expected_ids:
            raise ValueError("Environment observations do not match intersections")

        actions = {}

        for intersection_id in INTERSECTION_IDS:
            intersection = intersections[intersection_id]

            if not intersection.is_yellow:
                intersection.green_time_limit = self.green_time

            actions[intersection_id] = self.select_action(
                observations[intersection_id]
            )

        return actions

    def get_configuration(self):
        return {
            "controller": "Fixed-Time",
            "green_time_seconds": self.green_time,
            "yellow_time_seconds": YELLOW_TIME_SECONDS,
            "intersection_count": len(INTERSECTION_IDS),
            "state_dim": self.state_dim,
            "action_dim": self.action_dim
        }