from agents.base_agent import BaseAgent

from config import (
    STATE_FEATURES,
    MIN_GREEN_TIME_SECONDS,
    ACTION_KEEP,
    ACTION_SWITCH,
    ACTION_EXTEND
)


class LongestQueueAgent(BaseAgent):
    """Rule-based adaptive baseline.

    Switches to the other direction when its queue is longer than the queue
    of the current green direction by more than ``margin`` vehicles (after the
    minimum green time). Otherwise it extends the current green.
    """

    def __init__(self, margin=1):
        super().__init__()

        if margin < 0:
            raise ValueError("Margin cannot be negative")

        self.margin = margin

    def _select_action(self, observation):
        state = dict(zip(STATE_FEATURES, observation))

        if state["is_yellow"]:
            return ACTION_KEEP

        if state["current_phase"] == 0:
            active_queue = state["queue_north_south"]
            other_queue = state["queue_east_west"]
        else:
            active_queue = state["queue_east_west"]
            other_queue = state["queue_north_south"]

        if (
            state["green_elapsed"] >= MIN_GREEN_TIME_SECONDS
            and other_queue > active_queue + self.margin
        ):
            return ACTION_SWITCH

        return ACTION_EXTEND
