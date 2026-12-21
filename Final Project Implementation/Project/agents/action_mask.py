"""Valid-action mask: the actions that make a difference in a state.

The environment ignores every action during a yellow light and a switch
before the minimum green time, so these actions are invalid in those states.
"""
import numpy as np

from config import (
    STATE_FEATURES,
    ACTION_DIM,
    ACTION_KEEP,
    ACTION_SWITCH,
    MIN_GREEN_TIME_SECONDS
)

YELLOW_INDEX = STATE_FEATURES.index("is_yellow")
GREEN_INDEX = STATE_FEATURES.index("green_elapsed")


def valid_action_mask(observation):
    """Boolean array with one entry per action (True = valid)."""
    mask = np.ones(ACTION_DIM, dtype=bool)

    if observation[YELLOW_INDEX] == 1:
        mask[:] = False
        mask[ACTION_KEEP] = True
    elif observation[GREEN_INDEX] < MIN_GREEN_TIME_SECONDS:
        mask[ACTION_SWITCH] = False

    return mask
