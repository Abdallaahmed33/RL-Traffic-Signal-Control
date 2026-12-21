"""Counterfactual explanations.

For a decision, find the smallest change of the state that makes the agent
choose a different action ("if the east-west queue had been 9 instead of 1,
the agent would have switched"). The search is exhaustive over a grid for one
feature and then for pairs of features, so the result is the closest
counterfactual on that grid.

Only features that describe the traffic can change (queues, waiting times,
green time elapsed, neighbour pressure). The phase and the yellow flag are kept
fixed, and a direction without vehicles must have a waiting time of zero.
"""
from itertools import combinations, product

import numpy as np

from config import STATE_FEATURES, MAX_GREEN_TIME_SECONDS
from xai.models import FEATURE_SCALES, SHORT_LABELS, action_name

INDEX = {name: index for index, name in enumerate(STATE_FEATURES)}

MUTABLE = (
    "queue_north_south",
    "queue_east_west",
    "waiting_north_south",
    "waiting_east_west",
    "green_elapsed",
    "neighbor_queue_pressure"
)

# (maximum value, step) used for the search with one feature and with two.
GRIDS_SINGLE = {
    "queue_north_south": (30, 1),
    "queue_east_west": (30, 1),
    "waiting_north_south": (60, 1),
    "waiting_east_west": (60, 1),
    "green_elapsed": (MAX_GREEN_TIME_SECONDS, 1),
    "neighbor_queue_pressure": (30, 0.5)
}

GRIDS_PAIR = {
    "queue_north_south": (25, 1),
    "queue_east_west": (25, 1),
    "waiting_north_south": (60, 3),
    "waiting_east_west": (60, 3),
    "green_elapsed": (MAX_GREEN_TIME_SECONDS, 2),
    "neighbor_queue_pressure": (25, 1)
}


def plausible(candidates):
    """A direction without vehicles cannot have waiting vehicles."""
    no_queue_ns = candidates[:, INDEX["queue_north_south"]] == 0
    no_queue_ew = candidates[:, INDEX["queue_east_west"]] == 0

    bad_ns = no_queue_ns & (candidates[:, INDEX["waiting_north_south"]] > 0)
    bad_ew = no_queue_ew & (candidates[:, INDEX["waiting_east_west"]] > 0)

    return ~(bad_ns | bad_ew)


def _values(feature, grids):
    maximum, step = grids[feature]

    return np.arange(0, maximum + step / 2, step)


def find_counterfactual(model, observation, target_action=None, max_features=2): # Implementation of at least two XAI methods
    """Closest state with a different (or the requested) effective action.

    Returns None when no counterfactual exists on the grid.
    """
    observation = np.asarray(observation, dtype=float)
    original = int(model.act_effective(observation)[0])

    for n_features in range(1, max_features + 1):
        grids = GRIDS_SINGLE if n_features == 1 else GRIDS_PAIR

        best = None

        for combo in combinations(MUTABLE, n_features):
            axes = [_values(feature, grids) for feature in combo]

            grid = np.array(list(product(*axes)), dtype=float)

            candidates = np.tile(observation, (len(grid), 1))

            for column, feature in enumerate(combo):
                candidates[:, INDEX[feature]] = grid[:, column]

            # candidates must really change every selected feature
            changed = np.ones(len(grid), dtype=bool)

            for column, feature in enumerate(combo):
                changed &= grid[:, column] != observation[INDEX[feature]]

            keep = changed & plausible(candidates)

            if not keep.any():
                continue

            candidates = candidates[keep]
            actions = model.act_effective(candidates)

            if target_action is None:
                valid = actions != original
            else:
                valid = actions == target_action

            if not valid.any():
                continue

            candidates = candidates[valid]
            actions = actions[valid]

            distance = sum(
                np.abs(candidates[:, INDEX[feature]] - observation[INDEX[feature]])
                / FEATURE_SCALES[feature]
                for feature in combo
            )

            index = int(distance.argmin())

            if best is None or distance[index] < best["distance"]:
                best = {
                    "n_features": n_features,
                    "features": list(combo),
                    "changes": {
                        feature: (
                            float(observation[INDEX[feature]]),
                            float(candidates[index, INDEX[feature]])
                        )
                        for feature in combo
                    },
                    "distance": float(distance[index]),
                    "original_action": original,
                    "new_action": int(actions[index]),
                    "counterfactual": candidates[index]
                }

        if best is not None:
            return best

    return None


def describe_counterfactual(result):
    """One sentence describing a counterfactual."""
    if result is None:
        return "No small change of the traffic state would make the agent change its decision."

    parts = []

    for feature, (old, new) in result["changes"].items():
        parts.append(f"{SHORT_LABELS[feature]} were {new:g} instead of {old:g}")

    return (
        "If " + " and ".join(parts)
        + f", the agent would choose '{action_name(result['new_action'])}' "
        f"instead of '{action_name(result['original_action'])}'."
    )
