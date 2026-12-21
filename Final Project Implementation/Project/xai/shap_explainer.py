"""SHAP explanations of the agents' decisions.

Kernel SHAP explains the Q-value of every action as a sum of contributions of
the 8 state features. With 8 features the 2^8 coalitions can all be evaluated,
so the SHAP values are exact (given the background data).

A decision is explained by the *margin* between the chosen action and the
runner-up action: ``SHAP(Q[chosen]) - SHAP(Q[runner_up])``. A positive value
means that the feature pushed the agent towards the chosen action.
"""
import numpy as np
import shap

from config import STATE_FEATURES
from xai.models import valid_actions

N_FEATURES = len(STATE_FEATURES)
EXACT_SAMPLES = 2 ** N_FEATURES - 2


class ShapExplainer: # Implementation of at least two XAI methods
    def __init__(self, model, background):
        background = np.asarray(background, dtype=float)

        self.model = model
        self.background = background
        self.explainer = shap.KernelExplainer(model.q_values, background)

        self.expected_value = np.asarray(self.explainer.expected_value, dtype=float)

    def shap_values(self, observations):
        """SHAP values with shape (n, features, actions)."""
        observations = np.atleast_2d(np.asarray(observations, dtype=float))

        values = self.explainer.shap_values(
            observations, nsamples=EXACT_SAMPLES + 2, silent=True
        )

        return np.asarray(values, dtype=float)

    def explain(self, observation):
        """Explain one decision.

        The decision is the action that really happens (an ignored action
        counts as ``keep``). It is compared with the best alternative among the
        actions that make a difference in this state.
        """
        observation = np.asarray(observation, dtype=float)

        q_values = self.model.q_values(observation)[0]
        chosen = int(self.model.act_effective(observation)[0])

        alternatives = [a for a in valid_actions(observation) if a != chosen]

        if alternatives:
            runner_up = max(alternatives, key=lambda a: q_values[a])
        else:
            runner_up = chosen

        values = self.shap_values(observation)[0]

        return {
            "observation": observation,
            "q_values": q_values,
            "chosen": chosen,
            "runner_up": runner_up,
            "confidence": self.model.confidence(observation),
            "shap_all": values,
            "margin_shap": values[:, chosen] - values[:, runner_up],
            "expected_value": self.expected_value
        }

    def efficiency_error(self, observations):
        """Largest gap between sum(SHAP) + base value and the prediction."""
        observations = np.atleast_2d(np.asarray(observations, dtype=float))

        values = self.shap_values(observations)
        predicted = self.model.q_values(observations)

        reconstructed = values.sum(axis=1) + self.expected_value

        return float(np.abs(reconstructed - predicted).max())
