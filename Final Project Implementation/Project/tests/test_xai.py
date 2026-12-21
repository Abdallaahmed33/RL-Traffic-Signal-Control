import unittest

import numpy as np

from config import (
    STATE_FEATURES,
    ACTION_KEEP,
    ACTION_SWITCH,
    ACTION_EXTEND,
    DQN_STATE_SCALES
)
from agents.dqn_agent import DQNAgent
from agents.q_learning_agent import QLearningAgent
from xai.models import PolicyModel, effective_actions, valid_actions
from xai.shap_explainer import ShapExplainer
from xai.counterfactual import (
    find_counterfactual,
    describe_counterfactual,
    plausible
)
from xai.global_methods import permutation_importance, surrogate_rules
from xai.narrative import explain_decision

INDEX = {name: index for index, name in enumerate(STATE_FEATURES)}


def state(qns=0, qew=0, wns=0.0, wew=0.0, phase=0, yellow=0, green=12, pressure=0.0):
    return np.array([qns, qew, wns, wew, phase, yellow, green, pressure], dtype=float)


class RuleAgent:
    """Deterministic agent: switch when the east-west queue is 4 or more."""

    def predict_q(self, observations):
        observations = np.atleast_2d(np.asarray(observations, dtype=float))

        queue_ew = observations[:, INDEX["queue_east_west"]]

        return np.column_stack([
            np.zeros(len(observations)),
            0.5 * queue_ew - 1.5,
            np.full(len(observations), 0.2)
        ])


class LinearAgent:
    def __init__(self):
        self.weights = np.random.default_rng(0).normal(size=(8, 3))

    def predict_q(self, observations):
        return np.atleast_2d(np.asarray(observations, dtype=float)) @ self.weights


class TestEffectiveActions(unittest.TestCase):
    def test_switch_before_minimum_green_is_ignored(self):
        actions = effective_actions([ACTION_SWITCH, ACTION_SWITCH], [state(green=5), state(green=12)])

        self.assertEqual(list(actions), [ACTION_KEEP, ACTION_SWITCH])

    def test_everything_is_ignored_during_yellow(self):
        actions = effective_actions([ACTION_EXTEND], [state(yellow=1)])

        self.assertEqual(list(actions), [ACTION_KEEP])

    def test_valid_actions(self):
        self.assertEqual(valid_actions(state(yellow=1)), [ACTION_KEEP])
        self.assertEqual(valid_actions(state(green=5)), [ACTION_KEEP, ACTION_EXTEND])
        self.assertEqual(len(valid_actions(state(green=15))), 3)


class TestPolicyModel(unittest.TestCase):
    def test_dqn_model(self):
        model = PolicyModel(DQNAgent(seed=0), "DQN")
        observations = np.array([state(), state(qns=5)])

        self.assertEqual(model.q_values(observations).shape, (2, 3))
        self.assertEqual(model.act(observations).shape, (2,))

    def test_q_learning_model_matches_agent(self):
        agent = QLearningAgent(use_waiting=False, seed=0)
        agent.q_table[:] = np.random.default_rng(0).normal(size=agent.q_table.shape)
        agent.set_training(False)

        model = PolicyModel(agent, "Q-Learning")

        for observation in (state(qns=3), state(qew=9, green=20)):
            self.assertEqual(
                int(model.act(observation)[0]),
                agent.select_action(tuple(observation))
            )

    def test_confidence_and_calibration(self):
        model = PolicyModel(RuleAgent(), "rule")
        sample = np.array([state(qew=value) for value in range(10)])

        self.assertGreater(model.calibrate(sample), 0)
        self.assertGreater(model.confidence(state(qew=12)), model.confidence(state(qew=4)))
        self.assertEqual(model.confidence(state(yellow=1)), float("inf"))


class TestShap(unittest.TestCase):
    def test_exact_values_for_a_linear_model(self):
        agent = LinearAgent()
        model = PolicyModel(agent, "linear")

        background = np.random.default_rng(1).uniform(0, 10, size=(30, 8))
        x = np.random.default_rng(2).uniform(0, 10, size=(1, 8))

        explainer = ShapExplainer(model, background)
        values = explainer.shap_values(x)[0]

        expected = agent.weights * (x[0] - background.mean(axis=0))[:, None]

        self.assertTrue(np.allclose(values, expected, atol=1e-6))

    def test_efficiency(self):
        model = PolicyModel(DQNAgent(seed=3), "DQN")
        background = np.random.default_rng(0).uniform(0, 10, size=(25, 8))
        explainer = ShapExplainer(model, background)

        samples = np.random.default_rng(5).uniform(0, 10, size=(4, 8))

        self.assertLess(explainer.efficiency_error(samples), 1e-4)

    def test_explain_returns_margin_of_chosen_action(self):
        model = PolicyModel(RuleAgent(), "rule")
        sample = np.array([state(qew=value) for value in range(12)])
        model.calibrate(sample)

        explainer = ShapExplainer(model, sample)
        explanation = explainer.explain(state(qew=9))

        self.assertEqual(explanation["chosen"], ACTION_SWITCH)
        self.assertEqual(len(explanation["margin_shap"]), 8)

        # only the east-west queue matters for this agent
        self.assertEqual(int(np.argmax(np.abs(explanation["margin_shap"]))), INDEX["queue_east_west"])
        self.assertAlmostEqual(
            float(np.abs(explanation["margin_shap"]).sum()),
            float(abs(explanation["margin_shap"][INDEX["queue_east_west"]])),
            places=6
        )

    def test_unused_features_get_zero_shap(self):
        model = PolicyModel(RuleAgent(), "rule")
        background = np.random.default_rng(0).uniform(0, 10, size=(20, 8))
        explainer = ShapExplainer(model, background)

        values = explainer.shap_values(state(qew=7))[0]

        for name in STATE_FEATURES:
            if name != "queue_east_west":
                self.assertTrue(np.allclose(values[INDEX[name]], 0.0, atol=1e-8))


class TestCounterfactual(unittest.TestCase):
    def setUp(self):
        self.model = PolicyModel(RuleAgent(), "rule")

    def test_finds_the_minimal_change(self):
        result = find_counterfactual(self.model, state(qew=1))

        self.assertIsNotNone(result)
        self.assertEqual(result["n_features"], 1)

        self.assertIn("queue_east_west", result["features"])
        self.assertGreaterEqual(result["changes"]["queue_east_west"][1], 4)
        self.assertNotEqual(
            int(self.model.act_effective(result["counterfactual"])[0]),
            result["original_action"]
        )

    def test_counterfactual_changes_the_effective_action(self):
        for queue in (0, 2, 6, 9):
            observation = state(qew=queue)
            result = find_counterfactual(self.model, observation)

            self.assertIsNotNone(result)

            self.assertNotEqual(
                int(self.model.act_effective(result["counterfactual"])[0]),
                int(self.model.act_effective(observation)[0])
            )

    def test_target_action(self):
        result = find_counterfactual(self.model, state(qew=1), target_action=ACTION_SWITCH)

        self.assertEqual(
            int(self.model.act_effective(result["counterfactual"])[0]), ACTION_SWITCH
        )

    def test_phase_and_yellow_are_never_changed(self):
        result = find_counterfactual(self.model, state(qew=1, phase=1))

        self.assertEqual(result["counterfactual"][INDEX["current_phase"]], 1)
        self.assertEqual(result["counterfactual"][INDEX["is_yellow"]], 0)

    def test_plausibility_rule(self):
        candidates = np.array([
            state(qns=0, wns=5.0),
            state(qns=3, wns=5.0),
            state(qew=0, wew=2.0),
            state(qew=0, wew=0.0)
        ])

        self.assertEqual(list(plausible(candidates)), [False, True, False, True])

    def test_description(self):
        text = describe_counterfactual(find_counterfactual(self.model, state(qew=1)))

        self.assertIn("queue EW", text)
        self.assertIn("instead of", text)
        self.assertIn("No small change", describe_counterfactual(None))


class TestGlobalMethods(unittest.TestCase):
    def setUp(self):
        self.model = PolicyModel(RuleAgent(), "rule")
        rng = np.random.default_rng(0)

        self.states = np.column_stack([
            rng.integers(0, 10, 400), rng.integers(0, 10, 400),
            rng.uniform(0, 20, 400), rng.uniform(0, 20, 400),
            rng.integers(0, 2, 400), np.zeros(400),
            rng.integers(10, 30, 400), rng.uniform(0, 8, 400)
        ])

    def test_permutation_importance(self):
        importance = permutation_importance(self.model, self.states, repeats=4)

        self.assertGreater(importance["queue_east_west"], 0.1)

        for name in STATE_FEATURES:
            if name != "queue_east_west":
                self.assertEqual(importance[name], 0.0)

    def test_surrogate_rules_reproduce_the_agent(self):
        result = surrogate_rules(self.model, self.states, max_depth=2)

        self.assertGreater(result["fidelity"], 0.95)
        self.assertIn("queue_east_west", result["rules"])


class TestNarrative(unittest.TestCase):
    def test_explain_decision_text(self):
        model = PolicyModel(RuleAgent(), "rule")
        sample = np.array([state(qew=value) for value in range(12)])
        model.calibrate(sample)

        explanation = explain_decision(ShapExplainer(model, sample), state(qew=9))

        self.assertIn("Decision: 'switch'", explanation["text"])
        self.assertIn("queue EW", explanation["text"])
        self.assertIn("Counterfactual", explanation["text"])
        self.assertIsNotNone(explanation["counterfactual"])

    def test_explanation_without_counterfactual(self):
        model = PolicyModel(RuleAgent(), "rule")
        sample = np.array([state(qew=value) for value in range(12)])

        explanation = explain_decision(
            ShapExplainer(model, sample), state(qew=9), with_counterfactual=False
        )

        self.assertNotIn("Counterfactual", explanation["text"])


if __name__ == "__main__":
    unittest.main()
