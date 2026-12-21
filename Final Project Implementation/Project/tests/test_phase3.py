import os
import tempfile
import unittest

import numpy as np

from config import (
    ACTION_KEEP,
    ACTION_SWITCH,
    ACTION_EXTEND,
    ALL_TRAFFIC_LEVELS,
    TRAFFIC_LEVELS,
    GENERALIZATION_ARRIVAL_PROBABILITIES,
    INTERSECTION_IDS
)
from agents.action_mask import valid_action_mask
from agents.q_learning_agent import QLearningAgent
from agents.dqn_agent import DQNAgent, DQNCore, save_dqn_agents, load_dqn_agents
from agents.rule_based_agent import LongestQueueAgent
from environment.traffic_env import TrafficSignalEnv
from environment.scenarios import ShiftingTrafficEnv
from environment.traffic_generator import TrafficGenerator
from training.episode_runner import run_episode, build_agents
from training.mixed_trainer import train_mixed
from training.dqn_trainer import build_dqn_agents, train_dqn
from training.q_learning_trainer import train_q_learning
from evaluation.evaluate import evaluate_environment, summarize


def obs(queue_ns=0, queue_ew=0, phase=0, yellow=0, green=12):
    return (queue_ns, queue_ew, 0.0, 0.0, phase, yellow, green, 0.0)


class TestActionMask(unittest.TestCase):
    def test_masks(self):
        self.assertEqual(list(valid_action_mask(obs(green=5))), [True, False, True])
        self.assertEqual(list(valid_action_mask(obs(green=10))), [True, True, True])
        self.assertEqual(list(valid_action_mask(obs(yellow=1))), [True, False, False])


class TestMaskedQLearning(unittest.TestCase):
    def test_never_chooses_an_invalid_action(self):
        agent = QLearningAgent(use_waiting=False, mask_invalid=True, epsilon_start=1.0, seed=0)
        agent.q_table[:, ACTION_SWITCH] = 100.0

        for _ in range(200):
            self.assertNotEqual(agent.select_action(obs(green=3)), ACTION_SWITCH)

        agent.set_training(False)

        self.assertNotEqual(agent.select_action(obs(green=3)), ACTION_SWITCH)
        self.assertEqual(agent.select_action(obs(green=15)), ACTION_SWITCH)

    def test_target_uses_only_valid_next_actions(self):
        agent = QLearningAgent(alpha=1.0, gamma=1.0, use_waiting=False, mask_invalid=True, seed=0)
        next_state = obs(queue_ns=9, green=3)

        next_index = agent.discretizer.encode(next_state)
        agent.q_table[next_index, ACTION_SWITCH] = 50.0
        agent.q_table[next_index, ACTION_EXTEND] = 2.0

        agent.update(obs(), ACTION_KEEP, 1.0, next_state, False)

        # the invalid 'switch' (50) must be ignored: 1 + 2 = 3
        self.assertAlmostEqual(agent.q_table[agent.discretizer.encode(obs()), ACTION_KEEP], 3.0)

    def test_unmasked_agent_is_unchanged(self):
        agent = QLearningAgent(alpha=1.0, gamma=1.0, use_waiting=False, seed=0)
        next_state = obs(queue_ns=9, green=3)

        agent.q_table[agent.discretizer.encode(next_state), ACTION_SWITCH] = 50.0
        agent.update(obs(), ACTION_KEEP, 1.0, next_state, False)

        self.assertAlmostEqual(agent.q_table[agent.discretizer.encode(obs()), ACTION_KEEP], 51.0)

    def test_hyperparameters_are_saved(self):
        agent = QLearningAgent(use_waiting=False, mask_invalid=True, seed=0)

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "a.npz")
            agent.save(path)
            loaded = QLearningAgent.load(path)

        self.assertTrue(loaded.mask_invalid)

    def test_masked_training_removes_ignored_decisions(self):
        result = train_q_learning(
            "medium", 30, {"use_waiting": False, "mask_invalid": True},
            run_seed=1, eval_every=30, eval_seeds=(2000,)
        )

        env = TrafficSignalEnv("medium", seed=1)
        env.reset(seed=2000)
        states, _ = env.reset(seed=2000)

        for _ in range(40):
            actions = {i: result["agents"][i].select_action(states[i]) for i in INTERSECTION_IDS}
            states, _, _, _, info = env.step(actions)

            for i in INTERSECTION_IDS:
                if states[i][5] == 0:
                    self.assertTrue(info["actions_applied"][i] or actions[i] != ACTION_SWITCH)


class TestMaskedDQN(unittest.TestCase):
    def test_never_chooses_an_invalid_action(self):
        agent = DQNAgent(params={"mask_invalid": True}, seed=0)

        for _ in range(100):
            self.assertNotEqual(agent.select_action(obs(green=2)), ACTION_SWITCH)

        agent.set_training(False)
        agent.core.online.biases[-1][:] = np.array([0.0, 100.0, 0.0], dtype=np.float32)

        self.assertNotEqual(agent.select_action(obs(green=2)), ACTION_SWITCH)
        self.assertEqual(agent.select_action(obs(green=15)), ACTION_SWITCH)

    def test_mask_is_stored_and_used_in_the_target(self):
        core = DQNCore(
            {"mask_invalid": True, "warmup_samples": 10, "batch_size": 8, "buffer_size": 50,
             "gamma": 1.0, "reward_scale": 1.0}, seed=0, n_agents=1
        )

        for _ in range(30):
            core.push(np.zeros(8), 0, 0.0, np.zeros(8), np.array([True, False, True]))

        self.assertFalse(core.next_valid[0, ACTION_SWITCH])
        self.assertGreater(core.learn_steps, 0)

    def test_masked_training_runs_and_is_saved_with_the_flag(self):
        result = train_dqn("low", 4, {"mask_invalid": True}, run_seed=1, eval_every=4, eval_seeds=(2000,))

        with tempfile.TemporaryDirectory() as directory:
            prefix = os.path.join(directory, "m")
            save_dqn_agents(result["agents"], prefix)
            loaded = load_dqn_agents(prefix, INTERSECTION_IDS)

        self.assertTrue(loaded["I1"].params["mask_invalid"])

    def test_double_dqn_option(self):
        result = train_dqn("low", 4, {"double": True}, run_seed=1, eval_every=4, eval_seeds=(2000,))

        self.assertEqual(len(result["history"]), 4)


class TestScenarios(unittest.TestCase):
    def test_generalization_levels_are_valid_but_not_training_levels(self):
        for level in GENERALIZATION_ARRIVAL_PROBABILITIES:
            self.assertIn(level, ALL_TRAFFIC_LEVELS)
            self.assertNotIn(level, TRAFFIC_LEVELS)

            TrafficSignalEnv(level, seed=1)
            TrafficGenerator(traffic_level=level, seed=1)

        with self.assertRaises(ValueError):
            TrafficSignalEnv("extreme")

    def test_traffic_increases_with_the_level(self):
        agents = build_agents(LongestQueueAgent)

        generated = [
            run_episode(TrafficSignalEnv(level, seed=3), agents, seed=3)["network_metrics"]["total_vehicles_generated"]
            for level in ("light_mid", "mid_heavy", "overload")
        ]

        self.assertEqual(generated, sorted(generated))

    def test_shifting_traffic_is_between_both_levels(self):
        agents = build_agents(LongestQueueAgent)

        def generated(env):
            return run_episode(env, agents, seed=4)["network_metrics"]["total_vehicles_generated"]

        low = generated(TrafficSignalEnv("low", seed=4))
        high = generated(TrafficSignalEnv("high", seed=4))
        shifting = generated(ShiftingTrafficEnv("low", "high", seed=4))

        self.assertGreater(shifting, low)
        self.assertLess(shifting, high)

    def test_shifting_env_resets_to_the_first_level(self):
        env = ShiftingTrafficEnv("low", "high", seed=1)
        agents = build_agents(LongestQueueAgent)

        first = run_episode(env, agents, seed=7)["network_metrics"]["total_vehicles_generated"]
        second = run_episode(env, agents, seed=7)["network_metrics"]["total_vehicles_generated"]

        self.assertEqual(first, second)

    def test_invalid_shifting_arguments(self):
        with self.assertRaises(ValueError):
            ShiftingTrafficEnv("low", "extreme")

        with self.assertRaises(ValueError):
            ShiftingTrafficEnv("low", "high", shift_time=0)

    def test_evaluate_environment(self):
        rows = evaluate_environment(
            lambda seed: ShiftingTrafficEnv("low", "high", seed=seed),
            lambda: build_agents(LongestQueueAgent),
            (1, 2)
        )

        self.assertEqual(len(rows), 2)
        self.assertIn("reward", summarize(rows))


class TestMixedTraining(unittest.TestCase):
    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            train_mixed("sarsa", 3)

        with self.assertRaises(ValueError):
            train_mixed("q", 0)

    def test_mixed_q_cycles_through_the_levels(self):
        result = train_mixed("q", 6, {"use_waiting": False}, eval_every=3, eval_seeds=(2000,))

        self.assertEqual([h["level"] for h in result["history"]], list(TRAFFIC_LEVELS) * 2)
        self.assertEqual([c[0] for c in result["checkpoints"]], [0, 3, 6])

    def test_mixed_dqn_runs(self):
        result = train_mixed("dqn", 4, eval_every=4, eval_seeds=(2000,))

        self.assertEqual(len(result["history"]), 4)
        self.assertEqual(set(result["agents"]), set(INTERSECTION_IDS))


if __name__ == "__main__":
    unittest.main()
