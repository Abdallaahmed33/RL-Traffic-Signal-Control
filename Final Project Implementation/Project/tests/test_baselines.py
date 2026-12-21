import unittest

from config import (
    INTERSECTION_IDS,
    ACTION_KEEP,
    ACTION_SWITCH,
    ACTION_EXTEND,
    ACTION_DIM,
    QUEUE_THRESHOLDS,
    WAITING_TIME_THRESHOLDS
)
from environment.traffic_env import TrafficSignalEnv
from agents.base_agent import BaseAgent
from agents.fixed_time_agent import FixedTimeAgent
from agents.random_agent import RandomAgent
from agents.rule_based_agent import LongestQueueAgent
from training.episode_runner import run_episode, build_agents


def make_observation(
    queue_ns=0, queue_ew=0, phase=0, is_yellow=0, green_elapsed=0
):
    return (queue_ns, queue_ew, 0.0, 0.0, phase, is_yellow, green_elapsed, 0.0)


class TestRandomAgent(unittest.TestCase):
    def test_actions_are_valid(self):
        agent = RandomAgent(seed=1)
        observation = make_observation()

        for _ in range(200):
            self.assertIn(
                agent.select_action(observation), range(ACTION_DIM)
            )

    def test_same_seed_same_actions(self):
        first = RandomAgent(seed=5)
        second = RandomAgent(seed=5)
        observation = make_observation()

        self.assertEqual(
            [first.select_action(observation) for _ in range(30)],
            [second.select_action(observation) for _ in range(30)]
        )

    def test_reset_does_not_reseed(self):
        agent = RandomAgent(seed=5)
        observation = make_observation()

        before = [agent.select_action(observation) for _ in range(30)]
        agent.reset()
        after = [agent.select_action(observation) for _ in range(30)]

        self.assertNotEqual(before, after)


class TestLongestQueueAgent(unittest.TestCase):
    def setUp(self):
        self.agent = LongestQueueAgent(margin=1)

    def test_keep_during_yellow(self):
        observation = make_observation(
            queue_ns=0, queue_ew=20, is_yellow=1, green_elapsed=15
        )

        self.assertEqual(
            self.agent.select_action(observation), ACTION_KEEP
        )

    def test_switch_when_other_direction_is_longer(self):
        observation = make_observation(
            queue_ns=1, queue_ew=8, phase=0, green_elapsed=10
        )

        self.assertEqual(
            self.agent.select_action(observation), ACTION_SWITCH
        )

    def test_switch_uses_east_west_when_phase_is_east_west(self):
        observation = make_observation(
            queue_ns=8, queue_ew=1, phase=1, green_elapsed=12
        )

        self.assertEqual(
            self.agent.select_action(observation), ACTION_SWITCH
        )

    def test_extend_before_minimum_green(self):
        observation = make_observation(
            queue_ns=0, queue_ew=20, phase=0, green_elapsed=5
        )

        self.assertEqual(
            self.agent.select_action(observation), ACTION_EXTEND
        )

    def test_extend_when_current_direction_is_busier(self):
        observation = make_observation(
            queue_ns=6, queue_ew=2, phase=0, green_elapsed=20
        )

        self.assertEqual(
            self.agent.select_action(observation), ACTION_EXTEND
        )

    def test_invalid_margin(self):
        with self.assertRaises(ValueError):
            LongestQueueAgent(margin=-1)


class TestBuildAgentsAndRunner(unittest.TestCase):
    def test_build_agents_creates_one_agent_per_intersection(self):
        agents = build_agents(LongestQueueAgent)

        self.assertEqual(set(agents.keys()), set(INTERSECTION_IDS))
        self.assertEqual(
            len({id(agent) for agent in agents.values()}),
            len(INTERSECTION_IDS)
        )

    def test_build_agents_uses_different_seeds(self):
        agents = build_agents(RandomAgent, seed=3)
        observation = make_observation()

        sequences = [
            tuple(agent.select_action(observation) for _ in range(30))
            for agent in agents.values()
        ]

        self.assertGreater(len(set(sequences)), 1)

    def test_training_flag_default_and_setter(self):
        agent = LongestQueueAgent()

        self.assertTrue(agent.training)

        agent.set_training(False)

        self.assertFalse(agent.training)

    def test_run_episode_sets_training_mode(self):
        agents = build_agents(LongestQueueAgent)
        env = TrafficSignalEnv("low", seed=1)

        run_episode(env, agents, seed=1, training=False)

        self.assertTrue(all(not agent.training for agent in agents.values()))

        run_episode(env, agents, seed=1, training=True)

        self.assertTrue(all(agent.training for agent in agents.values()))

    def test_run_episode_leaves_training_untouched_by_default(self):
        agents = build_agents(LongestQueueAgent)
        agents["I1"].set_training(False)

        run_episode(TrafficSignalEnv("low", seed=1), agents, seed=1)

        self.assertFalse(agents["I1"].training)

    def test_rule_based_episode_is_reproducible(self):
        results = []

        for _ in range(2):
            env = TrafficSignalEnv("medium", seed=7)
            results.append(
                run_episode(
                    env, build_agents(LongestQueueAgent), seed=7
                )["episode_reward"]
            )

        self.assertEqual(results[0], results[1])

    def test_longest_queue_beats_fixed_time_in_medium_traffic(self):
        env = TrafficSignalEnv("medium", seed=11)

        fixed = run_episode(env, FixedTimeAgent(30), seed=11)
        adaptive = run_episode(
            env, build_agents(LongestQueueAgent), seed=11
        )

        self.assertLess(
            adaptive["network_metrics"]["episode_average_queue_length"],
            fixed["network_metrics"]["episode_average_queue_length"]
        )


class TestDiscretizationThresholds(unittest.TestCase):
    def test_thresholds_are_positive_and_increasing(self):
        for thresholds in (QUEUE_THRESHOLDS, WAITING_TIME_THRESHOLDS):
            self.assertEqual(len(thresholds), 2)
            self.assertGreater(thresholds[0], 0)
            self.assertLess(thresholds[0], thresholds[1])


if __name__ == "__main__":
    unittest.main()
