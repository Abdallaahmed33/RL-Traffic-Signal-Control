import os
import tempfile
import unittest

import numpy as np

from config import (
    ACTION_KEEP,
    ACTION_SWITCH,
    ACTION_EXTEND,
    ACTION_DIM,
    INTERSECTION_IDS
)
from agents.q_learning_agent import QLearningAgent, StateDiscretizer
from training.episode_runner import build_agents, run_episode
from training.q_learning_trainer import (
    train_q_learning,
    exponential_decay_rate,
    build_q_agents,
    save_agents,
    load_agents
)
from evaluation.convergence import (
    moving_average,
    analyze_checkpoints,
    analyze_stability
)
from evaluation.evaluate import (
    evaluate_controller,
    summarize,
    rollout_with_trace
)
from environment.traffic_env import TrafficSignalEnv


def observation(
    queue_ns=0, queue_ew=0, wait_ns=0.0, wait_ew=0.0,
    phase=0, is_yellow=0, green_elapsed=0, pressure=0.0
):
    return (queue_ns, queue_ew, wait_ns, wait_ew, phase, is_yellow, green_elapsed, pressure)


class TestStateDiscretizer(unittest.TestCase):
    def test_number_of_states(self):
        self.assertEqual(StateDiscretizer(use_waiting=True).n_states, 2916)
        self.assertEqual(StateDiscretizer(use_waiting=False).n_states, 324)

    def test_bucket_boundaries(self):
        discretizer = StateDiscretizer()

        self.assertEqual(discretizer.bucket("queue_north_south", 1), 0)
        self.assertEqual(discretizer.bucket("queue_north_south", 2), 1)
        self.assertEqual(discretizer.bucket("queue_north_south", 5), 1)
        self.assertEqual(discretizer.bucket("queue_north_south", 6), 2)
        self.assertEqual(discretizer.bucket("queue_north_south", 50), 2)

    def test_encode_range_and_decode_roundtrip(self):
        for use_waiting in (True, False):
            discretizer = StateDiscretizer(use_waiting=use_waiting)

            for index in range(0, discretizer.n_states, 7):
                buckets = discretizer.decode(index)
                self.assertEqual(len(buckets), len(discretizer.features))

            sample = observation(7, 1, 20.0, 2.0, 1, 0, 12, 4.0)
            index = discretizer.encode(sample)

            self.assertGreaterEqual(index, 0)
            self.assertLess(index, discretizer.n_states)

    def test_different_states_give_different_indices(self):
        discretizer = StateDiscretizer(use_waiting=False)

        self.assertNotEqual(
            discretizer.encode(observation(queue_ns=0)),
            discretizer.encode(observation(queue_ns=10))
        )
        self.assertNotEqual(
            discretizer.encode(observation(phase=0)),
            discretizer.encode(observation(phase=1))
        )

    def test_waiting_ignored_in_reduced_state(self):
        discretizer = StateDiscretizer(use_waiting=False)

        self.assertEqual(
            discretizer.encode(observation(wait_ns=0.0)),
            discretizer.encode(observation(wait_ns=100.0))
        )

    def test_describe(self):
        description = StateDiscretizer().describe(
            observation(queue_ns=8, queue_ew=0, phase=1, is_yellow=1)
        )

        self.assertEqual(description["queue_north_south"], "high")
        self.assertEqual(description["queue_east_west"], "low")
        self.assertEqual(description["current_phase"], "east_west")
        self.assertEqual(description["is_yellow"], "yes")


class TestQLearningAgent(unittest.TestCase):
    def test_invalid_hyperparameters(self):
        with self.assertRaises(ValueError):
            QLearningAgent(alpha=0)

        with self.assertRaises(ValueError):
            QLearningAgent(gamma=1.5)

        with self.assertRaises(ValueError):
            QLearningAgent(epsilon_min=0.5, epsilon_start=0.1)

        with self.assertRaises(ValueError):
            QLearningAgent(epsilon_decay=0)

    def test_update_rule(self):
        agent = QLearningAgent(alpha=0.5, gamma=0.5, use_waiting=False, seed=0)

        state = observation(queue_ns=0)
        next_state = observation(queue_ns=10)

        agent.q_table[agent.discretizer.encode(next_state), ACTION_EXTEND] = 4.0

        delta = agent.update(state, ACTION_SWITCH, 2.0, next_state, False)

        # target = 2 + 0.5 * 4 = 4 ; Q = 0 + 0.5 * (4 - 0) = 2
        self.assertAlmostEqual(delta, 4.0)
        self.assertAlmostEqual(
            agent.q_table[agent.discretizer.encode(state), ACTION_SWITCH], 2.0
        )
        self.assertEqual(agent.visits.sum(), 1)

    def test_terminal_flag_does_not_cut_bootstrap(self):
        agent = QLearningAgent(alpha=1.0, gamma=1.0, use_waiting=False, seed=0)
        next_state = observation(queue_ns=10)

        agent.q_table[agent.discretizer.encode(next_state), ACTION_KEEP] = 5.0
        agent.update(observation(), ACTION_KEEP, 1.0, next_state, True)

        self.assertAlmostEqual(
            agent.q_table[agent.discretizer.encode(observation()), ACTION_KEEP], 6.0
        )

    def test_no_learning_in_evaluation_mode(self):
        agent = QLearningAgent(use_waiting=False, seed=0)
        agent.set_training(False)

        result = agent.update(observation(), ACTION_KEEP, 5.0, observation(), False)

        self.assertIsNone(result)
        self.assertEqual(agent.q_table.sum(), 0)

    def test_greedy_action_and_tie_priority(self):
        agent = QLearningAgent(use_waiting=False, seed=0)
        agent.set_training(False)

        state = observation()
        index = agent.discretizer.encode(state)

        # untouched state: all Q equal -> Extend has priority
        self.assertEqual(agent.select_action(state), ACTION_EXTEND)

        agent.q_table[index] = [0.0, 3.0, 1.0]

        self.assertEqual(agent.select_action(state), ACTION_SWITCH)

    def test_exploration_only_in_training_mode(self):
        agent = QLearningAgent(epsilon_start=1.0, epsilon_min=0.0, use_waiting=False, seed=1)
        agent.q_table[:, ACTION_SWITCH] = 10.0

        training_actions = {agent.select_action(observation()) for _ in range(200)}
        self.assertGreater(len(training_actions), 1)

        agent.set_training(False)
        evaluation_actions = {agent.select_action(observation()) for _ in range(50)}
        self.assertEqual(evaluation_actions, {ACTION_SWITCH})

    def test_end_episode_decays_epsilon_and_alpha(self):
        agent = QLearningAgent(
            alpha=0.5, alpha_min=0.1, alpha_decay=0.5,
            epsilon_start=1.0, epsilon_min=0.2, epsilon_decay=0.5,
            use_waiting=False, seed=0
        )

        stats = agent.end_episode()

        self.assertAlmostEqual(agent.epsilon, 0.5)
        self.assertAlmostEqual(agent.alpha, 0.25)
        self.assertIn("mean_abs_td_error", stats)

        for _ in range(10):
            agent.end_episode()

        self.assertAlmostEqual(agent.epsilon, 0.2)
        self.assertAlmostEqual(agent.alpha, 0.1)

    def test_policy_vector_matches_greedy_action(self):
        agent = QLearningAgent(use_waiting=False, seed=0)
        agent.q_table = np.random.default_rng(0).normal(size=agent.q_table.shape)
        agent.q_table[5] = 0.0

        policy = agent.get_policy()

        for index in range(agent.discretizer.n_states):
            self.assertEqual(policy[index], agent.greedy_action(index))

    def test_get_q_values_returns_copy(self):
        agent = QLearningAgent(use_waiting=False, seed=0)
        values = agent.get_q_values(observation())
        values[:] = 99

        self.assertEqual(agent.q_table.sum(), 0)
        self.assertEqual(len(values), ACTION_DIM)

    def test_save_and_load(self):
        agent = QLearningAgent(alpha=0.2, gamma=0.7, use_waiting=False, seed=0)
        agent.update(observation(), ACTION_SWITCH, 3.0, observation(queue_ns=9), False)

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "agent.npz")
            agent.save(path)
            loaded = QLearningAgent.load(path)

        self.assertTrue(np.array_equal(agent.q_table, loaded.q_table))
        self.assertEqual(loaded.gamma, 0.7)
        self.assertFalse(loaded.use_waiting)
        self.assertFalse(loaded.training)


class TestTrainer(unittest.TestCase):
    def test_exponential_decay_rate(self):
        rate = exponential_decay_rate(1.0, 0.1, 100, 0.5)

        self.assertAlmostEqual(rate ** 50, 0.1, places=6)
        self.assertEqual(exponential_decay_rate(0.1, 0.5, 100, 0.5), 1.0)

    def test_build_q_agents(self):
        agents = build_q_agents({"use_waiting": False}, episodes=10)

        self.assertEqual(set(agents), set(INTERSECTION_IDS))
        self.assertTrue(all(not agent.use_waiting for agent in agents.values()))

    def test_train_smoke_run(self):
        result = train_q_learning("low", 6, run_seed=1, eval_every=3, eval_seeds=(2000,))

        self.assertEqual(len(result["history"]), 6)
        self.assertEqual([c[0] for c in result["checkpoints"]], [0, 3, 6])
        self.assertTrue(
            all(agent.episodes_trained == 6 for agent in result["agents"].values())
        )
        self.assertLess(
            result["history"][-1]["epsilon"], result["history"][0]["epsilon"]
        )

    def test_training_is_reproducible(self):
        first = train_q_learning("low", 4, run_seed=2, eval_every=2, eval_seeds=(2000,))
        second = train_q_learning("low", 4, run_seed=2, eval_every=2, eval_seeds=(2000,))

        self.assertEqual(
            [row["reward"] for row in first["history"]],
            [row["reward"] for row in second["history"]]
        )

    def test_save_and_load_agents(self):
        result = train_q_learning("low", 3, run_seed=0, eval_every=3, eval_seeds=(2000,))

        with tempfile.TemporaryDirectory() as directory:
            prefix = os.path.join(directory, "model")
            save_agents(result["agents"], prefix)
            loaded = load_agents(prefix)

        for intersection_id in INTERSECTION_IDS:
            self.assertTrue(np.array_equal(
                result["agents"][intersection_id].q_table,
                loaded[intersection_id].q_table
            ))

    def test_trained_agents_beat_untrained(self):
        untrained = build_q_agents({"use_waiting": False}, episodes=10)
        env = TrafficSignalEnv("medium", seed=1)

        before = run_episode(env, untrained, seed=2000, training=False)["episode_reward"]

        trained = train_q_learning(
            "medium", 60, {"use_waiting": False}, run_seed=1,
            eval_every=60, eval_seeds=(2000,)
        )["agents"]

        after = run_episode(env, trained, seed=2000, training=False)["episode_reward"]

        self.assertGreater(after, before)


class TestConvergenceAnalysis(unittest.TestCase):
    def test_moving_average(self):
        self.assertEqual(
            list(moving_average([1, 2, 3, 4], 2)), [1.0, 1.5, 2.5, 3.5]
        )
        self.assertEqual(list(moving_average([5, 5], 1)), [5.0, 5.0])

    def test_analyze_checkpoints_detects_convergence(self):
        episodes = [0, 20, 40, 60, 80, 100, 120, 140]
        rewards = [-100, 0, 70, 98, 100, 99, 101, 100]

        result = analyze_checkpoints(episodes, rewards, window=1)

        self.assertEqual(result["initial"], -100)
        self.assertAlmostEqual(result["plateau"], np.mean(rewards[-5:]))
        self.assertEqual(result["convergence_episode"], 60)

    def test_analyze_checkpoints_without_improvement(self):
        result = analyze_checkpoints([0, 1, 2, 3], [10, 9, 8, 7])

        self.assertIsNone(result["convergence_episode"])

    def test_analyze_checkpoints_requires_three_points(self):
        with self.assertRaises(ValueError):
            analyze_checkpoints([0, 1], [1, 2])

    def test_analyze_stability(self):
        history = [
            {"mean_abs_td_error": 10 - i * 0.1, "policy_change_rate": 1 / (i + 1), "visited_states": 50}
            for i in range(50)
        ]

        stability = analyze_stability(history)

        self.assertGreater(stability["td_error_first"], stability["td_error_last"])
        self.assertGreater(stability["policy_change_first"], stability["policy_change_last"])


class TestEvaluation(unittest.TestCase):
    def test_evaluate_controller_and_summary(self):
        agents = build_q_agents({"use_waiting": False}, episodes=10)
        rows = evaluate_controller("low", lambda: agents, (2000, 2001))

        self.assertEqual(len(rows), 2)

        for key in ("reward", "avg_queue", "avg_wait", "avg_trip", "exec_time"):
            self.assertIn(key, rows[0])

        summary = summarize(rows)

        self.assertIn("reward_std", summary)
        self.assertAlmostEqual(
            summary["reward"], (rows[0]["reward"] + rows[1]["reward"]) / 2
        )

    def test_rollout_with_trace(self):
        agents = build_q_agents({"use_waiting": False}, episodes=10)
        trace = rollout_with_trace("low", agents, seed=2000, steps=5)

        self.assertEqual(len(trace), 5 * len(INTERSECTION_IDS))
        self.assertEqual(len(trace[0]["q_values"]), ACTION_DIM)
        self.assertIn("queue_north_south", trace[0]["description"])


if __name__ == "__main__":
    unittest.main()
