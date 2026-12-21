import os
import tempfile
import unittest

import numpy as np

from config import (
    STATE_DIM,
    ACTION_DIM,
    ACTION_EXTEND,
    INTERSECTION_IDS
)
from agents.dqn_agent import (
    NumpyMLP,
    DQNCore,
    DQNAgent,
    save_dqn_agents,
    load_dqn_agents
)
from training.dqn_trainer import build_dqn_agents, train_dqn
from training.episode_runner import run_episode
from environment.traffic_env import TrafficSignalEnv


def observation(queue_ns=0, queue_ew=0, phase=0, is_yellow=0, green=0):
    return (queue_ns, queue_ew, 0.0, 0.0, phase, is_yellow, green, 0.0)


class TestNumpyMLP(unittest.TestCase):
    def test_forward_shape_and_parameter_count(self):
        network = NumpyMLP((8, 16, 3), np.random.default_rng(0))

        output = network.forward(np.zeros((5, 8), dtype=np.float32))

        self.assertEqual(output.shape, (5, 3))
        self.assertEqual(network.parameter_count(), 8 * 16 + 16 + 16 * 3 + 3)

    def test_backward_matches_numerical_gradient(self):
        rng = np.random.default_rng(1)
        network = NumpyMLP((4, 6, 5, 3), rng)

        # float64 copies for an accurate finite-difference check
        network.weights = [w.astype(np.float64) for w in network.weights]
        network.biases = [b.astype(np.float64) + 0.1 for b in network.biases]

        inputs = rng.standard_normal((7, 4))
        weights_out = rng.standard_normal((7, 3))

        def loss():
            return float((network.forward(inputs) * weights_out).sum())

        output, activations = network.forward(inputs, keep_cache=True)
        gradients = network.backward(activations, weights_out)

        for parameter, gradient in zip(network.parameters(), gradients):
            flat = parameter.reshape(-1)
            analytic = gradient.reshape(-1)

            for index in rng.choice(flat.size, size=min(5, flat.size), replace=False):
                original = flat[index]

                flat[index] = original + 1e-6
                plus = loss()
                flat[index] = original - 1e-6
                minus = loss()
                flat[index] = original

                numerical = (plus - minus) / 2e-6

                self.assertAlmostEqual(analytic[index], numerical, places=4)

    def test_copy_from(self):
        first = NumpyMLP((3, 4, 2), np.random.default_rng(0))
        second = NumpyMLP((3, 4, 2), np.random.default_rng(5))

        second.copy_from(first)

        for a, b in zip(first.parameters(), second.parameters()):
            self.assertTrue(np.array_equal(a, b))


class TestDQNCore(unittest.TestCase):
    def make_core(self, **params):
        return DQNCore(
            {"warmup_samples": 20, "batch_size": 8, "buffer_size": 100, **params},
            seed=0,
            n_agents=4
        )

    def test_no_learning_before_warmup(self):
        core = self.make_core()

        for _ in range(16):
            core.push(np.zeros(STATE_DIM), 0, 1.0, np.zeros(STATE_DIM))

        self.assertEqual(core.learn_steps, 0)

    def test_one_learning_step_per_environment_step(self):
        core = self.make_core()

        for _ in range(40):
            core.push(np.zeros(STATE_DIM), 0, 1.0, np.zeros(STATE_DIM))

        # 40 pushes = 10 environment steps (4 agents), warm-up reached at 20
        self.assertEqual(core.learn_steps, 6)

    def test_replay_buffer_is_circular(self):
        core = self.make_core(buffer_size=10)

        for index in range(25):
            core.push(np.full(STATE_DIM, index), 0, 0.0, np.zeros(STATE_DIM))

        self.assertEqual(core.size, 10)
        self.assertEqual(core.position, 5)

    def test_target_network_updates_periodically(self):
        core = self.make_core(target_update_steps=5)

        for _ in range(60):
            core.push(np.ones(STATE_DIM), 1, 1.0, np.ones(STATE_DIM))

        target_before = [p.copy() for p in core.target.parameters()]
        online_differs = any(
            not np.array_equal(a, b)
            for a, b in zip(core.online.parameters(), target_before)
        )

        self.assertTrue(online_differs)

        while core.learn_steps % 5 != 0:
            core.push(np.ones(STATE_DIM), 1, 1.0, np.ones(STATE_DIM))

        for a, b in zip(core.online.parameters(), core.target.parameters()):
            self.assertTrue(np.array_equal(a, b))

    def test_learns_immediate_reward(self):
        """With gamma = 0 the Q-value of an action converges to its reward."""
        core = DQNCore(
            {"warmup_samples": 50, "batch_size": 32, "buffer_size": 2000,
             "gamma": 0.0, "reward_scale": 1.0, "learning_rate": 0.003},
            seed=0,
            n_agents=1
        )

        rng = np.random.default_rng(0)

        for _ in range(3000):
            state = rng.random(STATE_DIM)
            action = int(rng.integers(ACTION_DIM))

            core.push(state, action, 1.0 if action == 2 else 0.0, state)

        q_values = core.predict(rng.random((20, STATE_DIM)))

        self.assertTrue((q_values.argmax(axis=1) == 2).all())
        self.assertAlmostEqual(float(q_values[:, 2].mean()), 1.0, delta=0.15)

    def test_done_flag_does_not_change_the_target(self):
        agent = DQNAgent(
            params={"warmup_samples": 10, "batch_size": 4, "buffer_size": 50}, seed=0
        )

        for done in (False, True):
            agent.update(observation(), 0, 1.0, observation(), done)

        self.assertEqual(agent.core.size, 2)

    def test_double_dqn_runs(self):
        core = self.make_core(double=True)

        for _ in range(60):
            core.push(np.ones(STATE_DIM), 1, 1.0, np.ones(STATE_DIM))

        self.assertGreater(core.learn_steps, 0)


class TestDQNAgent(unittest.TestCase):
    def test_predict_q_shapes(self):
        agent = DQNAgent(seed=0)

        self.assertEqual(agent.predict_q(observation()).shape, (1, ACTION_DIM))
        self.assertEqual(
            agent.predict_q(np.zeros((6, STATE_DIM))).shape, (6, ACTION_DIM)
        )
        self.assertEqual(len(agent.get_q_values(observation())), ACTION_DIM)

    def test_actions_are_valid(self):
        agent = DQNAgent(seed=0)

        for _ in range(50):
            self.assertIn(agent.select_action(observation(3, 7)), range(ACTION_DIM))

    def test_no_exploration_and_no_learning_in_evaluation_mode(self):
        agent = DQNAgent(seed=0)
        agent.set_training(False)

        actions = {agent.select_action(observation(2, 9)) for _ in range(40)}

        self.assertEqual(len(actions), 1)

        agent.update(observation(), 0, 1.0, observation(), False)

        self.assertEqual(agent.core.size, 0)

    def test_exploration_in_training_mode(self):
        agent = DQNAgent(seed=0)

        actions = {agent.select_action(observation()) for _ in range(100)}

        self.assertGreater(len(actions), 1)

    def test_epsilon_decay(self):
        agent = DQNAgent(epsilon_decay=0.5, seed=0)

        stats = agent.end_episode()

        self.assertAlmostEqual(agent.epsilon, 0.5)
        self.assertIn("loss", stats)

        for _ in range(20):
            agent.end_episode()

        self.assertAlmostEqual(agent.epsilon, agent.epsilon_min)

    def test_invalid_epsilon_decay(self):
        with self.assertRaises(ValueError):
            DQNAgent(epsilon_decay=0)

    def test_normalization_is_applied(self):
        agent = DQNAgent(seed=0)

        normalized = agent.normalize(np.array([10, 10, 30, 30, 1, 1, 40, 10]))

        self.assertTrue(np.allclose(normalized, 1.0))


class TestBuildAndPersistence(unittest.TestCase):
    def test_shared_agents_use_one_core(self):
        agents = build_dqn_agents({"share_parameters": True}, episodes=10)

        self.assertEqual(len({id(agent.core) for agent in agents.values()}), 1)
        self.assertEqual(set(agents), set(INTERSECTION_IDS))

    def test_separate_agents_use_separate_cores(self):
        agents = build_dqn_agents({"share_parameters": False}, episodes=10)

        self.assertEqual(
            len({id(agent.core) for agent in agents.values()}), len(INTERSECTION_IDS)
        )

    def test_save_and_load_shared(self):
        agents = build_dqn_agents({"share_parameters": True}, episodes=10)
        sample = np.random.default_rng(0).random((5, STATE_DIM)) * 10

        with tempfile.TemporaryDirectory() as directory:
            prefix = os.path.join(directory, "model")
            save_dqn_agents(agents, prefix)
            loaded = load_dqn_agents(prefix, INTERSECTION_IDS)

        for intersection_id in INTERSECTION_IDS:
            self.assertTrue(np.allclose(
                agents[intersection_id].predict_q(sample),
                loaded[intersection_id].predict_q(sample)
            ))
            self.assertFalse(loaded[intersection_id].training)

    def test_save_and_load_separate(self):
        agents = build_dqn_agents({"share_parameters": False}, episodes=10)
        sample = np.random.default_rng(1).random((5, STATE_DIM)) * 10

        with tempfile.TemporaryDirectory() as directory:
            prefix = os.path.join(directory, "model")
            save_dqn_agents(agents, prefix)
            loaded = load_dqn_agents(prefix, INTERSECTION_IDS)

        for intersection_id in INTERSECTION_IDS:
            self.assertTrue(np.allclose(
                agents[intersection_id].predict_q(sample),
                loaded[intersection_id].predict_q(sample)
            ))


class TestDQNTraining(unittest.TestCase):
    def test_train_smoke_run(self):
        result = train_dqn("low", 4, run_seed=1, eval_every=2, eval_seeds=(2000,))

        self.assertEqual(len(result["history"]), 4)
        self.assertEqual([c[0] for c in result["checkpoints"]], [0, 2, 4])
        self.assertGreater(result["training_time"], 0)

    def test_training_is_reproducible(self):
        first = train_dqn("low", 3, run_seed=3, eval_every=3, eval_seeds=(2000,))
        second = train_dqn("low", 3, run_seed=3, eval_every=3, eval_seeds=(2000,))

        self.assertEqual(
            [row["reward"] for row in first["history"]],
            [row["reward"] for row in second["history"]]
        )

    def test_invalid_episode_count(self):
        with self.assertRaises(ValueError):
            train_dqn("low", 0)

    def test_trained_agents_beat_untrained(self):
        untrained = build_dqn_agents({}, episodes=10)
        env = TrafficSignalEnv("medium", seed=1)

        before = run_episode(env, untrained, seed=2000, training=False)["episode_reward"]

        trained = train_dqn(
            "medium", 40, run_seed=1, eval_every=40, eval_seeds=(2000,)
        )["agents"]

        after = run_episode(env, trained, seed=2000, training=False)["episode_reward"]

        self.assertGreater(after, before)

    def test_agents_work_with_the_episode_runner(self):
        agents = build_dqn_agents({}, episodes=10)
        result = run_episode(
            TrafficSignalEnv("low", seed=1), agents, seed=2000, training=True
        )

        self.assertIn("episode_reward", result)
        self.assertGreater(agents["I1"].core.size, 0)


if __name__ == "__main__":
    unittest.main()
