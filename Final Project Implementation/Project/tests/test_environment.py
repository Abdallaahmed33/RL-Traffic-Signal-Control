import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import (
    INTERSECTION_IDS,
    STATE_FEATURES,
    STATE_DIM,
    ACTION_DIM,
    DIRECTIONS,
    ACTION_KEEP,
    ACTION_SWITCH,
    ACTION_EXTEND,
    PHASE_NORTH_SOUTH,
    PHASE_EAST_WEST,
    MIN_GREEN_TIME_SECONDS,
    MAX_GREEN_TIME_SECONDS,
    GREEN_EXTENSION_SECONDS,
    YELLOW_TIME_SECONDS,
    MAX_EPISODE_STEPS,
    EPISODE_DURATION_SECONDS,
    DECISION_INTERVAL_SECONDS,
    FIXED_GREEN_TIME_SECONDS,
    VEHICLE_HEADWAY_SECONDS,
    REWARD_WEIGHTS,
    ARRIVAL_PROBABILITIES,
    ROAD_CONNECTIONS,
)

from environment.intersection import Intersection
from environment.traffic_generator import TrafficGenerator
from environment.traffic_env import TrafficSignalEnv
from environment.road_network import RoadNetwork
from agents.base_agent import BaseAgent
from agents.fixed_time_agent import FixedTimeAgent
from training.episode_runner import run_episode


class TestableAgent(BaseAgent):
    def __init__(self, action=ACTION_KEEP):
        super().__init__()
        self.action = action
        self.update_calls = 0
        self.done_values = []
        self.reset_calls = 0

    def _select_action(self, observation):
        return self.action

    def update(self, state, action, reward, next_state, done):
        self.update_calls += 1
        self.done_values.append(done)

    def reset(self):
        self.reset_calls += 1


class TrackingRoadNetwork(RoadNetwork):
    def __init__(self, connections=None):
        self.neighbor_calls = 0
        self.direction_calls = 0
        super().__init__(connections)
        self.neighbor_calls = 0
        self.direction_calls = 0

    def get_neighbors(self, intersection_id):
        self.neighbor_calls += 1
        return super().get_neighbors(intersection_id)

    def get_connection_direction(self, source, destination):
        self.direction_calls += 1
        return super().get_connection_direction(source, destination)


def copy_road_connections():
    return copy.deepcopy(ROAD_CONNECTIONS)


class TestBaseAgent(unittest.TestCase):
    def setUp(self):
        self.agent = TestableAgent()

    def test_agent_creation(self):
        self.assertEqual(self.agent.state_dim, STATE_DIM)
        self.assertEqual(self.agent.action_dim, ACTION_DIM)

    def test_valid_action_selection(self):
        observation = (0,) * STATE_DIM
        action = self.agent.select_action(observation)
        self.assertEqual(action, ACTION_KEEP)

    def test_invalid_observation_size(self):
        observation = (0,) * (STATE_DIM - 1)
        with self.assertRaises(ValueError):
            self.agent.select_action(observation)

    def test_none_observation(self):
        with self.assertRaises(ValueError):
            self.agent.select_action(None)

    def test_string_observation(self):
        with self.assertRaises(TypeError):
            self.agent.select_action("12345678")

    def test_mapping_observation(self):
        observation = {f"feature_{index}": 0 for index in range(STATE_DIM)}
        with self.assertRaises(TypeError):
            self.agent.select_action(observation)

    def test_invalid_action_out_of_range(self):
        agent = TestableAgent(action=ACTION_DIM)
        observation = (0,) * STATE_DIM
        with self.assertRaises(ValueError):
            agent.select_action(observation)

    def test_boolean_action_rejected(self):
        agent = TestableAgent(action=True)
        observation = (0,) * STATE_DIM
        with self.assertRaises(ValueError):
            agent.select_action(observation)

    def test_float_action_rejected(self):
        agent = TestableAgent(action=1.0)
        observation = (0,) * STATE_DIM
        with self.assertRaises(TypeError):
            agent.select_action(observation)

    def test_agent_update(self):
        state = (0,) * STATE_DIM
        next_state = (1,) * STATE_DIM
        self.agent.update(
            state,
            ACTION_KEEP,
            1.0,
            next_state,
            False
        )
        self.assertEqual(self.agent.update_calls, 1)

    def test_agent_reset(self):
        self.agent.reset()
        self.assertEqual(self.agent.reset_calls, 1)


class TestRoadNetwork(unittest.TestCase):
    def setUp(self):
        self.network = RoadNetwork()

    def test_network_creation(self):
        self.assertEqual(
            len(self.network.connections),
            len(INTERSECTION_IDS)
        )

    def test_get_neighbors(self):
        neighbors = self.network.get_neighbors("I1")
        self.assertEqual(set(neighbors), {"I2", "I3"})

    def test_unknown_intersection_neighbors(self):
        with self.assertRaises(ValueError):
            self.network.get_neighbors("I5")

    def test_connection_validation(self):
        self.assertTrue(self.network.is_connected("I1", "I2"))
        self.assertFalse(self.network.is_connected("I1", "I4"))
        self.assertFalse(self.network.is_connected("I5", "I1"))

    def test_shortest_path(self):
        path = self.network.get_shortest_path("I1", "I4")
        self.assertIsNotNone(path)
        self.assertEqual(path[0], "I1")
        self.assertEqual(path[-1], "I4")
        self.assertEqual(len(path), 3)

    def test_shortest_path_with_first_hop_i2(self):
        path = self.network.get_shortest_path(
            "I1",
            "I4",
            first_hop="I2"
        )
        self.assertEqual(path, ["I1", "I2", "I4"])

    def test_shortest_path_with_first_hop_i3(self):
        path = self.network.get_shortest_path(
            "I1",
            "I4",
            first_hop="I3"
        )
        self.assertEqual(path, ["I1", "I3", "I4"])

    def test_invalid_first_hop_returns_none(self):
        path = self.network.get_shortest_path(
            "I1",
            "I4",
            first_hop="I4"
        )
        self.assertIsNone(path)

    def test_unknown_source_raises_error(self):
        with self.assertRaises(ValueError):
            self.network.get_shortest_path("I5", "I1")

    def test_unknown_destination_raises_error(self):
        with self.assertRaises(ValueError):
            self.network.get_shortest_path("I1", "I5")

    def test_next_hop(self):
        next_hop = self.network.get_next_hop("I1", "I4")
        self.assertEqual(next_hop, "I2")

    def test_route_direction(self):
        direction = self.network.get_route_direction("I1", "I2")
        self.assertEqual(direction, "east_west")

    def test_invalid_route_direction_raises_error(self):
        with self.assertRaises(ValueError):
            self.network.get_route_direction("I1", "I4")

    def test_valid_route(self):
        route = ["I1", "I2", "I4"]
        self.assertTrue(self.network.validate_route(route))

    def test_invalid_route(self):
        route = ["I1", "I2", "I3"]
        self.assertFalse(self.network.validate_route(route))

    def test_route_directions(self):
        route = ["I1", "I2", "I4"]
        self.assertEqual(
            self.network.get_route_directions(route),
            ["east_west", "north_south"]
        )

    def test_invalid_route_directions_raise_error(self):
        with self.assertRaises(ValueError):
            self.network.get_route_directions(["I1", "I4"])

    def test_missing_intersection_rejected(self):
        connections = copy_road_connections()
        del connections["I4"]
        with self.assertRaises(ValueError):
            RoadNetwork(connections)

    def test_unknown_neighbor_rejected(self):
        connections = copy_road_connections()
        connections["I1"]["I5"] = "east_west"
        with self.assertRaises(ValueError):
            RoadNetwork(connections)

    def test_self_connection_rejected(self):
        connections = copy_road_connections()
        connections["I1"]["I1"] = "north_south"
        with self.assertRaises(ValueError):
            RoadNetwork(connections)

    def test_invalid_direction_rejected(self):
        connections = copy_road_connections()
        connections["I1"]["I2"] = "diagonal"
        with self.assertRaises(ValueError):
            RoadNetwork(connections)

    def test_one_way_connection_rejected(self):
        connections = copy_road_connections()
        del connections["I2"]["I1"]
        with self.assertRaises(ValueError):
            RoadNetwork(connections)

    def test_reverse_direction_mismatch_rejected(self):
        connections = copy_road_connections()
        connections["I2"]["I1"] = "north_south"
        with self.assertRaises(ValueError):
            RoadNetwork(connections)

    def test_disconnected_network_rejected(self):
        connections = copy_road_connections()
        connections["I2"].pop("I4")
        connections["I3"].pop("I4")
        connections["I4"] = {}
        with self.assertRaises(ValueError):
            RoadNetwork(connections)

    def test_empty_custom_network_rejected(self):
        with self.assertRaises(ValueError):
            RoadNetwork({})

    def test_custom_connections_are_copied(self):
        connections = copy_road_connections()
        network = RoadNetwork(connections)
        connections["I1"]["I2"] = "north_south"
        self.assertEqual(
            network.get_connection_direction("I1", "I2"),
            "east_west"
        )


class TestIntersection(unittest.TestCase):
    def setUp(self):
        self.intersection = Intersection("I1")

    def test_intersection_creation(self):
        self.assertEqual(self.intersection.intersection_id, "I1")
        self.assertEqual(self.intersection.current_phase, PHASE_NORTH_SOUTH)

    def test_add_vehicle(self):
        self.intersection.add_vehicle("north_south", 0)
        self.assertEqual(
            self.intersection.get_queue_length("north_south"),
            1
        )

    def test_vehicle_data(self):
        self.intersection.add_vehicle(
            direction="east_west",
            arrival_time=10,
            vehicle_id="V001",
            destination="I4",
            next_hop="I2",
            spawn_time=5
        )
        vehicle = self.intersection.queues["east_west"][0]
        self.assertEqual(vehicle["vehicle_id"], "V001")
        self.assertEqual(vehicle["destination"], "I4")
        self.assertEqual(vehicle["next_hop"], "I2")
        self.assertEqual(vehicle["spawn_time"], 5)

    def test_invalid_direction(self):
        with self.assertRaises(ValueError):
            self.intersection.add_vehicle("invalid", 0)

    def test_invalid_vehicle_destination(self):
        with self.assertRaises(ValueError):
            self.intersection.add_vehicle(
                direction="east_west",
                arrival_time=0,
                destination="I4",
                next_hop="I4"
            )

    def test_destination_requires_next_hop(self):
        with self.assertRaises(ValueError):
            self.intersection.add_vehicle(
                direction="east_west",
                arrival_time=0,
                destination="I4"
            )

    def test_vehicle_direction_must_match_next_hop(self):
        with self.assertRaises(ValueError):
            self.intersection.add_vehicle(
                direction="north_south",
                arrival_time=0,
                destination="I2",
                next_hop="I2"
            )

    def test_invalid_spawn_time(self):
        with self.assertRaises(ValueError):
            self.intersection.add_vehicle(
                direction="east_west",
                arrival_time=5,
                spawn_time=6
            )

    def test_waiting_time(self):
        self.intersection.add_vehicle("north_south", 0)
        self.intersection.add_vehicle("north_south", 5)
        waiting_time = self.intersection.get_average_waiting_time(
            "north_south", 10
        )
        self.assertEqual(waiting_time, 7.5)

    def test_vehicle_movement(self):
        self.intersection.add_vehicle("north_south", 0)
        self.intersection.step()
        self.assertEqual(
            self.intersection.get_queue_length("north_south"),
            1
        )
        self.intersection.step()
        self.assertEqual(
            self.intersection.get_queue_length("north_south"),
            0
        )
        self.assertEqual(self.intersection.total_vehicles_passed, 1)

    def test_departed_vehicle_retrieval(self):
        self.intersection.add_vehicle(
            direction="north_south",
            arrival_time=0,
            vehicle_id="V001"
        )
        for _ in range(VEHICLE_HEADWAY_SECONDS):
            self.intersection.step()
        vehicle = self.intersection.pop_departed_vehicle()
        self.assertEqual(vehicle["vehicle_id"], "V001")
        self.assertIsNone(self.intersection.pop_departed_vehicle())

    def test_signal_switching(self):
        self.intersection.green_elapsed = MIN_GREEN_TIME_SECONDS
        result = self.intersection.apply_action(ACTION_SWITCH)
        self.assertTrue(result)
        self.assertTrue(self.intersection.is_yellow)
        for _ in range(YELLOW_TIME_SECONDS):
            self.intersection.step()
        self.assertFalse(self.intersection.is_yellow)
        self.assertEqual(
            self.intersection.current_phase,
            PHASE_EAST_WEST
        )

    def test_switch_before_minimum_green_is_rejected(self):
        self.intersection.green_elapsed = MIN_GREEN_TIME_SECONDS - 1
        result = self.intersection.apply_action(ACTION_SWITCH)
        self.assertFalse(result)
        self.assertFalse(self.intersection.is_yellow)

    def test_extend_action(self):
        original_limit = self.intersection.green_time_limit
        result = self.intersection.apply_action(ACTION_EXTEND)
        self.assertTrue(result)
        self.assertEqual(
            self.intersection.green_time_limit,
            original_limit + GREEN_EXTENSION_SECONDS
        )

    def test_extend_action_respects_maximum(self):
        self.intersection.green_time_limit = MAX_GREEN_TIME_SECONDS
        result = self.intersection.apply_action(ACTION_EXTEND)
        self.assertFalse(result)
        self.assertEqual(
            self.intersection.green_time_limit,
            MAX_GREEN_TIME_SECONDS
        )

    def test_actions_rejected_during_yellow(self):
        self.intersection.green_elapsed = MIN_GREEN_TIME_SECONDS
        self.intersection.apply_action(ACTION_SWITCH)
        self.assertFalse(self.intersection.apply_action(ACTION_KEEP))
        self.assertFalse(self.intersection.apply_action(ACTION_EXTEND))

    def test_invalid_boolean_action(self):
        with self.assertRaises(ValueError):
            self.intersection.apply_action(True)

    def test_invalid_float_action(self):
        with self.assertRaises(TypeError):
            self.intersection.apply_action(1.0)

    def test_invalid_action_value(self):
        with self.assertRaises(ValueError):
            self.intersection.apply_action(ACTION_DIM)

    def test_yellow_state_observation(self):
        self.intersection.green_elapsed = MIN_GREEN_TIME_SECONDS
        self.intersection.apply_action(ACTION_SWITCH)
        state = self.intersection.get_state(10)
        self.assertEqual(state["is_yellow"], 1)
        state_vector = self.intersection.get_state_vector(10)
        self.assertEqual(len(state_vector), STATE_DIM)

    def test_state_vector_feature_order(self):
        state = self.intersection.get_state(
            current_time=7,
            neighbor_queue_pressure=2.5
        )
        vector = self.intersection.get_state_vector(
            current_time=7,
            neighbor_queue_pressure=2.5
        )
        self.assertEqual(vector, tuple(state[feature] for feature in STATE_FEATURES))

    def test_reset_clears_intersection_state(self):
        self.intersection.add_vehicle("north_south", 0)
        self.intersection.total_vehicles_passed = 3
        self.intersection.reset()
        self.assertEqual(self.intersection.get_queue_length("north_south"), 0)
        self.assertEqual(self.intersection.total_vehicles_passed, 0)
        self.assertFalse(self.intersection.is_yellow)
        self.assertEqual(self.intersection.green_elapsed, 0)


class TestTrafficGenerator(unittest.TestCase):
    def setUp(self):
        self.intersection = Intersection("I1")
        self.generator = TrafficGenerator(
            traffic_level="medium",
            seed=42
        )

    def test_traffic_generation(self):
        generated = self.generator.generate_traffic(
            self.intersection,
            current_time=0
        )
        self.assertEqual(set(generated.keys()), set(DIRECTIONS))
        statistics = self.generator.get_statistics()
        self.assertEqual(
            statistics["total_generated"],
            sum(statistics["generated_by_direction"].values())
        )

    def test_vehicle_route_generation(self):
        generated_vehicles = []
        for current_time in range(100):
            self.generator.generate_traffic(
                self.intersection,
                current_time
            )
            generated_vehicles.extend(self.generator.last_generated_vehicles)

        self.assertGreater(len(generated_vehicles), 0)
        network = RoadNetwork()
        for vehicle in generated_vehicles:
            self.assertTrue(network.validate_route(vehicle["route"]))
            self.assertEqual(vehicle["route"][0], "I1")
            self.assertEqual(vehicle["route"][-1], vehicle["destination"])
            self.assertEqual(vehicle["next_hop"], vehicle["route"][1])

    def test_unique_vehicle_ids(self):
        generated_vehicles = []
        for current_time in range(100):
            self.generator.generate_traffic(
                self.intersection,
                current_time
            )
            generated_vehicles.extend(self.generator.last_generated_vehicles)

        vehicle_ids = [
            vehicle["vehicle_id"] for vehicle in generated_vehicles
        ]
        self.assertEqual(len(vehicle_ids), len(set(vehicle_ids)))

    def test_generator_reset(self):
        for current_time in range(100):
            self.generator.generate_traffic(
                self.intersection,
                current_time
            )
        self.generator.reset(seed=42)
        self.assertEqual(self.generator.total_generated, 0)
        self.assertEqual(self.generator.vehicle_counter, 0)
        self.assertEqual(self.generator.last_generated_vehicles, [])

    def test_invalid_traffic_level(self):
        with self.assertRaises(ValueError):
            TrafficGenerator(traffic_level="invalid")

    def test_set_traffic_level(self):
        self.generator.set_traffic_level("high")
        self.assertEqual(self.generator.traffic_level, "high")
        self.assertEqual(
            self.generator.get_arrival_probability(),
            ARRIVAL_PROBABILITIES["high"]
        )

    def test_invalid_traffic_level_update(self):
        with self.assertRaises(ValueError):
            self.generator.set_traffic_level("invalid")

    def test_negative_current_time_rejected(self):
        with self.assertRaises(ValueError):
            self.generator.generate_traffic(self.intersection, -1)

    def test_statistics_by_destination(self):
        for current_time in range(100):
            self.generator.generate_traffic(
                self.intersection,
                current_time
            )
        statistics = self.generator.get_statistics()
        self.assertEqual(
            statistics["total_generated"],
            sum(statistics["generated_by_destination"].values())
        )

    def test_seed_reproducibility(self):
        first_generator = TrafficGenerator("medium", seed=123)
        second_generator = TrafficGenerator("medium", seed=123)
        first_intersection = Intersection("I1")
        second_intersection = Intersection("I1")
        first_records = []
        second_records = []

        for current_time in range(200):
            first_generator.generate_traffic(first_intersection, current_time)
            second_generator.generate_traffic(second_intersection, current_time)
            first_records.extend(
                (
                    vehicle["vehicle_id"],
                    vehicle["direction"],
                    vehicle["destination"],
                    vehicle["route"]
                )
                for vehicle in first_generator.last_generated_vehicles
            )
            second_records.extend(
                (
                    vehicle["vehicle_id"],
                    vehicle["direction"],
                    vehicle["destination"],
                    vehicle["route"]
                )
                for vehicle in second_generator.last_generated_vehicles
            )

        self.assertGreater(len(first_records), 0)
        self.assertEqual(first_records, second_records)

    def test_supplied_road_network_is_used(self):
        network = TrackingRoadNetwork()
        generator = TrafficGenerator(
            traffic_level="medium",
            seed=42,
            road_network=network
        )
        options = generator._get_route_options("I1", "east_west")
        self.assertGreater(len(options), 0)
        self.assertGreater(network.neighbor_calls, 0)
        self.assertGreater(network.direction_calls, 0)


class TestTrafficSignalEnv(unittest.TestCase):
    def setUp(self):
        self.env = TrafficSignalEnv(
            traffic_level="medium",
            seed=42
        )

    def disable_random_traffic(self):
        for generator in self.env.generators.values():
            generator.generate_traffic = (
                lambda intersection, current_time: {
                    direction: 0 for direction in DIRECTIONS
                }
            )
            generator.last_generated_vehicles = []

    def get_keep_actions(self):
        return {
            intersection_id: ACTION_KEEP
            for intersection_id in INTERSECTION_IDS
        }

    def test_environment_creation(self):
        self.assertEqual(
            len(self.env.intersections),
            len(INTERSECTION_IDS)
        )
        self.assertIsInstance(self.env.road_network, RoadNetwork)

    def test_environment_reset(self):
        observations, info = self.env.reset()
        self.assertEqual(set(observations.keys()), set(INTERSECTION_IDS))
        self.assertEqual(self.env.current_time, 0)
        self.assertEqual(self.env.episode_step, 0)
        self.assertEqual(self.env.total_vehicles_arrived, 0)
        self.assertEqual(self.env.vehicle_routes, {})

    def test_reset_updates_seed_and_traffic_level(self):
        observations, info = self.env.reset(seed=7, traffic_level="high")
        self.assertEqual(self.env.seed, 7)
        self.assertEqual(self.env.traffic_level, "high")
        self.assertEqual(info["traffic_level"], "high")
        self.assertEqual(
            [self.env.generators[key].seed for key in INTERSECTION_IDS],
            [70, 71, 72, 73]
        )

    def test_invalid_reset_does_not_change_environment(self):
        self.env.current_time = 12
        original_seed = self.env.seed
        original_level = self.env.traffic_level
        with self.assertRaises(ValueError):
            self.env.reset(seed=99, traffic_level="invalid")
        self.assertEqual(self.env.current_time, 12)
        self.assertEqual(self.env.seed, original_seed)
        self.assertEqual(self.env.traffic_level, original_level)

    def test_invalid_seed_type_rejected(self):
        with self.assertRaises(TypeError):
            self.env.reset(seed=True)

    def test_random_seeds(self):
        self.env.reset(seed=42)
        expected_seeds = [420, 421, 422, 423]
        actual_seeds = [
            self.env.generators[intersection_id].seed
            for intersection_id in INTERSECTION_IDS
        ]
        self.assertEqual(actual_seeds, expected_seeds)

    def test_observation_generation(self):
        observations, info = self.env.reset()
        for intersection_id in INTERSECTION_IDS:
            self.assertEqual(len(observations[intersection_id]), STATE_DIM)

    def test_neighbor_queue_pressure(self):
        self.env.intersections["I2"].add_vehicle("north_south", 0)
        pressure = self.env.get_neighbor_queue_pressure("I1")
        self.assertEqual(pressure, 0.5)

    def test_neighbor_pressure_uses_environment_road_network(self):
        connections = copy_road_connections()
        connections["I1"]["I4"] = "north_south"
        connections["I4"]["I1"] = "north_south"
        self.env.road_network = RoadNetwork(connections)
        self.env.intersections["I4"].add_vehicle("north_south", 0)
        pressure = self.env.get_neighbor_queue_pressure("I1")
        self.assertAlmostEqual(pressure, 1 / 3)

    def test_environment_step(self):
        next_states, rewards, terminated, truncated, info = (
            self.env.step(self.get_keep_actions())
        )
        self.assertEqual(set(next_states.keys()), set(INTERSECTION_IDS))
        self.assertEqual(set(rewards.keys()), set(INTERSECTION_IDS))
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        self.assertEqual(self.env.episode_step, 1)

    def test_invalid_actions_dictionary(self):
        actions = {
            "I1": ACTION_KEEP,
            "I2": ACTION_KEEP
        }
        with self.assertRaises(ValueError):
            self.env.step(actions)

    def test_invalid_action_value_rejected_before_any_action_is_applied(self):
        actions = self.get_keep_actions()
        actions["I4"] = ACTION_DIM
        before = {
            intersection_id: (
                intersection.green_time_limit,
                intersection.green_elapsed,
                intersection.is_yellow,
                intersection.pending_phase
            )
            for intersection_id, intersection in self.env.intersections.items()
        }

        with self.assertRaises(ValueError):
            self.env.step(actions)

        after = {
            intersection_id: (
                intersection.green_time_limit,
                intersection.green_elapsed,
                intersection.is_yellow,
                intersection.pending_phase
            )
            for intersection_id, intersection in self.env.intersections.items()
        }
        self.assertEqual(before, after)
        self.assertEqual(self.env.current_time, 0)
        self.assertEqual(self.env.episode_step, 0)

    def test_boolean_action_rejected_before_step(self):
        actions = self.get_keep_actions()
        actions["I3"] = True
        with self.assertRaises(ValueError):
            self.env.step(actions)
        self.assertEqual(self.env.current_time, 0)

    def test_float_action_rejected_before_step(self):
        actions = self.get_keep_actions()
        actions["I3"] = 1.0
        with self.assertRaises(TypeError):
            self.env.step(actions)
        self.assertEqual(self.env.current_time, 0)

    def test_full_episode_duration(self):
        actions = self.get_keep_actions()
        for _ in range(MAX_EPISODE_STEPS):
            _, _, terminated, truncated, info = self.env.step(actions)
        self.assertEqual(self.env.current_time, EPISODE_DURATION_SECONDS)
        self.assertTrue(self.env.episode_done)
        self.assertTrue(truncated)
        self.assertFalse(terminated)
        with self.assertRaises(RuntimeError):
            self.env.step(actions)

    def test_episode_average_queue_length(self):
        self.disable_random_traffic()
        self.env.intersections["I1"].add_vehicle(
            direction="east_west",
            arrival_time=0
        )
        _, _, _, _, info = self.env.step(self.get_keep_actions())
        metrics = info["network_metrics"]
        self.assertEqual(self.env.episode_queue_samples, 5)
        self.assertAlmostEqual(
            metrics["episode_average_queue_length"],
            0.25
        )
        self.assertAlmostEqual(
            metrics["episode_average_queue_by_intersection"]["I1"],
            1.0
        )

    def test_departure_waiting_time_metrics(self):
        self.disable_random_traffic()
        vehicle_id = "WAIT-001"
        self.env.vehicle_routes[vehicle_id] = ["I1", "I2"]
        intersection = self.env.intersections["I1"]
        intersection.current_phase = PHASE_EAST_WEST
        intersection.service_elapsed = VEHICLE_HEADWAY_SECONDS - 1
        intersection.add_vehicle(
            direction="east_west",
            arrival_time=0,
            vehicle_id=vehicle_id,
            destination="I2",
            next_hop="I2",
            spawn_time=0
        )
        self.env.generators["I1"].total_generated += 1
        _, _, _, _, info = self.env.step(self.get_keep_actions())
        metrics = info["network_metrics"]
        self.assertEqual(metrics["total_intersection_departures"], 1)
        self.assertAlmostEqual(
            metrics["total_waiting_time_at_departures"],
            1.0
        )
        self.assertAlmostEqual(metrics["average_waiting_time"], 1.0)

    def test_waiting_delta(self):
        self.disable_random_traffic()
        self.env.intersections["I1"].add_vehicle(
            direction="east_west",
            arrival_time=0
        )
        self.env.step(self.get_keep_actions())
        self.assertAlmostEqual(
            self.env.last_waiting_delta_by_intersection["I1"],
            1.0
        )

    def test_waiting_delta_clipping(self):
        self.disable_random_traffic()
        self.env.current_time = 1000
        self.env.intersections["I1"].add_vehicle(
            direction="east_west",
            arrival_time=0
        )
        self.env.step(self.get_keep_actions())
        self.assertEqual(
            self.env.last_waiting_delta_by_intersection["I1"],
            100.0
        )

    def test_vehicle_transfer_between_intersections(self):
        self.disable_random_traffic()
        vehicle_id = "TEST-001"
        self.env.vehicle_routes[vehicle_id] = [
            "I1",
            "I2",
            "I4",
            "I3"
        ]
        first_intersection = self.env.intersections["I1"]
        first_intersection.current_phase = PHASE_EAST_WEST
        first_intersection.service_elapsed = VEHICLE_HEADWAY_SECONDS - 1
        first_intersection.add_vehicle(
            direction="east_west",
            arrival_time=0,
            vehicle_id=vehicle_id,
            destination="I3",
            next_hop="I2",
            spawn_time=0
        )
        self.env.generators["I1"].total_generated += 1
        self.env.steps_per_decision = 3
        self.env.step(self.get_keep_actions())
        fourth_intersection = self.env.intersections["I4"]
        self.assertEqual(
            fourth_intersection.get_queue_length("east_west"),
            1
        )
        vehicle = fourth_intersection.queues["east_west"][0]
        self.assertEqual(vehicle["vehicle_id"], vehicle_id)
        self.assertEqual(vehicle["destination"], "I3")
        self.assertEqual(vehicle["next_hop"], "I3")
        self.assertEqual(
            self.env.intersections["I2"].total_vehicles_passed,
            1
        )
        self.assertIn(vehicle_id, self.env.vehicle_routes)

    def test_vehicle_destination_arrival(self):
        self.disable_random_traffic()
        vehicle_id = "TEST-002"
        self.env.vehicle_routes[vehicle_id] = ["I1", "I2", "I4"]
        first_intersection = self.env.intersections["I1"]
        first_intersection.current_phase = PHASE_EAST_WEST
        first_intersection.service_elapsed = VEHICLE_HEADWAY_SECONDS - 1
        first_intersection.add_vehicle(
            direction="east_west",
            arrival_time=0,
            vehicle_id=vehicle_id,
            destination="I4",
            next_hop="I2",
            spawn_time=0
        )
        self.env.generators["I1"].total_generated += 1
        _, _, _, _, info = self.env.step(self.get_keep_actions())
        metrics = info["network_metrics"]
        self.assertEqual(metrics["total_vehicles_arrived"], 1)
        self.assertNotIn(vehicle_id, self.env.vehicle_routes)
        self.assertEqual(
            self.env.intersections["I2"].get_queue_length("north_south"),
            0
        )
        self.assertEqual(metrics["total_vehicles_generated"], 1)
        self.assertEqual(metrics["vehicle_balance"], 0)
        self.assertAlmostEqual(metrics["average_trip_time"], 3.0)
        self.assertAlmostEqual(metrics["average_waiting_time"], 1.5)
        self.assertEqual(
            info["vehicles_arrived_by_intersection"]["I2"],
            1
        )

    def test_vehicle_arrival_reward(self):
        self.disable_random_traffic()
        vehicle_id = "TEST-003"
        self.env.vehicle_routes[vehicle_id] = ["I1", "I2"]
        intersection = self.env.intersections["I1"]
        intersection.current_phase = PHASE_EAST_WEST
        intersection.service_elapsed = VEHICLE_HEADWAY_SECONDS - 1
        intersection.add_vehicle(
            direction="east_west",
            arrival_time=0,
            vehicle_id=vehicle_id,
            destination="I2",
            next_hop="I2",
            spawn_time=0
        )
        self.env.generators["I1"].total_generated += 1
        _, rewards, _, _, info = self.env.step(self.get_keep_actions())
        arrival_bonus = REWARD_WEIGHTS["vehicles_arrived"]
        self.assertGreaterEqual(rewards["I1"], arrival_bonus)
        self.assertEqual(info["network_metrics"]["total_vehicles_arrived"], 1)

    def test_vehicle_balance(self):
        self.disable_random_traffic()
        self.env.intersections["I1"].add_vehicle(
            direction="east_west",
            arrival_time=0
        )
        self.env.generators["I1"].total_generated += 1
        metrics = self.env.get_metrics()
        self.assertEqual(metrics["vehicle_balance"], 0)

    def test_generated_vehicle_route_is_validated(self):
        self.env.generators["I1"].last_generated_vehicles = [{
            "vehicle_id": "BAD-ROUTE",
            "route": ["I1", "I4"],
            "destination": "I4",
            "next_hop": "I4"
        }]
        with self.assertRaises(RuntimeError):
            self.env._register_generated_vehicles("I1")

    def test_duplicate_generated_vehicle_id_rejected(self):
        vehicle = {
            "vehicle_id": "DUPLICATE-001",
            "route": ["I1", "I2"],
            "destination": "I2",
            "next_hop": "I2"
        }
        self.env.generators["I1"].last_generated_vehicles = [vehicle]
        self.env._register_generated_vehicles("I1")
        with self.assertRaises(RuntimeError):
            self.env._register_generated_vehicles("I1")

    def test_reset_clears_episode_metrics(self):
        self.env.total_vehicles_arrived = 5
        self.env.total_trip_time = 100
        self.env.total_waiting_time_at_departures = 50
        self.env.episode_queue_length_sum = 100
        self.env.episode_queue_samples = 10
        self.env.vehicle_routes["TEST"] = ["I1", "I2"]
        self.env.reset()
        self.assertEqual(self.env.total_vehicles_arrived, 0)
        self.assertEqual(self.env.total_trip_time, 0)
        self.assertEqual(self.env.total_waiting_time_at_departures, 0)
        self.assertEqual(self.env.episode_queue_length_sum, 0)
        self.assertEqual(self.env.episode_queue_samples, 0)
        self.assertEqual(self.env.vehicle_routes, {})
        for generator in self.env.generators.values():
            self.assertEqual(generator.total_generated, 0)


class TestFixedTimeAgent(unittest.TestCase):
    def setUp(self):
        self.env = TrafficSignalEnv(traffic_level="low")
        self.agent = FixedTimeAgent(green_time=30)

    def test_fixed_time_inherits_base_agent(self):
        self.assertIsInstance(self.agent, BaseAgent)

    def test_fixed_time_action_selection(self):
        observation = (0,) * STATE_DIM
        self.assertEqual(
            self.agent.select_action(observation),
            ACTION_KEEP
        )

    def test_fixed_time_actions(self):
        actions = self.agent.get_actions(self.env)
        self.assertEqual(set(actions.keys()), set(INTERSECTION_IDS))
        for action in actions.values():
            self.assertEqual(action, ACTION_KEEP)
        for intersection in self.env.intersections.values():
            self.assertEqual(intersection.green_time_limit, 30)

    def test_fixed_time_configuration(self):
        configuration = self.agent.get_configuration()
        self.assertEqual(configuration["controller"], "Fixed-Time")
        self.assertEqual(configuration["green_time_seconds"], 30)
        self.assertEqual(
            configuration["yellow_time_seconds"],
            YELLOW_TIME_SECONDS
        )
        self.assertEqual(configuration["state_dim"], STATE_DIM)
        self.assertEqual(configuration["action_dim"], ACTION_DIM)

    def test_invalid_green_time(self):
        with self.assertRaises(ValueError):
            FixedTimeAgent(green_time=5)
        with self.assertRaises(ValueError):
            FixedTimeAgent(green_time=50)

    def test_boolean_green_time_rejected(self):
        with self.assertRaises(TypeError):
            FixedTimeAgent(green_time=True)

    def test_float_green_time_rejected(self):
        with self.assertRaises(TypeError):
            FixedTimeAgent(green_time=30.0)

    def test_green_time_not_changed_during_yellow(self):
        intersection = self.env.intersections["I1"]
        intersection.is_yellow = True
        intersection.green_time_limit = 15
        self.agent.get_actions(self.env)
        self.assertEqual(intersection.green_time_limit, 15)

    def test_fixed_time_cycle_duration(self):
        steps = FIXED_GREEN_TIME_SECONDS // DECISION_INTERVAL_SECONDS
        for _ in range(steps):
            actions = self.agent.get_actions(self.env)
            self.env.step(actions)
        intersection = self.env.intersections["I1"]
        self.assertTrue(intersection.is_yellow)
        self.assertEqual(
            intersection.green_elapsed,
            FIXED_GREEN_TIME_SECONDS
        )
        self.assertEqual(
            intersection.yellow_remaining,
            YELLOW_TIME_SECONDS
        )
        actions = self.agent.get_actions(self.env)
        self.env.step(actions)
        self.assertFalse(intersection.is_yellow)
        self.assertEqual(intersection.current_phase, PHASE_EAST_WEST)
        self.assertEqual(
            intersection.green_elapsed,
            DECISION_INTERVAL_SECONDS - YELLOW_TIME_SECONDS
        )


class TestEpisodeRunner(unittest.TestCase):
    def setUp(self):
        self.env = TrafficSignalEnv(
            traffic_level="low",
            seed=42
        )

    def test_fixed_time_episode(self):
        agent = FixedTimeAgent()
        results = run_episode(
            env=self.env,
            controller=agent,
            seed=42,
            max_steps=3
        )
        self.assertEqual(results["episode_steps"], 3)
        self.assertEqual(len(results["reward_history"]), 3)
        self.assertEqual(len(results["metrics_history"]), 3)
        self.assertTrue(results["truncated"])
        self.assertIn(
            "total_vehicles_generated",
            results["network_metrics"]
        )

    def test_multi_agent_episode(self):
        agents = {
            intersection_id: TestableAgent()
            for intersection_id in INTERSECTION_IDS
        }
        results = run_episode(
            env=self.env,
            controller=agents,
            seed=42,
            max_steps=2
        )
        self.assertEqual(results["episode_steps"], 2)
        for agent in agents.values():
            self.assertEqual(agent.update_calls, 2)
            self.assertEqual(agent.reset_calls, 1)
            self.assertEqual(agent.done_values, [False, True])

    def test_episode_reward_aggregation(self):
        agents = {
            intersection_id: TestableAgent()
            for intersection_id in INTERSECTION_IDS
        }
        results = run_episode(
            env=self.env,
            controller=agents,
            seed=42,
            max_steps=2
        )
        self.assertAlmostEqual(
            results["episode_reward"],
            sum(results["reward_history"])
        )
        self.assertAlmostEqual(
            results["average_episode_reward"],
            results["episode_reward"] / results["episode_steps"]
        )

    def test_single_controller_reset_called(self):
        agent = FixedTimeAgent()
        reset_calls = []
        original_reset = agent.reset

        def tracked_reset():
            reset_calls.append(True)
            original_reset()

        agent.reset = tracked_reset
        run_episode(
            env=self.env,
            controller=agent,
            seed=42,
            max_steps=1
        )
        self.assertEqual(len(reset_calls), 1)

    def test_invalid_agent_mapping(self):
        agents = {"I1": TestableAgent()}
        with self.assertRaises(ValueError):
            run_episode(
                env=self.env,
                controller=agents,
                max_steps=2
            )

    def test_agent_without_select_action_rejected(self):
        agents = {
            intersection_id: object()
            for intersection_id in INTERSECTION_IDS
        }
        with self.assertRaises(TypeError):
            run_episode(
                env=self.env,
                controller=agents,
                max_steps=2
            )

    def test_controller_without_get_actions_rejected(self):
        with self.assertRaises(TypeError):
            run_episode(
                env=self.env,
                controller=object(),
                max_steps=2
            )

    def test_invalid_max_steps(self):
        agent = FixedTimeAgent()
        with self.assertRaises(ValueError):
            run_episode(
                env=self.env,
                controller=agent,
                max_steps=0
            )

    def test_boolean_max_steps_rejected(self):
        with self.assertRaises(TypeError):
            run_episode(
                env=self.env,
                controller=FixedTimeAgent(),
                max_steps=True
            )

    def test_float_max_steps_rejected(self):
        with self.assertRaises(TypeError):
            run_episode(
                env=self.env,
                controller=FixedTimeAgent(),
                max_steps=2.5
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
