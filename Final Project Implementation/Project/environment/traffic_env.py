from collections.abc import Mapping
from operator import index

from config import (
    INTERSECTION_IDS,
    NUM_INTERSECTIONS,
    DIRECTIONS,
    SIMULATION_STEP_SECONDS,
    DECISION_INTERVAL_SECONDS,
    EPISODE_DURATION_SECONDS,
    MAX_EPISODE_STEPS,
    RANDOM_SEED,
    STATE_DIM,
    REWARD_WEIGHTS,
    ALL_TRAFFIC_LEVELS,
    ACTION_NAMES
)

from environment.intersection import Intersection
from environment.traffic_generator import TrafficGenerator
from environment.road_network import RoadNetwork


MAX_WAITING_DELTA_PER_SECOND = 100.0


class TrafficSignalEnv:
    def __init__(self, traffic_level="medium", seed=RANDOM_SEED):
        if SIMULATION_STEP_SECONDS <= 0 or DECISION_INTERVAL_SECONDS <= 0:
            raise ValueError("Simulation and decision intervals must be positive")

        if DECISION_INTERVAL_SECONDS % SIMULATION_STEP_SECONDS != 0:
            raise ValueError("Decision interval must be divisible by simulation step")

        if EPISODE_DURATION_SECONDS % DECISION_INTERVAL_SECONDS != 0:
            raise ValueError("Episode duration must be divisible by decision interval")

        if MAX_EPISODE_STEPS * DECISION_INTERVAL_SECONDS != EPISODE_DURATION_SECONDS:
            raise ValueError("Maximum episode steps do not match episode duration")

        if traffic_level not in ALL_TRAFFIC_LEVELS:
            raise ValueError(f"Invalid traffic level: {traffic_level}")

        self.traffic_level = traffic_level
        self.seed = self._validate_seed(seed)

        self.steps_per_decision = (
            DECISION_INTERVAL_SECONDS // SIMULATION_STEP_SECONDS
        )

        self.interval_duration = (
            self.steps_per_decision * SIMULATION_STEP_SECONDS
        )

        self.road_network = RoadNetwork()

        self.intersections = {
            intersection_id: Intersection(intersection_id)
            for intersection_id in INTERSECTION_IDS
        }

        self.generators = {}

        self.reset()

    @staticmethod
    def _validate_seed(seed):
        if isinstance(seed, bool):
            raise TypeError("Seed must be an integer")

        try:
            return index(seed)
        except TypeError as error:
            raise TypeError("Seed must be an integer") from error

    def reset(self, seed=None, traffic_level=None):
        new_seed = self.seed if seed is None else self._validate_seed(seed)

        new_traffic_level = (
            self.traffic_level if traffic_level is None else traffic_level
        )

        if new_traffic_level not in ALL_TRAFFIC_LEVELS:
            raise ValueError(f"Invalid traffic level: {new_traffic_level}")

        self.seed = new_seed
        self.traffic_level = new_traffic_level

        self.current_time = 0
        self.episode_step = 0
        self.episode_done = False

        self.total_vehicles_arrived = 0
        self.total_trip_time = 0.0

        self.total_waiting_time_at_departures = 0.0
        self.total_intersection_departures = 0

        self.total_arrived_by_intersection = {
            intersection_id: 0
            for intersection_id in INTERSECTION_IDS
        }

        self.departures_by_intersection = {
            intersection_id: 0
            for intersection_id in INTERSECTION_IDS
        }

        self.waiting_time_by_intersection = {
            intersection_id: 0.0
            for intersection_id in INTERSECTION_IDS
        }

        self.previous_waiting_by_intersection = {
            intersection_id: 0.0
            for intersection_id in INTERSECTION_IDS
        }

        self.last_waiting_delta_by_intersection = {
            intersection_id: 0.0
            for intersection_id in INTERSECTION_IDS
        }

        self.episode_queue_length_sum = 0.0
        self.episode_queue_samples = 0

        self.episode_queue_length_sum_by_intersection = {
            intersection_id: 0.0
            for intersection_id in INTERSECTION_IDS
        }

        self.vehicle_routes = {}
        self.generators = {}

        for index_value, intersection_id in enumerate(INTERSECTION_IDS):
            self.intersections[intersection_id].reset()

            self.generators[intersection_id] = TrafficGenerator(
                traffic_level=self.traffic_level,
                seed=self.seed * 10 + index_value,
                road_network=self.road_network
            )

        observations = self.get_observations()

        info = {
            "traffic_level": self.traffic_level,
            "simulation_time": self.current_time,
            "network_metrics": self.get_metrics()
        }

        return observations, info

    def get_neighbor_queue_pressure(self, intersection_id): # Agents' interaction and decision-making 
        neighbors = self.road_network.get_neighbors(intersection_id)

        if not neighbors:
            return 0.0

        total_queue = sum(
            sum(
                self.intersections[neighbor].get_queue_length(direction)
                for direction in DIRECTIONS
            )
            for neighbor in neighbors
        )

        return total_queue / len(neighbors)

    def get_observations(self):
        observations = {}

        for intersection_id, intersection in self.intersections.items():
            neighbor_pressure = self.get_neighbor_queue_pressure(
                intersection_id
            )

            state = intersection.get_state_vector(
                self.current_time,
                neighbor_pressure
            )

            if len(state) != STATE_DIM:
                raise ValueError(
                    f"Expected {STATE_DIM} state features, "
                    f"received {len(state)} for {intersection_id}"
                )

            observations[intersection_id] = state

        return observations

    def _register_generated_vehicles(self, intersection_id):
        generator = self.generators[intersection_id]

        for vehicle in generator.last_generated_vehicles:
            vehicle_id = vehicle["vehicle_id"]
            route = vehicle["route"]

            if vehicle_id in self.vehicle_routes:
                raise RuntimeError(
                    f"Duplicate vehicle ID detected: {vehicle_id}"
                )

            if (
                not route
                or not self.road_network.validate_route(route)
                or route[0] != intersection_id
                or route[-1] != vehicle["destination"]
                or route[1] != vehicle["next_hop"]
            ):
                raise RuntimeError(
                    f"Invalid generated route for vehicle {vehicle_id}"
                )

            self.vehicle_routes[vehicle_id] = list(route)

    def _transfer_vehicle(self, source_intersection, vehicle, arrival_time):
        vehicle_id = vehicle["vehicle_id"]
        destination = vehicle["destination"]
        route = self.vehicle_routes.get(vehicle_id)

        if route is None:
            raise RuntimeError(
                f"Missing route for vehicle {vehicle_id}"
            )

        if not self.road_network.validate_route(route):
            raise RuntimeError(
                f"Invalid registered route for vehicle {vehicle_id}"
            )

        if route[-1] != destination:
            raise RuntimeError(
                f"Vehicle {vehicle_id} has an inconsistent destination"
            )

        if source_intersection not in route:
            raise RuntimeError(
                f"Vehicle {vehicle_id} is not on its registered route"
            )

        route_index = route.index(source_intersection)

        if route_index + 1 >= len(route):
            raise RuntimeError(
                f"Vehicle {vehicle_id} has an invalid route"
            )

        next_hop = route[route_index + 1]

        if vehicle["next_hop"] != next_hop:
            raise RuntimeError(
                f"Vehicle {vehicle_id} has an inconsistent next hop"
            )

        if arrival_time < vehicle["arrival_time"]:
            raise RuntimeError(
                f"Vehicle {vehicle_id} has an invalid departure time"
            )

        departure_waiting_time = (
            arrival_time - vehicle["arrival_time"]
        )

        self.total_waiting_time_at_departures += departure_waiting_time
        self.total_intersection_departures += 1

        self.waiting_time_by_intersection[source_intersection] += (
            departure_waiting_time
        )

        self.departures_by_intersection[source_intersection] += 1

        if next_hop == destination:
            self.total_vehicles_arrived += 1

            self.total_trip_time += (
                arrival_time - vehicle["spawn_time"]
            )

            self.total_arrived_by_intersection[source_intersection] += 1

            del self.vehicle_routes[vehicle_id]

            return True

        if route_index + 2 >= len(route):
            raise RuntimeError(
                f"Vehicle {vehicle_id} has an incomplete route"
            )

        following_hop = route[route_index + 2]

        direction = self.road_network.get_connection_direction(
            next_hop,
            following_hop
        )

        self.intersections[next_hop].add_vehicle(
            direction=direction,
            arrival_time=arrival_time,
            vehicle_id=vehicle_id,
            destination=destination,
            next_hop=following_hop,
            spawn_time=vehicle["spawn_time"]
        )

        return False

    def _record_episode_queue_metrics(self):
        total_queue = 0

        for intersection_id, intersection in self.intersections.items():
            queue_length = sum(
                intersection.get_queue_length(direction)
                for direction in DIRECTIONS
            )

            total_queue += queue_length

            self.episode_queue_length_sum_by_intersection[
                intersection_id
            ] += queue_length

        self.episode_queue_length_sum += (
            total_queue / NUM_INTERSECTIONS
        )

        self.episode_queue_samples += 1

    def get_metrics(self):
        intersection_metrics = {
            intersection_id: intersection.get_metrics(self.current_time)
            for intersection_id, intersection in self.intersections.items()
        }

        total_queue = sum(
            metrics["total_queue_length"]
            for metrics in intersection_metrics.values()
        )

        current_waiting_time = sum(
            metrics["total_waiting_time"]
            for metrics in intersection_metrics.values()
        )

        total_vehicles_passed = sum(
            metrics["vehicles_passed"]
            for metrics in intersection_metrics.values()
        )

        total_vehicles_generated = sum(
            generator.get_statistics()["total_generated"]
            for generator in self.generators.values()
        )

        average_trip_time = (
            self.total_trip_time / self.total_vehicles_arrived
            if self.total_vehicles_arrived > 0 else 0.0
        )

        average_waiting_time = (
            self.total_waiting_time_at_departures
            / self.total_intersection_departures
            if self.total_intersection_departures > 0 else 0.0
        )

        current_average_waiting_time = (
            current_waiting_time / total_queue
            if total_queue > 0 else 0.0
        )

        current_average_queue_length = (
            total_queue / NUM_INTERSECTIONS
        )

        episode_average_queue_length = (
            self.episode_queue_length_sum / self.episode_queue_samples
            if self.episode_queue_samples > 0 else 0.0
        )

        episode_average_queue_by_intersection = {}

        for intersection_id in INTERSECTION_IDS:
            queue_average = (
                self.episode_queue_length_sum_by_intersection[intersection_id]
                / self.episode_queue_samples
                if self.episode_queue_samples > 0 else 0.0
            )

            episode_average_queue_by_intersection[
                intersection_id
            ] = queue_average

            intersection_metrics[
                intersection_id
            ]["episode_average_queue_length"] = queue_average

            departures = self.departures_by_intersection[intersection_id]

            intersection_metrics[
                intersection_id
            ]["average_completed_waiting_time"] = (
                self.waiting_time_by_intersection[intersection_id] / departures
                if departures > 0 else 0.0
            )

            intersection_metrics[
                intersection_id
            ]["completed_vehicle_departures"] = departures

        return {
            "total_queue_length": total_queue,
            "average_queue_length": episode_average_queue_length,
            "episode_average_queue_length": episode_average_queue_length,
            "current_average_queue_length": current_average_queue_length,
            "episode_average_queue_by_intersection": (
                episode_average_queue_by_intersection
            ),
            "total_waiting_time": current_waiting_time,
            "current_average_waiting_time": current_average_waiting_time,
            "average_waiting_time": average_waiting_time,
            "total_waiting_time_at_departures": (
                self.total_waiting_time_at_departures
            ),
            "total_intersection_departures": (
                self.total_intersection_departures
            ),
            "total_vehicles_generated": total_vehicles_generated,
            "total_vehicles_passed": total_vehicles_passed,
            "total_vehicles_arrived": self.total_vehicles_arrived,
            "total_vehicles_in_network": total_queue,
            "average_trip_time": average_trip_time,
            "total_trip_time": self.total_trip_time,
            "vehicle_balance": (
                total_vehicles_generated
                - self.total_vehicles_arrived
                - total_queue
            ),
            "arrived_by_intersection": (
                self.total_arrived_by_intersection.copy()
            ),
            "departures_by_intersection": (
                self.departures_by_intersection.copy()
            ),
            "intersections": intersection_metrics
        }

    def calculate_rewards(self, vehicles_passed, vehicles_arrived=None):
        if not isinstance(vehicles_passed, Mapping):
            raise TypeError("Vehicles passed must be provided as a mapping")

        expected_ids = set(INTERSECTION_IDS)

        if set(vehicles_passed.keys()) != expected_ids:
            raise ValueError("Invalid vehicles passed data")

        if vehicles_arrived is None:
            vehicles_arrived = {
                intersection_id: 0
                for intersection_id in INTERSECTION_IDS
            }

        if not isinstance(vehicles_arrived, Mapping):
            raise TypeError("Vehicles arrived must be provided as a mapping")

        if set(vehicles_arrived.keys()) != expected_ids:
            raise ValueError("Invalid vehicles arrived data")

        rewards = {}
        waiting_deltas = {}

        for intersection_id, intersection in self.intersections.items():
            metrics = intersection.get_metrics(self.current_time)

            neighbor_pressure = self.get_neighbor_queue_pressure(
                intersection_id
            )

            current_waiting = intersection.get_total_waiting_time(
                self.current_time
            )

            previous_waiting = self.previous_waiting_by_intersection[
                intersection_id
            ]

            waiting_delta = (
                current_waiting - previous_waiting
            ) / self.interval_duration

            waiting_delta = max(
                -MAX_WAITING_DELTA_PER_SECOND,
                min(MAX_WAITING_DELTA_PER_SECOND, waiting_delta)
            )

            self.previous_waiting_by_intersection[
                intersection_id
            ] = current_waiting

            waiting_deltas[intersection_id] = waiting_delta

            reward = (
                -REWARD_WEIGHTS["queue_length"]
                * metrics["total_queue_length"]

                -REWARD_WEIGHTS["waiting_time"]
                * waiting_delta

                +REWARD_WEIGHTS["vehicles_passed"]
                * vehicles_passed[intersection_id]

                -REWARD_WEIGHTS["neighbor_queue"]
                * neighbor_pressure / (1 + neighbor_pressure)

                +REWARD_WEIGHTS["vehicles_arrived"]
                * vehicles_arrived[intersection_id]
            )

            rewards[intersection_id] = reward

        self.last_waiting_delta_by_intersection = waiting_deltas.copy()

        return rewards

    def _validate_actions(self, actions):
        if not isinstance(actions, Mapping):
            raise TypeError("Actions must be provided as a mapping")

        expected_ids = set(INTERSECTION_IDS)

        if set(actions.keys()) != expected_ids:
            raise ValueError(
                f"Expected actions for {expected_ids}, "
                f"received {set(actions.keys())}"
            )

        normalized_actions = {}

        for intersection_id in INTERSECTION_IDS:
            action = actions[intersection_id]

            if isinstance(action, bool):
                raise ValueError(f"Invalid action for {intersection_id}")

            try:
                action = index(action)
            except TypeError as error:
                raise TypeError(
                    f"Action for {intersection_id} must be an integer"
                ) from error

            if action not in ACTION_NAMES:
                raise ValueError(
                    f"Invalid action {action} for {intersection_id}"
                )

            normalized_actions[intersection_id] = action

        return normalized_actions

    def step(self, actions):
        if self.episode_done:
            raise RuntimeError("Episode is finished. Call reset() first.")

        normalized_actions = self._validate_actions(actions)

        actions_applied = {}

        for intersection_id in INTERSECTION_IDS:
            applied = self.intersections[intersection_id].apply_action(
                normalized_actions[intersection_id]
            )

            actions_applied[intersection_id] = applied

        vehicles_passed = {
            intersection_id: 0
            for intersection_id in INTERSECTION_IDS
        }

        vehicles_arrived = {
            intersection_id: 0
            for intersection_id in INTERSECTION_IDS
        }

        for _ in range(self.steps_per_decision):
            for intersection_id in INTERSECTION_IDS:
                self.generators[intersection_id].generate_traffic(
                    self.intersections[intersection_id],
                    self.current_time
                )

                self._register_generated_vehicles(intersection_id)

            departed_vehicles = []

            for intersection_id in INTERSECTION_IDS:
                intersection = self.intersections[intersection_id]

                passed = intersection.step()

                vehicles_passed[intersection_id] += passed

                vehicle = intersection.pop_departed_vehicle()

                if vehicle is not None:
                    departed_vehicles.append(
                        (intersection_id, vehicle)
                    )

            arrival_time = (
                self.current_time + SIMULATION_STEP_SECONDS
            )

            for source_intersection, vehicle in departed_vehicles:
                arrived = self._transfer_vehicle(
                    source_intersection,
                    vehicle,
                    arrival_time
                )

                if arrived:
                    vehicles_arrived[source_intersection] += 1

            self.current_time += SIMULATION_STEP_SECONDS

            self._record_episode_queue_metrics()

        self.episode_step += 1

        self.episode_done = (
            self.episode_step >= MAX_EPISODE_STEPS
        )

        observations = self.get_observations()

        rewards = self.calculate_rewards(
            vehicles_passed,
            vehicles_arrived
        )

        terminated = False
        truncated = self.episode_done

        info = {
            "simulation_time": self.current_time,
            "episode_step": self.episode_step,
            "traffic_level": self.traffic_level,
            "actions": normalized_actions.copy(),
            "actions_applied": actions_applied,
            "vehicles_passed_by_intersection": vehicles_passed,
            "vehicles_arrived_by_intersection": vehicles_arrived,
            "waiting_delta_by_intersection": (
                self.last_waiting_delta_by_intersection.copy()
            ),
            "network_metrics": self.get_metrics()
        }

        return (
            observations,
            rewards,
            terminated,
            truncated,
            info
        )
