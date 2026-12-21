import random

from config import (
    RANDOM_SEED,
    ALL_TRAFFIC_LEVELS,
    ARRIVAL_PROBABILITIES,
    DIRECTIONS,
    INTERSECTION_IDS
)

from environment.road_network import RoadNetwork


class TrafficGenerator:
    def __init__(
        self,
        traffic_level="medium",
        seed=RANDOM_SEED,
        road_network=None
    ):
        if traffic_level not in ALL_TRAFFIC_LEVELS:
            raise ValueError(f"Invalid traffic level: {traffic_level}")

        self.traffic_level = traffic_level
        self.seed = seed
        self.random = random.Random(seed)

        self.road_network = (
            RoadNetwork() if road_network is None else road_network
        )

        self.total_generated = 0
        self.vehicle_counter = 0

        self.generated_by_direction = {
            direction: 0 for direction in DIRECTIONS
        }

        self.generated_by_destination = {
            intersection_id: 0
            for intersection_id in INTERSECTION_IDS
        }

        self.last_generated_vehicles = []

    def set_traffic_level(self, traffic_level):
        if traffic_level not in ALL_TRAFFIC_LEVELS:
            raise ValueError(f"Invalid traffic level: {traffic_level}")

        self.traffic_level = traffic_level

    def get_arrival_probability(self):
        return ARRIVAL_PROBABILITIES[self.traffic_level]

    def _get_route_options(self, source, direction):
        route_options = []

        for next_hop in self.road_network.get_neighbors(source):
            road_direction = self.road_network.get_connection_direction(
                source,
                next_hop
            )

            if road_direction != direction:
                continue

            for destination in INTERSECTION_IDS:
                if destination == source:
                    continue

                route = self.road_network.get_shortest_path(
                    source,
                    destination,
                    first_hop=next_hop
                )

                if route and len(route) >= 2:
                    route_options.append({
                        "destination": destination,
                        "next_hop": route[1],
                        "route": route
                    })

        return route_options

    def _generate_vehicle(self, intersection, direction, current_time):
        source = intersection.intersection_id

        route_options = self._get_route_options(
            source,
            direction
        )

        if not route_options:
            return None

        selected_route = self.random.choice(route_options)

        self.vehicle_counter += 1

        vehicle_id = f"{source}-{self.vehicle_counter:06d}"

        vehicle = {
            "vehicle_id": vehicle_id,
            "source": source,
            "destination": selected_route["destination"],
            "next_hop": selected_route["next_hop"],
            "route": selected_route["route"],
            "direction": direction,
            "spawn_time": current_time
        }

        intersection.add_vehicle(
            direction=direction,
            arrival_time=current_time,
            vehicle_id=vehicle_id,
            destination=vehicle["destination"],
            next_hop=vehicle["next_hop"],
            spawn_time=current_time
        )

        self.total_generated += 1
        self.generated_by_direction[direction] += 1
        self.generated_by_destination[vehicle["destination"]] += 1

        self.last_generated_vehicles.append(vehicle)

        return vehicle

    def generate_traffic(self, intersection, current_time):
        if current_time < 0:
            raise ValueError("Current time cannot be negative")

        if intersection.intersection_id not in INTERSECTION_IDS:
            raise ValueError("Unknown intersection")

        generated = {
            direction: 0 for direction in DIRECTIONS
        }

        self.last_generated_vehicles = []

        arrival_probability = self.get_arrival_probability()

        for direction in DIRECTIONS:
            if self.random.random() < arrival_probability:
                vehicle = self._generate_vehicle(
                    intersection,
                    direction,
                    current_time
                )

                if vehicle is not None:
                    generated[direction] += 1

        return generated

    def get_statistics(self):
        return {
            "traffic_level": self.traffic_level,
            "arrival_probability": self.get_arrival_probability(),
            "total_generated": self.total_generated,
            "generated_by_direction": self.generated_by_direction.copy(),
            "generated_by_destination": self.generated_by_destination.copy()
        }

    def reset(self, seed=None):
        if seed is not None:
            self.seed = seed

        self.random = random.Random(self.seed)

        self.total_generated = 0
        self.vehicle_counter = 0

        self.generated_by_direction = {
            direction: 0 for direction in DIRECTIONS
        }

        self.generated_by_destination = {
            intersection_id: 0
            for intersection_id in INTERSECTION_IDS
        }

        self.last_generated_vehicles = []