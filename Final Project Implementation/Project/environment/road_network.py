from collections import deque
from collections.abc import Mapping

from config import (
    INTERSECTION_IDS,
    DIRECTIONS,
    ROAD_CONNECTIONS
)


class RoadNetwork:
    def __init__(self, connections=None):
        source_connections = (
            ROAD_CONNECTIONS if connections is None else connections
        )

        if not isinstance(source_connections, Mapping):
            raise TypeError("Road connections must be a mapping")

        self.connections = {}

        for intersection_id, neighbors in source_connections.items():
            if not isinstance(neighbors, Mapping):
                raise TypeError(
                    f"Connections for {intersection_id} must be a mapping"
                )

            self.connections[intersection_id] = dict(neighbors)

        self._validate_network()

    def _validate_network(self):
        if set(self.connections.keys()) != set(INTERSECTION_IDS):
            raise ValueError("Road network must contain all intersections")

        for intersection_id, neighbors in self.connections.items():
            for neighbor, direction in neighbors.items():
                if neighbor not in INTERSECTION_IDS:
                    raise ValueError(f"Unknown intersection: {neighbor}")

                if neighbor == intersection_id:
                    raise ValueError("An intersection cannot connect to itself")

                if direction not in DIRECTIONS:
                    raise ValueError(f"Invalid road direction: {direction}")

                if intersection_id not in self.connections.get(neighbor, {}):
                    raise ValueError(
                        f"Connection between {intersection_id} and {neighbor} must be bidirectional"
                    )

                reverse_direction = self.connections[neighbor][intersection_id]

                if reverse_direction != direction:
                    raise ValueError(
                        f"Road direction mismatch between {intersection_id} and {neighbor}"
                    )

        self._validate_connectivity()

    def _validate_connectivity(self):
        start = INTERSECTION_IDS[0]

        visited = {start}
        queue = deque([start])

        while queue:
            current = queue.popleft()

            for neighbor in self.get_neighbors(current):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)

        if len(visited) != len(self.connections):
            disconnected = set(self.connections) - visited

            raise ValueError(
                f"Road network contains disconnected intersections: {disconnected}"
            )

    def get_neighbors(self, intersection_id):
        if intersection_id not in self.connections:
            raise ValueError(f"Unknown intersection: {intersection_id}")

        return tuple(self.connections[intersection_id].keys())

    def is_connected(self, source, destination):
        if source not in self.connections:
            return False

        return destination in self.connections[source]

    def get_connection_direction(self, source, destination):
        if not self.is_connected(source, destination):
            raise ValueError(
                f"No direct connection between {source} and {destination}"
            )

        return self.connections[source][destination]

    def get_shortest_path(self, source, destination, first_hop=None):
        if source not in self.connections:
            raise ValueError(f"Unknown source intersection: {source}")

        if destination not in self.connections:
            raise ValueError(f"Unknown destination intersection: {destination}")

        if source == destination:
            return [source]

        if first_hop is not None and not self.is_connected(source, first_hop):
            return None

        if first_hop is not None and first_hop == destination:
            return [source, destination]

        queue = deque()

        if first_hop is not None:
            queue.append([source, first_hop])
            visited = {source, first_hop}
        else:
            queue.append([source])
            visited = {source}

        while queue:
            path = queue.popleft()
            current = path[-1]

            if current == destination:
                return path

            for neighbor in self.get_neighbors(current):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(path + [neighbor])

        return None

    def get_next_hop(self, source, destination):
        path = self.get_shortest_path(source, destination)

        if path is None or len(path) < 2:
            return None

        return path[1]

    def get_route_direction(self, source, destination):
        return self.get_connection_direction(source, destination)

    def validate_route(self, route):
        if not route or len(route) < 2:
            return False

        if any(intersection not in self.connections for intersection in route):
            return False

        for index in range(len(route) - 1):
            if not self.is_connected(route[index], route[index + 1]):
                return False

        return True

    def get_route_directions(self, route):
        if not self.validate_route(route):
            raise ValueError("Invalid route")

        return [
            self.get_connection_direction(
                route[index],
                route[index + 1]
            )
            for index in range(len(route) - 1)
        ]

    def get_network_info(self):
        return {
            "total_intersections": len(self.connections),
            "total_road_connections": sum(
                len(neighbors)
                for neighbors in self.connections.values()
            ) // 2,
            "intersections": {
                intersection: list(neighbors.keys())
                for intersection, neighbors in self.connections.items()
            }
        }