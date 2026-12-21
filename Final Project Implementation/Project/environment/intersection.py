from collections import deque
from operator import index

from config import (
    INTERSECTION_IDS,
    DIRECTIONS,
    ROAD_CONNECTIONS,
    PHASE_NORTH_SOUTH,
    PHASE_EAST_WEST,
    PHASES,
    SIMULATION_STEP_SECONDS,
    MIN_GREEN_TIME_SECONDS,
    MAX_GREEN_TIME_SECONDS,
    GREEN_EXTENSION_SECONDS,
    YELLOW_TIME_SECONDS,
    VEHICLE_HEADWAY_SECONDS,
    ACTION_KEEP,
    ACTION_SWITCH,
    ACTION_EXTEND,
    ACTION_NAMES,
    STATE_FEATURES
)


class Intersection:
    def __init__(self, intersection_id):
        if intersection_id not in INTERSECTION_IDS:
            raise ValueError(f"Invalid intersection ID: {intersection_id}")

        self.intersection_id = intersection_id
        self.reset()

    def reset(self):
        self.queues = {
            direction: deque() for direction in DIRECTIONS
        }

        self.current_phase = PHASE_NORTH_SOUTH
        self.green_elapsed = 0
        self.green_time_limit = MIN_GREEN_TIME_SECONDS

        self.is_yellow = False
        self.yellow_remaining = 0
        self.pending_phase = None

        self.service_elapsed = 0
        self.total_vehicles_passed = 0

        self.vehicles_passed_by_direction = {
            direction: 0 for direction in DIRECTIONS
        }

        self.last_departed_vehicle = None

    def add_vehicle(
        self,
        direction,
        arrival_time,
        vehicle_id=None,
        destination=None,
        next_hop=None,
        spawn_time=None
    ):
        if direction not in DIRECTIONS:
            raise ValueError(f"Invalid traffic direction: {direction}")

        if arrival_time < 0:
            raise ValueError("Arrival time cannot be negative")

        if destination is not None:
            if destination not in INTERSECTION_IDS:
                raise ValueError(f"Invalid destination: {destination}")

            if destination == self.intersection_id:
                raise ValueError("Vehicle has already reached its destination")

            if next_hop is None:
                raise ValueError("Next hop is required when destination is provided")

        if next_hop is not None:
            if next_hop not in ROAD_CONNECTIONS[self.intersection_id]:
                raise ValueError(f"Invalid next hop: {next_hop}")

            expected_direction = ROAD_CONNECTIONS[self.intersection_id][next_hop]

            if direction != expected_direction:
                raise ValueError(
                    f"Traffic direction does not match the road to {next_hop}"
                )

        if spawn_time is None:
            spawn_time = arrival_time

        if spawn_time < 0 or spawn_time > arrival_time:
            raise ValueError("Invalid vehicle spawn time")

        vehicle = {
            "vehicle_id": vehicle_id,
            "arrival_time": arrival_time,
            "spawn_time": spawn_time,
            "destination": destination,
            "next_hop": next_hop
        }

        self.queues[direction].append(vehicle)

    def get_queue_length(self, direction):
        if direction not in DIRECTIONS:
            raise ValueError(f"Invalid traffic direction: {direction}")

        return len(self.queues[direction])

    def get_average_waiting_time(self, direction, current_time):
        if direction not in DIRECTIONS:
            raise ValueError(f"Invalid traffic direction: {direction}")

        queue = self.queues[direction]

        if not queue:
            return 0.0

        waiting_times = [
            current_time - vehicle["arrival_time"]
            for vehicle in queue
        ]

        return sum(waiting_times) / len(waiting_times)

    def get_total_waiting_time(self, current_time):
        total_waiting = 0.0

        for direction in DIRECTIONS:
            total_waiting += sum(
                current_time - vehicle["arrival_time"]
                for vehicle in self.queues[direction]
            )

        return total_waiting

    def get_state(self, current_time, neighbor_queue_pressure=0.0):
        return {
            "queue_north_south": self.get_queue_length("north_south"),
            "queue_east_west": self.get_queue_length("east_west"),
            "waiting_north_south": self.get_average_waiting_time(
                "north_south", current_time
            ),
            "waiting_east_west": self.get_average_waiting_time(
                "east_west", current_time
            ),
            "current_phase": self.current_phase,
            "is_yellow": int(self.is_yellow),
            "green_elapsed": self.green_elapsed,
            "neighbor_queue_pressure": neighbor_queue_pressure
        }

    def get_state_vector(self, current_time, neighbor_queue_pressure=0.0):
        state = self.get_state(
            current_time,
            neighbor_queue_pressure
        )

        return tuple(
            state[feature] for feature in STATE_FEATURES
        )

    def _start_yellow(self):
        if self.is_yellow:
            return False

        self.is_yellow = True
        self.yellow_remaining = YELLOW_TIME_SECONDS

        if self.current_phase == PHASE_NORTH_SOUTH:
            self.pending_phase = PHASE_EAST_WEST
        else:
            self.pending_phase = PHASE_NORTH_SOUTH

        self.service_elapsed = 0

        return True

    def _finish_yellow(self):
        self.current_phase = self.pending_phase
        self.pending_phase = None

        self.is_yellow = False
        self.yellow_remaining = 0

        self.green_elapsed = 0
        self.green_time_limit = MIN_GREEN_TIME_SECONDS
        self.service_elapsed = 0

    def apply_action(self, action):
        if isinstance(action, bool):
            raise ValueError(f"Invalid action: {action}")

        try:
            action = index(action)
        except TypeError as error:
            raise TypeError("Action must be an integer") from error

        if action not in ACTION_NAMES:
            raise ValueError(f"Invalid action: {action}")

        if self.is_yellow:
            return False

        if action == ACTION_KEEP:
            return True

        if action == ACTION_SWITCH:
            if self.green_elapsed < MIN_GREEN_TIME_SECONDS:
                return False

            return self._start_yellow()

        if action == ACTION_EXTEND:
            if self.green_time_limit >= MAX_GREEN_TIME_SECONDS:
                return False

            self.green_time_limit = min(
                self.green_time_limit + GREEN_EXTENSION_SECONDS,
                MAX_GREEN_TIME_SECONDS
            )

            return True

        return False

    def step(self):
        vehicles_passed = 0
        self.last_departed_vehicle = None

        if self.is_yellow:
            self.yellow_remaining = max(
                0,
                self.yellow_remaining - SIMULATION_STEP_SECONDS
            )

            if self.yellow_remaining == 0:
                self._finish_yellow()

            return vehicles_passed

        self.green_elapsed += SIMULATION_STEP_SECONDS

        active_direction = PHASES[self.current_phase]
        active_queue = self.queues[active_direction]

        if active_queue:
            self.service_elapsed += SIMULATION_STEP_SECONDS

            if self.service_elapsed >= VEHICLE_HEADWAY_SECONDS:
                self.last_departed_vehicle = active_queue.popleft()

                self.total_vehicles_passed += 1
                self.vehicles_passed_by_direction[active_direction] += 1

                vehicles_passed = 1
                self.service_elapsed = 0
        else:
            self.service_elapsed = 0

        if self.green_elapsed >= self.green_time_limit:
            self._start_yellow()

        return vehicles_passed

    def pop_departed_vehicle(self):
        vehicle = self.last_departed_vehicle
        self.last_departed_vehicle = None
        return vehicle

    def get_metrics(self, current_time):
        queue_north_south = self.get_queue_length("north_south")
        queue_east_west = self.get_queue_length("east_west")

        total_queue = queue_north_south + queue_east_west

        total_waiting = self.get_total_waiting_time(current_time)

        average_waiting = (
            total_waiting / total_queue
            if total_queue > 0 else 0.0
        )

        return {
            "intersection_id": self.intersection_id,
            "queue_north_south": queue_north_south,
            "queue_east_west": queue_east_west,
            "total_queue_length": total_queue,
            "average_waiting_time": average_waiting,
            "total_waiting_time": total_waiting,
            "vehicles_passed": self.total_vehicles_passed,
            "vehicles_passed_by_direction": self.vehicles_passed_by_direction.copy(),
            "current_phase": self.current_phase,
            "is_yellow": self.is_yellow,
            "yellow_remaining": self.yellow_remaining
        }