from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR = RESULTS_DIR / "models"
LOGS_DIR = RESULTS_DIR / "logs"
FIGURES_DIR = RESULTS_DIR / "figures"

NETWORK_ROWS = 2
NETWORK_COLUMNS = 2
NUM_INTERSECTIONS = NETWORK_ROWS * NETWORK_COLUMNS
# Defining agents' roles and responsibilities 
INTERSECTION_IDS = ("I1", "I2", "I3", "I4")  # Implementation of at least two agents 

INTERSECTION_LAYOUT = (
    ("I1", "I2"),
    ("I3", "I4")
)

DIRECTIONS = ("north_south", "east_west")

ROAD_CONNECTIONS = {
    "I1": {
        "I2": "east_west",
        "I3": "north_south"
    },
    "I2": {
        "I1": "east_west",
        "I4": "north_south"
    },
    "I3": {
        "I1": "north_south",
        "I4": "east_west"
    },
    "I4": {
        "I2": "north_south",
        "I3": "east_west"
    }
}

INTERSECTION_NEIGHBORS = {
    intersection_id: tuple(connections.keys())
    for intersection_id, connections in ROAD_CONNECTIONS.items()
}

ROUTE_DESTINATIONS = {
    intersection_id: tuple(
        other_id
        for other_id in INTERSECTION_IDS
        if other_id != intersection_id
    )
    for intersection_id in INTERSECTION_IDS
}

PHASE_NORTH_SOUTH = 0
PHASE_EAST_WEST = 1

PHASES = {
    PHASE_NORTH_SOUTH: "north_south",
    PHASE_EAST_WEST: "east_west"
}

RANDOM_SEED = 42

SIMULATION_STEP_SECONDS = 1
DECISION_INTERVAL_SECONDS = 5
EPISODE_DURATION_SECONDS = 600

MAX_EPISODE_STEPS = EPISODE_DURATION_SECONDS // DECISION_INTERVAL_SECONDS

TRAFFIC_LEVELS = ("low", "medium", "high")

ARRIVAL_PROBABILITIES = {
    "low": 0.03,
    "medium": 0.06,
    "high": 0.10
}

# Extra traffic levels used ONLY to test generalisation (never for training):
# between the trained levels, and heavier than the heaviest trained level.
GENERALIZATION_ARRIVAL_PROBABILITIES = {
    "light_mid": 0.045,
    "mid_heavy": 0.08,
    "overload": 0.12
}

ARRIVAL_PROBABILITIES.update(GENERALIZATION_ARRIVAL_PROBABILITIES)

ALL_TRAFFIC_LEVELS = TRAFFIC_LEVELS + tuple(GENERALIZATION_ARRIVAL_PROBABILITIES)

VEHICLE_HEADWAY_SECONDS = 2

MIN_GREEN_TIME_SECONDS = 10
MAX_GREEN_TIME_SECONDS = 40
GREEN_EXTENSION_SECONDS = 5
YELLOW_TIME_SECONDS = 3
FIXED_GREEN_TIME_SECONDS = 30

ACTION_KEEP = 0
ACTION_SWITCH = 1
ACTION_EXTEND = 2

ACTION_NAMES = {
    ACTION_KEEP: "keep",
    ACTION_SWITCH: "switch",
    ACTION_EXTEND: "extend"
}

STATE_FEATURES = (
    "queue_north_south",
    "queue_east_west",
    "waiting_north_south",
    "waiting_east_west",
    "current_phase",
    "is_yellow",
    "green_elapsed",
    "neighbor_queue_pressure"
)

STATE_DIM = len(STATE_FEATURES)
ACTION_DIM = len(ACTION_NAMES)

# Discretization thresholds for tabular methods (Q-Learning).
# Tuned on observed feature ranges: with the current traffic levels a single
# direction rarely exceeds 8 queued vehicles in low/medium traffic.
QUEUE_THRESHOLDS = (2, 6)

WAITING_TIME_THRESHOLDS = (5, 15)
GREEN_ELAPSED_THRESHOLDS = (10, 20)
NEIGHBOR_PRESSURE_THRESHOLDS = (3, 8)

REWARD_WEIGHTS = {
    "queue_length": 0.5,
    "waiting_time": 0.05,
    "vehicles_passed": 1.0,
    "neighbor_queue": 0.1,
    "vehicles_arrived": 2.0
}


def create_output_dirs():
    for directory in (MODELS_DIR, LOGS_DIR, FIGURES_DIR):
        directory.mkdir(parents=True, exist_ok=True)

# Fixed-time green durations compared in compare_baselines.py
FIXED_BASELINE_GREEN_TIMES = (15, 30)

# Seeds used for evaluation (keep them different from training seeds)
EVALUATION_SEEDS = tuple(range(1000, 1010))

# Seeds: evaluation (final test) / validation (hyper-parameter tuning) / training
VALIDATION_SEEDS = tuple(range(2000, 2005))
TRAINING_SEED_BASE = 100000

# Default Q-Learning hyper-parameters (selected by run_q_learning_experiments.py)
# alpha decays from "alpha" to "alpha_final" during the first
# "alpha_decay_fraction" of the training episodes; epsilon decays from
# "epsilon_start" to "epsilon_min" during the first "epsilon_decay_fraction".
Q_LEARNING_PARAMS = {
    "alpha": 0.3,
    "alpha_final": 0.02,
    "alpha_decay_fraction": 0.8,
    "gamma": 0.6,
    "epsilon_start": 1.0,
    "epsilon_min": 0.1,
    "epsilon_decay_fraction": 0.4,
    "use_waiting": False,
    "mask_invalid": False
}

# ---------------------------------------------------------------- DQN
# Fixed scales used to bring the 8 state features to roughly [0, 1].
# Order: STATE_FEATURES
DQN_STATE_SCALES = (10.0, 10.0, 30.0, 30.0, 1.0, 1.0, 40.0, 10.0)

# Default DQN hyper-parameters (selected by run_dqn_experiments.py).
# epsilon decays from "epsilon_start" to "epsilon_min" during the first
# "epsilon_decay_fraction" of the training episodes.
DQN_PARAMS = {
    "hidden_sizes": (64, 64),
    "learning_rate": 0.0003,
    "gamma": 0.9,
    "batch_size": 64,
    "buffer_size": 20000,
    "warmup_samples": 500,
    "target_update_steps": 200,
    "reward_scale": 0.1,
    "gradient_clip": 5.0,
    "epsilon_start": 1.0,
    "epsilon_min": 0.05,
    "epsilon_decay_fraction": 0.6,
    "double": False,
    "mask_invalid": False,
    "share_parameters": True
}

