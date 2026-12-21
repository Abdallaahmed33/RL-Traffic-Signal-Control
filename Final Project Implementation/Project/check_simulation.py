from config import EPISODE_DURATION_SECONDS, MAX_EPISODE_STEPS
from environment.traffic_env import TrafficSignalEnv
from agents.fixed_time_agent import FixedTimeAgent


traffic_levels = ("low", "medium", "high")

for level in traffic_levels:
    env = TrafficSignalEnv(
        traffic_level=level,
        seed=42
    )

    agent = FixedTimeAgent(green_time=30)

    total_episode_reward = 0.0
    info = {}

    for _ in range(MAX_EPISODE_STEPS):
        actions = agent.get_actions(env)

        _, rewards, terminated, truncated, info = env.step(actions)

        total_episode_reward += sum(rewards.values())

        if terminated or truncated:
            break

    metrics = info["network_metrics"]

    print(f"\nTraffic Level: {level.upper()}")
    print("-" * 40)
    print(f"Generated Vehicles: {metrics['total_vehicles_generated']}")
    print(f"Passed Vehicles: {metrics['total_vehicles_passed']}")
    print(f"Arrived Vehicles: {metrics['total_vehicles_arrived']}")
    print(f"Remaining Vehicles: {metrics['total_vehicles_in_network']}")
    print(f"Episode Average Queue Length: {metrics['average_queue_length']:.2f}")
    print(f"Average Waiting Time: {metrics['average_waiting_time']:.2f}")
    print(f"Average Trip Time: {metrics['average_trip_time']:.2f}")
    print(f"Vehicle Balance: {metrics['vehicle_balance']}")
    print(f"Total Episode Reward: {total_episode_reward:.2f}")

    assert metrics["vehicle_balance"] == 0, "Vehicle balance check failed."
    assert env.current_time == EPISODE_DURATION_SECONDS, "Episode duration check failed."

    print("Simulation: PASSED")

print("\nAll simulations completed successfully.")