from collections.abc import Mapping
from operator import index

from config import (
    INTERSECTION_IDS,
    MAX_EPISODE_STEPS
)


def build_agents(agent_class, **kwargs): # Implementation of at least two agents 
    """Create one independent agent per intersection.

    If a ``seed`` keyword is given, each agent receives ``seed + index`` so the
    agents do not share the same random stream.
    """
    base_seed = kwargs.pop("seed", None)

    agents = {}

    for index_value, intersection_id in enumerate(INTERSECTION_IDS): # Defining agents' roles and responsibilities 
        agent_kwargs = dict(kwargs)

        if base_seed is not None:
            agent_kwargs["seed"] = base_seed + index_value

        agents[intersection_id] = agent_class(**agent_kwargs)

    return agents


def run_episode(env, controller, seed=None, max_steps=None, training=None):
    if max_steps is None:
        max_steps = MAX_EPISODE_STEPS

    if isinstance(max_steps, bool):
        raise TypeError("max_steps must be an integer")

    try:
        max_steps = index(max_steps)
    except TypeError as error:
        raise TypeError("max_steps must be an integer") from error

    if max_steps <= 0:
        raise ValueError("max_steps must be positive")

    multi_agent = isinstance(controller, Mapping)

    if multi_agent:
        if set(controller.keys()) != set(INTERSECTION_IDS):
            raise ValueError(
                "The controller must contain one agent for each intersection"
            )

        for intersection_id, agent in controller.items():
            if not callable(getattr(agent, "select_action", None)):
                raise TypeError(
                    f"Agent for {intersection_id} must provide select_action()"
                )

            if not callable(getattr(agent, "update", None)):
                raise TypeError(
                    f"Agent for {intersection_id} must provide update()"
                )

    elif not callable(getattr(controller, "get_actions", None)):
        raise TypeError(
            "Controller must provide get_actions() or be a mapping of agents"
        )

    if seed is None:
        states, _ = env.reset()
    else:
        states, _ = env.reset(seed=seed)

    if multi_agent:
        agents = controller.values()
    else:
        agents = (controller,)

    for agent in agents:
        if training is not None:
            set_training = getattr(agent, "set_training", None)

            if callable(set_training):
                set_training(training)

        reset = getattr(agent, "reset", None)

        if callable(reset):
            reset()

    expected_ids = set(INTERSECTION_IDS)

    if not isinstance(states, Mapping) or set(states.keys()) != expected_ids:
        raise ValueError("Environment returned invalid initial observations")

    total_rewards = {
        intersection_id: 0.0
        for intersection_id in INTERSECTION_IDS
    }

    reward_history = []
    metrics_history = []

    episode_reward = 0.0
    steps = 0

    terminated = False
    truncated = False

    info = {}

    while steps < max_steps:
        if multi_agent:
            actions = {
                intersection_id: controller[intersection_id].select_action( # Agents' interaction and decision-making 
                    states[intersection_id]
                )
                for intersection_id in INTERSECTION_IDS
            }
        else:
            actions = controller.get_actions(env)

        next_states, rewards, terminated, truncated, info = env.step(actions)

        if not isinstance(next_states, Mapping):
            raise TypeError("Environment observations must be a mapping")

        if set(next_states.keys()) != expected_ids:
            raise ValueError("Environment returned invalid next observations")

        if not isinstance(rewards, Mapping) or set(rewards.keys()) != expected_ids:
            raise ValueError("Environment returned invalid rewards")

        if not isinstance(info, Mapping) or "network_metrics" not in info:
            raise ValueError("Environment returned invalid episode information")

        next_step = steps + 1

        step_limit_reached = (
            next_step >= max_steps
            and not terminated
            and not truncated
        )

        done = terminated or truncated or step_limit_reached

        if multi_agent:
            for intersection_id in INTERSECTION_IDS:
                controller[intersection_id].update(
                    states[intersection_id],
                    actions[intersection_id],
                    rewards[intersection_id],
                    next_states[intersection_id],
                    done
                )

        for intersection_id in INTERSECTION_IDS:
            total_rewards[intersection_id] += rewards[intersection_id]

        step_reward = sum(rewards.values())
        episode_reward += step_reward

        reward_history.append(step_reward)
        metrics_history.append(info["network_metrics"].copy())

        states = next_states
        steps = next_step

        if step_limit_reached:
            truncated = True

        if terminated or truncated:
            break

    average_rewards = {
        intersection_id: total_rewards[intersection_id] / steps
        for intersection_id in INTERSECTION_IDS
    }

    return {
        "episode_steps": steps,
        "episode_reward": episode_reward,
        "average_episode_reward": episode_reward / steps,
        "rewards_by_intersection": total_rewards,
        "average_rewards_by_intersection": average_rewards,
        "reward_history": reward_history,
        "metrics_history": metrics_history,
        "terminated": terminated,
        "truncated": truncated,
        "network_metrics": info["network_metrics"],
        "info": info
    }
