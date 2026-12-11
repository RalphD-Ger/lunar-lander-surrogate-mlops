from typing import Tuple, List
import gymnasium as gym
import numpy as np
import pandas as pd

# Fuel units per discrete action: [noop, left, main, right]
FUEL_COST = np.array([0, 1, 5, 1])


def reset_env(env):
    """
    Handle API differences between gym and gymnasium reset().
    """
    out = env.reset()
    return out[0] if isinstance(out, tuple) else out


def step_env(env, action):
    """
    Handle API differences between gym (4-tuple) and gymnasium (5-tuple) step().
    """
    out = env.step(action)
    if len(out) == 5:
        obs, rew, term, trunc, _ = out
        done = term or trunc
    else:
        obs, rew, done, _ = out
    return obs, rew, done


def evaluate_agent_with_fuel(
    agent,
    env,
    n_episodes: int = 50,
    deterministic: bool = True,
    render: bool = False,
) -> pd.DataFrame:
    """
    Evaluate an RL agent and log reward, episode length, and estimated fuel usage.
    """
    n_envs = getattr(env, "num_envs", 1)
    rew_buf = np.zeros(n_envs)
    len_buf = np.zeros(n_envs)
    fuel_buf = np.zeros(n_envs)

    epis_rew, epis_len, epis_fuel = [], [], []
    finished = 0
    obs = reset_env(env)

    while finished < n_episodes:
        action, _ = agent.predict(obs, deterministic=deterministic)
        obs, rew, done = step_env(env, action)

        rew_buf += rew
        len_buf += 1
        fuel_buf += FUEL_COST[action]

        for i, d in enumerate(np.atleast_1d(done)):
            if d:
                epis_rew.append(rew_buf[i])
                epis_len.append(len_buf[i])
                epis_fuel.append(fuel_buf[i])
                rew_buf[i] = len_buf[i] = fuel_buf[i] = 0
                finished += 1
                if finished >= n_episodes:
                    break

    df = pd.DataFrame({"reward": epis_rew, "length": epis_len, "fuel": epis_fuel})

    if render:
        demo_env = gym.make("LunarLander-v3", render_mode="human")
        obs, _ = demo_env.reset()
        done = False
        while not done:
            action, _ = agent.predict(obs, deterministic=deterministic)
            obs, _, term, trunc, _ = demo_env.step(action)
            done = term or trunc
        demo_env.close()

    return df


def run_correlation_experiment(
    agent,
    env,
    feature_col: str = "length",
    n_runs: int = 10,
    n_episodes: int = 100,
) -> Tuple[List[pd.DataFrame], List[float], int, int]:
    """
    Run multiple evaluation rounds to inspect correlation stability against reward.
    """
    dfs, corrs = [], []
    for _ in range(n_runs):
        df = evaluate_agent_with_fuel(agent, env, n_episodes=n_episodes)
        dfs.append(df)
        corrs.append(float(df["reward"].corr(df[feature_col])))

    best_idx = int(np.argmax(corrs))
    worst_idx = int(np.argmin(corrs))
    return dfs, corrs, best_idx, worst_idx