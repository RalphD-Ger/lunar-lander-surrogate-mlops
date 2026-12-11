from pathlib import Path
from typing import Tuple
import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from src.env_utils import reset_env, step_env


def load_or_train_ppo(
    model_path: str = "models/PPO-LunarLander",
    env_id: str = "LunarLander-v3",
    n_envs: int = 4,
    total_timesteps: int = 1_500_000,
):
    """
    Load an existing PPO agent or train a new one on LunarLander-v3.
    """
    env = make_vec_env(env_id, n_envs=n_envs)
    path = Path(model_path)

    if path.with_suffix(".zip").exists() or path.exists():
        agent = PPO.load(str(path), env=env)
        return agent, env

    path.parent.mkdir(parents=True, exist_ok=True)
    agent = PPO(
        policy="MlpPolicy",
        env=env,
        n_steps=1024,
        batch_size=64,
        gae_lambda=0.98,
        gamma=0.999,
        n_epochs=4,
        ent_coef=0.01,
        device="cpu",  # Small MLP trains faster on CPU due to lower transfer overhead
    )
    agent.learn(total_timesteps=total_timesteps, progress_bar=True)
    agent.save(str(path))
    return agent, env


def generate_transitions(
    agent: PPO,
    env_id: str = "LunarLander-v3",
    n_transitions: int = 150_000,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate (state + one-hot action) -> next_state transition pairs.
    """
    env = gym.make(env_id)
    n_actions = env.action_space.n

    X, Y = [], []
    obs = reset_env(env)

    for _ in range(n_transitions):
        action, _ = agent.predict(obs, deterministic=True)
        next_obs, _, done = step_env(env, action)

        action_onehot = np.eye(n_actions)[int(action)]
        X.append(np.concatenate([obs, action_onehot]))
        Y.append(next_obs)

        obs = reset_env(env) if done else next_obs

    env.close()
    return np.asarray(X, dtype=np.float32), np.asarray(Y, dtype=np.float32)