"""Визуализация обученного Residual PPO поверх PID."""
import argparse
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from gym_pybullet_drones.utils.utils import sync

from config import DEFAULT_CONFIG, MODELS_DIR
from residual_env import ResidualPIDEnv


def play(model_path, gui: bool = True, steps: int = 480):
    model_path = MODELS_DIR / "residual_ppo_model.zip" if model_path is None else model_path
    if not model_path.exists():
        raise FileNotFoundError(f"Модель не найдена: {model_path}")
    model = PPO.load(str(model_path))
    env = ResidualPIDEnv(config=DEFAULT_CONFIG, gui=gui)
    obs, _ = env.reset(seed=DEFAULT_CONFIG.seed)
    start = time.time()
    errors = []
    try:
        for i in range(steps):
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            errors.append(info["tracking_error"])
            env.render()
            if gui:
                sync(i, start, env.unwrapped.CTRL_TIMESTEP)
            if terminated or truncated:
                break
    finally:
        env.close()
    if errors:
        print(f"Residual PPO: средняя ошибка {np.mean(errors):.4f} м, шагов {len(errors)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=str)
    parser.add_argument("--no-gui", action="store_true")
    parser.add_argument("--steps", type=int, default=480)
    args = parser.parse_args()
    play(Path(args.model) if args.model else None, gui=not args.no_gui, steps=args.steps)
