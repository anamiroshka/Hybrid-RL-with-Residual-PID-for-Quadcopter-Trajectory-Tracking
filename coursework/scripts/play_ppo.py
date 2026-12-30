"""Визуализация обученного PPO на общей круговой траектории."""
import argparse
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from gym_pybullet_drones.utils.utils import sync

from config import DEFAULT_CONFIG, MODELS_DIR, ExperimentConfig
from trajectory_env import TrajectoryAviary, apply_mass_randomization


def play(
    config: ExperimentConfig = DEFAULT_CONFIG,
    gui: bool | None = None,
    steps: int | None = None,
    model_path: Path | None = None,
    mass_factor: float | None = None,
):
    gui = config.play_gui if gui is None else gui
    steps = config.playback_steps if steps is None else steps
    model_path = MODELS_DIR / "ppo_drone_model.zip" if model_path is None else model_path
    if not model_path.exists():
        raise FileNotFoundError(f"Модель не найдена: {model_path}")

    model = PPO.load(str(model_path))
    env = TrajectoryAviary(
        config=config,
        gui=gui,
        record=False,
        domain_randomization=mass_factor is None,
    )
    obs, info = env.reset(seed=config.seed)
    if mass_factor is not None:
        env.current_mass_kg = apply_mass_randomization(
            env, config, mass_factor=mass_factor
        )
    actual_mass_factor = env.current_mass_kg / config.base_mass_kg
    print(
        f"PPO: масса {env.current_mass_kg:.6f} кг, "
        f"коэффициент {actual_mass_factor:.4f}"
    )
    start = time.time()
    errors = []
    try:
        for i in range(steps):
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            errors.append(info["tracking_error"])
            env.render()
            if gui:
                sync(i, start, env.CTRL_TIMESTEP)
            if terminated or truncated:
                break
    finally:
        env.close()
    if errors:
        print(f"PPO: средняя ошибка {np.mean(errors):.4f} м, шагов {len(errors)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--no-gui", action="store_true")
    parser.add_argument("--steps", type=int, default=DEFAULT_CONFIG.playback_steps)
    parser.add_argument(
        "--mass-factor",
        type=float,
        default=None,
        help="Фиксированная масса только для диагностики; без параметра используется DR как при обучении",
    )
    args = parser.parse_args()
    play(
        gui=not args.no_gui,
        steps=args.steps,
        model_path=args.model,
        mass_factor=args.mass_factor,
    )
