"""Визуализация обученного PPO на общей круговой траектории."""
import time

from stable_baselines3 import PPO

from gym_pybullet_drones.utils.utils import sync

from config import DEFAULT_CONFIG, MODELS_DIR, ExperimentConfig
from trajectory_env import TrajectoryAviary


MODEL_PATH = MODELS_DIR / "ppo_drone_model"


def play(
    config: ExperimentConfig = DEFAULT_CONFIG,
    gui: bool | None = None,
    steps: int | None = None,
):
    gui = config.play_gui if gui is None else gui
    steps = config.playback_steps if steps is None else steps
    if not MODEL_PATH.with_suffix(".zip").exists():
        raise FileNotFoundError(
            f"Модель не найдена: {MODEL_PATH.with_suffix('.zip')}. "
            "Сначала запустите train_ppo.py."
        )

    print("PPO: загрузка обученной модели")
    model = PPO.load(str(MODEL_PATH))
    env = TrajectoryAviary(config=config, gui=gui, record=False)
    obs, info = env.reset(seed=config.seed)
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
                obs, info = env.reset()
    finally:
        env.close()

    mean_error = sum(errors) / len(errors) if errors else float("nan")
    print(f"PPO: проверка завершена, средняя ошибка {mean_error:.4f} м")


if __name__ == "__main__":
    play()
