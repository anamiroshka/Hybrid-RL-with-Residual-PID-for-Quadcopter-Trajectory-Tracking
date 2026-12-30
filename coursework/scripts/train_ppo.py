"""Обучение PPO с конечной конфигурацией проекта."""
import json
from dataclasses import asdict

from stable_baselines3.common.monitor import Monitor

from config import COURSEWORK_DIR, DEFAULT_CONFIG, MODELS_DIR, ExperimentConfig
from experiment_utils import create_ppo
from trajectory_env import TrajectoryAviary


MODEL_PATH = MODELS_DIR / "ppo_drone_model.zip"
METADATA_PATH = MODELS_DIR / "ppo_drone_model_metadata.json"
MONITOR_PATH = MODELS_DIR / "ppo_training_monitor.csv"


def train(config: ExperimentConfig = DEFAULT_CONFIG):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    env = TrajectoryAviary(
        config=config,
        gui=config.train_gui,
        record=False,
        domain_randomization=True,
    )
    env = Monitor(env, filename=str(MONITOR_PATH))
    model = create_ppo(env, config, verbose=1, method="ppo")
    print(f"PPO: начало обучения на {config.train_timesteps} шагов")
    try:
        model.learn(total_timesteps=config.train_timesteps)
        model.save(str(MODEL_PATH))
        actual_timesteps = int(model.num_timesteps)
    finally:
        env.close()

    metadata = {
        "run_name": "ppo_final",
        "method": "ppo",
        "domain_randomization": True,
        "seed": config.seed,
        "requested_timesteps": config.train_timesteps,
        "actual_timesteps": actual_timesteps,
        "model_path": str(MODEL_PATH.relative_to(COURSEWORK_DIR.parent)),
        "config": asdict(config),
    }
    METADATA_PATH.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"PPO: модель сохранена в {MODEL_PATH}; шагов {actual_timesteps}")


if __name__ == "__main__":
    train()
