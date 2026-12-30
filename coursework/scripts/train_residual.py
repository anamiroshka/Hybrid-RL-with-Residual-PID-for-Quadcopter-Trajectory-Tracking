"""Обучение финального Residual PPO-агента поверх PID."""
import json
from dataclasses import asdict, replace

from stable_baselines3.common.monitor import Monitor

from config import COURSEWORK_DIR, DEFAULT_CONFIG, MODELS_DIR, ExperimentConfig
from experiment_utils import create_ppo
from residual_env import ResidualPIDEnv


MODEL_PATH = MODELS_DIR / "residual_ppo_model.zip"
METADATA_PATH = MODELS_DIR / "residual_ppo_model_metadata.json"
MONITOR_PATH = MODELS_DIR / "residual_training_monitor.csv"


def train(config: ExperimentConfig = DEFAULT_CONFIG):
    config = replace(
        config,
        seed=43,
        train_timesteps=config.residual_train_timesteps,
    )
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    env = ResidualPIDEnv(
        config=config,
        gui=config.train_gui,
        domain_randomization=True,
    )
    env = Monitor(env, filename=str(MONITOR_PATH))
    model = create_ppo(env, config, verbose=1, method="residual")
    print(f"Residual PPO: начало обучения на {config.train_timesteps} шагов")
    try:
        model.learn(total_timesteps=config.train_timesteps)
        model.save(str(MODEL_PATH))
        actual_timesteps = int(model.num_timesteps)
    finally:
        env.close()

    metadata = {
        "run_name": "residual_final",
        "method": "residual",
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
    print(f"Residual PPO: модель сохранена в {MODEL_PATH}; шагов {actual_timesteps}")


if __name__ == "__main__":
    train()
