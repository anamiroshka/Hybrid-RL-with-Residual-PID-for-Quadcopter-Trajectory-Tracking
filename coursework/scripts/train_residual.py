"""Обучение residual PPO-агента поверх PID на общей траектории."""
from stable_baselines3 import PPO

from config import DEFAULT_CONFIG, MODELS_DIR, ExperimentConfig
from residual_env import ResidualPIDEnv


MODEL_PATH = MODELS_DIR / "residual_ppo_model"


def train(config: ExperimentConfig = DEFAULT_CONFIG):
    env = ResidualPIDEnv(config=config, gui=config.train_gui)
    model = PPO("MlpPolicy", env, verbose=1, seed=config.seed)
    print(f"Residual PPO: начало обучения на {config.train_timesteps} шагов")
    try:
        model.learn(total_timesteps=config.train_timesteps)
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(MODEL_PATH))
    finally:
        env.close()
    print(f"Residual PPO: модель сохранена в {MODEL_PATH.with_suffix('.zip')}")


if __name__ == "__main__":
    train()
