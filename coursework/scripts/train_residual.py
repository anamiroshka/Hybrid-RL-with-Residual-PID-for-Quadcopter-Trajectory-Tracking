from pathlib import Path

from stable_baselines3 import PPO
from residual_env import ResidualPIDEnv

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "residual_ppo_model"

print("Создание гибридной среды (PID + RL)...")

env = ResidualPIDEnv(gui=True) 

print("Обучение Residual-агента...")
# Создание PPO агента. Он будет управлять только поправками
model = PPO("MlpPolicy", env, verbose=1)

# Обучение 5000 шагов
model.learn(total_timesteps=5000)

# Сохранение модели
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
model.save(str(MODEL_PATH))
print("Обучение завершено. Гибридная модель сохранена.")
env.close()