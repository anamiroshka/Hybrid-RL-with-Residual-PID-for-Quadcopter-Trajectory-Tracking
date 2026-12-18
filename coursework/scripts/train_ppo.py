from pathlib import Path

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from gym_pybullet_drones.envs.HoverAviary import HoverAviary

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "ppo_drone_model"

# 1. Создание среды, где обучается дрон
env = HoverAviary(gui=True, record=False)

# 2. Модель PPO

model = PPO("MlpPolicy", env, verbose=1)

print("Начинаем обучение...")

# 3. Обучение
model.learn(total_timesteps=10000)

# 4. Сохранение обученной модели
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
model.save(str(MODEL_PATH))
print("Обучение завершено. Модель сохранена.")
env.close()