import time
from pathlib import Path

from stable_baselines3 import PPO
from gym_pybullet_drones.envs.HoverAviary import HoverAviary
from gym_pybullet_drones.utils.utils import sync

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "ppo_drone_model"

print("Загрузка обученной модели...")
model = PPO.load(str(MODEL_PATH))

print("Запуск симуляции...")
env = HoverAviary(gui=True, record=False)

obs, info = env.reset()
START = time.time() 

# 1500 шагов
for i in range(1500):
    action, _states = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    env.render()
    
    sync(i, START, env.CTRL_TIMESTEP) 
    
    if terminated or truncated:
        obs, info = env.reset()

env.close()
print("Проверка завершена!")