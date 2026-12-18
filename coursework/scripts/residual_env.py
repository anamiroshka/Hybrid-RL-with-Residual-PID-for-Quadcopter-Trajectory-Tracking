import gymnasium as gym
import numpy as np
import pybullet as p
from gym_pybullet_drones.envs.HoverAviary import HoverAviary
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.utils.enums import DroneModel

class ResidualPIDEnv(gym.Wrapper):
    def __init__(self, gui=False):
        env = HoverAviary(gui=gui)
        super().__init__(env)
        
        self.pid = DSLPIDControl(drone_model=DroneModel.CF2X)
        self.target_pos = np.array([0, 0, 1.0])
        
        # Поправки от -1 до 1
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        
        # DOMAIN RANDOMIZATION (Масса +/- 20%)
        client = self.env.getPyBulletClient()
        drone_id = self.env.DRONE_IDS[0]
        base_mass = 0.027
        random_mass = base_mass * np.random.uniform(0.8, 1.2)
        p.changeDynamics(drone_id, -1, mass=random_mass, physicsClientId=client)
        
        return obs, info

    def step(self, action_rl):
        state = self.env._getDroneStateVector(0)
        
        # 1. Команда от PID
        action_pid, _, _ = self.pid.computeControlFromState(
            control_timestep=self.env.CTRL_TIMESTEP,
            state=state,
            target_pos=self.target_pos
        )
        
        # 2. Поправка от нейросети (усиление х50)
        action_rl_scaled = np.array(action_rl).reshape(4) * 50.0
        
        # 3. Складываем и приводим к форме (1, 4)
        final_action = (action_pid + action_rl_scaled).reshape(1, 4)
        
        # 4. Отправляем в симулятор
        obs, reward, terminated, truncated, info = self.env.step(final_action)
        
        return obs, reward, terminated, truncated, info