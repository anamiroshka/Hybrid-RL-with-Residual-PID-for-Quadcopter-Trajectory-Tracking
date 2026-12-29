"""Residual-обёртка: PPO обучает поправку к команде PID."""
from __future__ import annotations

import gymnasium as gym
import numpy as np

from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.utils.enums import DroneModel

from config import DEFAULT_CONFIG, ExperimentConfig
from trajectory_env import TrajectoryAviary


class ResidualPIDEnv(gym.Wrapper):
    """Общая траекторная среда с управлением ``PID + residual_scale * PPO``."""

    def __init__(
        self,
        config: ExperimentConfig = DEFAULT_CONFIG,
        gui: bool = False,
        domain_randomization: bool = True,
    ):
        env = TrajectoryAviary(
            config=config,
            gui=gui,
            record=False,
            domain_randomization=domain_randomization,
        )
        super().__init__(env)
        self.config = config
        self.pid = DSLPIDControl(drone_model=DroneModel.CF2X)
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(4,), dtype=np.float32
        )
        self.last_pid_rpm = np.zeros(4)
        self.last_residual_rpm = np.zeros(4)
        self.last_applied_rpm = np.zeros(4)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.pid.reset()
        self.last_pid_rpm.fill(0.0)
        self.last_residual_rpm.fill(0.0)
        self.last_applied_rpm.fill(0.0)
        return obs, info

    def step(self, action_rl):
        state = self.env._getDroneStateVector(0)
        target_pos, target_vel = self.env.get_reference()
        action_pid, _, _ = self.pid.computeControlFromState(
            control_timestep=self.env.CTRL_TIMESTEP,
            state=state,
            target_pos=target_pos,
            target_vel=target_vel,
            target_rpy=np.zeros(3),
        )

        residual_rpm = np.asarray(action_rl, dtype=np.float64).reshape(4)
        residual_rpm *= self.config.residual_scale_rpm
        final_rpm = np.clip(action_pid + residual_rpm, 0.0, self.env.MAX_RPM)

        self.last_pid_rpm = np.asarray(action_pid).copy()
        self.last_residual_rpm = residual_rpm.copy()
        self.last_applied_rpm = final_rpm.copy()

        obs, reward, terminated, truncated, info = self.env.step(
            self.env.rpm_to_action(final_rpm)
        )
        info = dict(info)
        info.update(
            {
                "pid_rpm": self.last_pid_rpm.copy(),
                "residual_rpm": self.last_residual_rpm.copy(),
                "applied_rpm": self.last_applied_rpm.copy(),
            }
        )
        return obs, reward, terminated, truncated, info
