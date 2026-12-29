"""Общая среда отслеживания круговой траектории для RL и PID."""
from __future__ import annotations

import numpy as np
import pybullet as p
from gymnasium import spaces

from gym_pybullet_drones.envs.BaseRLAviary import BaseRLAviary
from gym_pybullet_drones.utils.enums import (
    ActionType,
    DroneModel,
    ObservationType,
    Physics,
)

from config import DEFAULT_CONFIG, ExperimentConfig, circle_reference


def apply_mass_randomization(
    env,
    config: ExperimentConfig = DEFAULT_CONFIG,
    rng=None,
    mass_factor: float | None = None,
) -> float:
    """Устанавливает массу дрона и возвращает её значение в килограммах.

    При переданном ``mass_factor`` значение фиксируется явно — это удобно
    для последующих zero-shot тестов вне обучающего диапазона.
    """
    if rng is None:
        rng = np.random.default_rng(config.seed)
    if mass_factor is None:
        mass_factor = rng.uniform(config.mass_factor_min, config.mass_factor_max)
    mass = config.base_mass_kg * float(mass_factor)
    p.changeDynamics(
        env.DRONE_IDS[0],
        -1,
        mass=mass,
        physicsClientId=env.getPyBulletClient(),
    )
    return mass


class TrajectoryAviary(BaseRLAviary):
    """Один дрон отслеживает круг; действие — нормированная команда RPM.

    Наблюдение (21 компонента): положение, углы Эйлера, линейная и угловая
    скорости (12), ошибка положения (3), целевое положение (3) и целевая
    скорость (3). Масса случайно выбирается один раз в начале эпизода.
    """

    def __init__(
        self,
        config: ExperimentConfig = DEFAULT_CONFIG,
        gui: bool = False,
        record: bool = False,
        domain_randomization: bool = True,
    ):
        self.config = config
        self.domain_randomization = domain_randomization
        self.current_mass_kg = config.base_mass_kg
        self.TARGET_POS, self.TARGET_VEL = circle_reference(0.0, config)
        super().__init__(
            drone_model=DroneModel.CF2X,
            num_drones=1,
            initial_xyzs=config.initial_xyzs,
            initial_rpys=config.initial_rpys,
            physics=Physics.PYB,
            pyb_freq=config.simulation_freq_hz,
            ctrl_freq=config.control_freq_hz,
            gui=gui,
            record=record,
            obs=ObservationType.KIN,
            act=ActionType.RPM,
        )

    @property
    def elapsed_time(self) -> float:
        return self.step_counter / self.PYB_FREQ

    def get_reference(self):
        """Возвращает цель для текущего момента, не изменяя состояние среды."""
        return circle_reference(self.elapsed_time, self.config)

    def rpm_to_action(self, rpm) -> np.ndarray:
        """Преобразует физические RPM PID в формат действия BaseRLAviary."""
        clipped_rpm = np.clip(np.asarray(rpm, dtype=np.float64), 0.0, self.MAX_RPM)
        normalized = (clipped_rpm / self.HOVER_RPM - 1.0) / 0.05
        return normalized.reshape(1, 4).astype(np.float32)

    def reset(self, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed, options=options)
        if self.domain_randomization:
            self.current_mass_kg = apply_mass_randomization(
                self, self.config, rng=self.np_random
            )
        else:
            self.current_mass_kg = apply_mass_randomization(
                self, self.config, mass_factor=1.0
            )
        self.TARGET_POS, self.TARGET_VEL = self.get_reference()
        return self._computeObs(), self._computeInfo()

    def step(self, action):
        # BaseAviary вычисляет результат до увеличения step_counter. Пересчёт
        # ниже синхронизирует наблюдение, награду и цель с новым моментом.
        super().step(action)
        obs = self._computeObs()
        reward = self._computeReward()
        terminated = self._computeTerminated()
        truncated = self._computeTruncated()
        info = self._computeInfo()
        return obs, reward, terminated, truncated, info

    def _observationSpace(self):
        return spaces.Box(
            low=np.full(21, -np.inf, dtype=np.float32),
            high=np.full(21, np.inf, dtype=np.float32),
            dtype=np.float32,
        )

    def _computeObs(self):
        self.TARGET_POS, self.TARGET_VEL = self.get_reference()
        state = self._getDroneStateVector(0)
        kinematics = np.hstack([state[0:3], state[7:10], state[10:13], state[13:16]])
        position_error = self.TARGET_POS - state[0:3]
        return np.hstack(
            [kinematics, position_error, self.TARGET_POS, self.TARGET_VEL]
        ).astype(np.float32)

    def _computeReward(self):
        state = self._getDroneStateVector(0)
        position_error = self.TARGET_POS - state[0:3]
        velocity_error = self.TARGET_VEL - state[10:13]
        tilt = np.linalg.norm(state[7:9])
        return float(
            np.exp(-2.0 * np.dot(position_error, position_error))
            - 0.05 * np.dot(velocity_error, velocity_error)
            - 0.05 * tilt**2
        )

    def _computeTerminated(self):
        state = self._getDroneStateVector(0)
        return bool(state[2] < 0.025 or np.any(np.abs(state[7:9]) > 1.0))

    def _computeTruncated(self):
        state = self._getDroneStateVector(0)
        position_error = np.linalg.norm(self.TARGET_POS - state[0:3])
        return bool(
            position_error > self.config.max_position_error_m
            or self.elapsed_time >= self.config.episode_duration_sec
        )

    def _computeInfo(self):
        state = self._getDroneStateVector(0)
        position_error = self.TARGET_POS - state[0:3]
        return {
            "mass_kg": float(self.current_mass_kg),
            "target_pos": self.TARGET_POS.copy(),
            "target_vel": self.TARGET_VEL.copy(),
            "position_error": position_error,
            "tracking_error": float(np.linalg.norm(position_error)),
            "simulation_time": float(self.elapsed_time),
        }
