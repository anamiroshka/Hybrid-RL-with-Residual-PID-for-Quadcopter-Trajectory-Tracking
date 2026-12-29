"""Единые параметры экспериментов курсовой работы.

В v0.1 файл фиксирует конфигурацию; подключение к скриптам выполняется в v0.2.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np


COURSEWORK_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = COURSEWORK_DIR / "models"
RESULTS_DIR = COURSEWORK_DIR / "results"


@dataclass(frozen=True)
class ExperimentConfig:
    """Параметры, общие для PID, PPO и Residual PID + PPO."""

    base_mass_kg: float = 0.027
    initial_height_m: float = 0.1
    trajectory_height_m: float = 1.0
    trajectory_radius_m: float = 0.5
    trajectory_period_sec: float = 10.0

    simulation_freq_hz: int = 240
    control_freq_hz: int = 48
    episode_duration_sec: float = 10.0

    mass_factor_min: float = 0.8
    mass_factor_max: float = 1.2
    seed: int = 42

    residual_scale_rpm: float = 50.0
    train_timesteps: int = 10_000
    playback_steps: int = 1_500
    train_gui: bool = False
    play_gui: bool = True

    max_position_error_m: float = 3.0
    max_tilt_rad: float = 0.8

    @property
    def initial_xyzs(self) -> np.ndarray:
        return np.array([[0.0, 0.0, self.initial_height_m]], dtype=np.float64)

    @property
    def initial_rpys(self) -> np.ndarray:
        return np.zeros((1, 3), dtype=np.float64)


DEFAULT_CONFIG = ExperimentConfig()


def circle_reference(time_sec: float, config: ExperimentConfig = DEFAULT_CONFIG):
    """Возвращает желаемые положение и скорость на круговой траектории."""
    omega = 2.0 * np.pi / config.trajectory_period_sec
    angle = omega * time_sec + np.pi / 2.0
    radius = config.trajectory_radius_m
    position = np.array(
        [
            radius * np.cos(angle),
            radius * np.sin(angle),
            config.trajectory_height_m,
        ],
        dtype=np.float64,
    )
    velocity = np.array(
        [-radius * omega * np.sin(angle), radius * omega * np.cos(angle), 0.0],
        dtype=np.float64,
    )
    return position, velocity
