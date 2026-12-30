"""Параметры экспериментов курсовой работы."""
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
    initial_x_m: float = 0.0
    initial_y_m: float = 0.5
    initial_height_m: float = 1.0
    trajectory_height_m: float = 1.0
    trajectory_radius_m: float = 0.5
    trajectory_period_sec: float = 10.0

    simulation_freq_hz: int = 240
    control_freq_hz: int = 48
    episode_duration_sec: float = 10.0

    mass_factor_min: float = 0.8
    mass_factor_max: float = 1.2
    seed: int = 42

    residual_scale_rpm: float = 500.0
    train_timesteps: int = 500_000
    residual_train_timesteps: int = 50_000
    playback_steps: int = 480
    train_gui: bool = False
    play_gui: bool = True

    max_position_error_m: float = 3.0
    max_tilt_rad: float = 0.8

    ppo_learning_rate: float = 1e-4
    ppo_n_steps: int = 4_096
    ppo_batch_size: int = 256
    ppo_gamma: float = 0.999
    ppo_gae_lambda: float = 0.95
    ppo_clip_range: float = 0.2
    ppo_log_std_init: float = -1.0
    ppo_net_arch: tuple[int, ...] = (128, 128)
    ppo_use_sde: bool = True
    ppo_sde_sample_freq: int = 4

    residual_ppo_learning_rate: float = 3e-4
    residual_ppo_n_steps: int = 2_048
    residual_ppo_batch_size: int = 64
    residual_ppo_gamma: float = 0.99
    residual_ppo_log_std_init: float = -1.5

    reward_alive_bonus: float = 0.2
    reward_position_exp_scale: float = 2.0
    reward_velocity_weight: float = 0.05
    reward_tilt_weight: float = 0.05
    crash_penalty: float = 5.0

    @property
    def initial_xyzs(self) -> np.ndarray:
        return np.array(
            [[self.initial_x_m, self.initial_y_m, self.initial_height_m]],
            dtype=np.float64,
        )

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
