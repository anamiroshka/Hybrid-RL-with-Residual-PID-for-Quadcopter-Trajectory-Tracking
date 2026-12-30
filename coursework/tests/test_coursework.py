import numpy as np

from config import DEFAULT_CONFIG, circle_reference
from evaluate import run_episode
from residual_env import ResidualPIDEnv
from trajectory_env import TrajectoryAviary, apply_mass_randomization
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.utils.enums import DroneModel


def test_initial_state_is_on_reference():
    target, _ = circle_reference(0.0)
    assert np.allclose(DEFAULT_CONFIG.initial_xyzs[0], target)


def test_fixed_mass_for_zero_shot():
    env = TrajectoryAviary(domain_randomization=False)
    try:
        env.reset(seed=42)
        mass = apply_mass_randomization(env, mass_factor=1.5)
        assert np.isclose(mass, 0.0405)
    finally:
        env.close()


def test_zero_residual_equals_pid():
    residual = ResidualPIDEnv()
    direct = TrajectoryAviary()
    pid = DSLPIDControl(drone_model=DroneModel.CF2X)
    try:
        residual_obs, _ = residual.reset(seed=42)
        direct_obs, _ = direct.reset(seed=42)
        assert np.allclose(residual_obs, direct_obs)
        for _ in range(5):
            residual_obs, *_ = residual.step(np.zeros(4, dtype=np.float32))
            target, velocity = direct.get_reference()
            rpm, _, _ = pid.computeControlFromState(
                control_timestep=direct.CTRL_TIMESTEP,
                state=direct._getDroneStateVector(0),
                target_pos=target,
                target_vel=velocity,
                target_rpy=np.zeros(3),
            )
            direct_obs, *_ = direct.step(direct.rpm_to_action(rpm))
            assert np.allclose(residual_obs, direct_obs, atol=1e-6)
    finally:
        residual.close()
        direct.close()


def test_pid_nominal_episode_completes():
    episode, steps = run_episode("PID", -1, 1.0, 1000, DEFAULT_CONFIG)
    assert episode["success"] == 1
    assert episode["steps"] == 480
    assert len(steps) == 480
    assert episode["rmse_m"] < 0.1
