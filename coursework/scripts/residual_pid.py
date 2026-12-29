"""Базовый PID-контроллер на общей круговой траектории."""
import time

import numpy as np

from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics
from gym_pybullet_drones.utils.Logger import Logger
from gym_pybullet_drones.utils.utils import sync

from config import DEFAULT_CONFIG, RESULTS_DIR, ExperimentConfig, circle_reference
from trajectory_env import apply_mass_randomization


def run(
    config: ExperimentConfig = DEFAULT_CONFIG,
    gui: bool | None = None,
    plot: bool = True,
    duration_sec: float | None = None,
    output_folder: str | None = None,
    domain_randomization: bool = True,
):
    """Запускает PID и сохраняет результаты в ``coursework/results``."""
    gui = config.play_gui if gui is None else gui
    duration_sec = config.episode_duration_sec if duration_sec is None else duration_sec
    output_folder = str(RESULTS_DIR) if output_folder is None else output_folder

    env = CtrlAviary(
        drone_model=DroneModel.CF2X,
        num_drones=1,
        initial_xyzs=config.initial_xyzs,
        initial_rpys=config.initial_rpys,
        physics=Physics.PYB,
        pyb_freq=config.simulation_freq_hz,
        ctrl_freq=config.control_freq_hz,
        gui=gui,
    )
    mass_factor = None if domain_randomization else 1.0
    mass = apply_mass_randomization(
        env,
        config,
        rng=np.random.default_rng(config.seed),
        mass_factor=mass_factor,
    )

    logger = Logger(
        logging_freq_hz=config.control_freq_hz,
        num_drones=1,
        output_folder=output_folder,
    )
    controller = DSLPIDControl(drone_model=DroneModel.CF2X)
    action = np.zeros((1, 4))
    start = time.time()

    print(f"PID: симуляция запущена, масса дрона {mass:.6f} кг")
    try:
        for i in range(int(duration_sec * env.CTRL_FREQ)):
            obs, _, _, _, _ = env.step(action)
            target_pos, target_vel = circle_reference(i / env.CTRL_FREQ, config)
            action_pid, _, _ = controller.computeControlFromState(
                control_timestep=env.CTRL_TIMESTEP,
                state=obs[0],
                target_pos=target_pos,
                target_vel=target_vel,
                target_rpy=config.initial_rpys[0],
            )
            action[0, :] = action_pid

            logger.log(
                drone=0,
                timestamp=i / env.CTRL_FREQ,
                state=obs[0],
                control=np.hstack(
                    [target_pos, config.initial_rpys[0], target_vel, np.zeros(3)]
                ),
            )
            env.render()
            if gui:
                sync(i, start, env.CTRL_TIMESTEP)
    finally:
        env.close()

    logger.save()
    print(f"PID: результаты сохранены в {output_folder}")
    if plot:
        logger.plot()


if __name__ == "__main__":
    run()
