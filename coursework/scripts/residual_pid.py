"""Гибридный контроль (PID + Residual RL)"""
import os
import time
from pathlib import Path

import numpy as np
import pybullet as p
import matplotlib.pyplot as plt

from gym_pybullet_drones.utils.enums import DroneModel, Physics
from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.utils.Logger import Logger
from gym_pybullet_drones.utils.utils import sync

# Настройки по умолчанию
DEFAULT_DRONES = DroneModel("cf2x")
DEFAULT_NUM_DRONES = 1  
DEFAULT_PHYSICS = Physics("pyb")
DEFAULT_GUI = True
DEFAULT_PLOT = True
DEFAULT_SIMULATION_FREQ_HZ = 240
DEFAULT_CONTROL_FREQ_HZ = 48
DEFAULT_DURATION_SEC = 10
DEFAULT_OUTPUT_FOLDER = str(Path(__file__).resolve().parents[1] / "results")

def run(
        drone=DEFAULT_DRONES,
        num_drones=DEFAULT_NUM_DRONES,
        physics=DEFAULT_PHYSICS,
        gui=DEFAULT_GUI,
        plot=DEFAULT_PLOT,
        simulation_freq_hz=DEFAULT_SIMULATION_FREQ_HZ,
        control_freq_hz=DEFAULT_CONTROL_FREQ_HZ,
        duration_sec=DEFAULT_DURATION_SEC,
        output_folder=DEFAULT_OUTPUT_FOLDER
        ):
    # Инициализация начальных позиций 
    H = .1
    INIT_XYZS = np.array([[0, 0, H] for i in range(num_drones)])
    INIT_RPYS = np.array([[0, 0, 0] for i in range(num_drones)])

    # Инициализация траектории (круг)
    PERIOD = 10
    NUM_WP = control_freq_hz * PERIOD
    TARGET_POS = np.zeros((NUM_WP, 3))
    R = .5  # Радиус круга
    for i in range(NUM_WP):
        TARGET_POS[i, :] = R * np.cos((i / NUM_WP) * (2 * np.pi) + np.pi / 2), R * np.sin((i / NUM_WP) * (2 * np.pi) + np.pi / 2), H
    wp_counters = np.array([0 for i in range(num_drones)])

    # Создание среды симуляции
    env = CtrlAviary(drone_model=drone,
                     num_drones=num_drones,
                     initial_xyzs=INIT_XYZS,
                     initial_rpys=INIT_RPYS,
                     physics=physics,
                     pyb_freq=simulation_freq_hz,
                     ctrl_freq=control_freq_hz,
                     gui=gui)

    PYB_CLIENT = env.getPyBulletClient()

    # Инициализация логгера 
    logger = Logger(logging_freq_hz=control_freq_hz,
                    num_drones=num_drones,
                    output_folder=output_folder)

    # Инициализация PID-контроллера 
    ctrl = [DSLPIDControl(drone_model=drone) for i in range(num_drones)]

    # Запуск симуляции 
    action = np.zeros((num_drones, 4))
    START = time.time()
    
    print("Симуляция запущена...")

    for i in range(0, int(duration_sec * env.CTRL_FREQ)):
        
        # Шаг симуляции 
        obs, reward, terminated, truncated, info = env.step(action)

        # Вычисление управления PID 
        for j in range(num_drones):
            # Базовая команда от PID
            action_pid, _, _ = ctrl[j].computeControlFromState(
                control_timestep=env.CTRL_TIMESTEP,
                state=obs[j],
                target_pos=TARGET_POS[wp_counters[j], :],
                target_rpy=INIT_RPYS[j, :]
            )
            
            # ===================================================
            # ЗДЕСЬ ПОЗЖЕ БУДЕТ НЕЙРОСЕТЬ (Residual RL)
            action_rl = np.zeros(4) 
            action[j, :] = action_pid + action_rl
            # ===================================================

        # Переход к следующей точке 
        for j in range(num_drones):
            wp_counters[j] = wp_counters[j] + 1 if wp_counters[j] < (NUM_WP - 1) else 0

        # Логирование 
        for j in range(num_drones):
            logger.log(drone=j,
                       timestamp=i / env.CTRL_FREQ,
                       state=obs[j],
                       control=np.hstack([TARGET_POS[wp_counters[j], :], INIT_RPYS[j, :], np.zeros(6)]))

        
        env.render()

        # Синхронизация времени
        if gui:
            sync(i, START, env.CTRL_TIMESTEP)

    env.close()
    logger.save()
    
    if plot:
        logger.plot()

if __name__ == "__main__":
    run()