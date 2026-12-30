"""Общее создание PPO с одинаковыми гиперпараметрами для всех запусков."""
from stable_baselines3 import PPO

from config import ExperimentConfig


def create_ppo(
    env,
    config: ExperimentConfig,
    verbose: int = 1,
    method: str = "ppo",
) -> PPO:
    if method == "ppo":
        learning_rate = config.ppo_learning_rate
        n_steps = config.ppo_n_steps
        batch_size = config.ppo_batch_size
        gamma = config.ppo_gamma
        log_std_init = config.ppo_log_std_init
        net_arch = list(config.ppo_net_arch)
        use_sde = config.ppo_use_sde
        sde_sample_freq = config.ppo_sde_sample_freq
    elif method == "residual":
        learning_rate = config.residual_ppo_learning_rate
        n_steps = config.residual_ppo_n_steps
        batch_size = config.residual_ppo_batch_size
        gamma = config.residual_ppo_gamma
        log_std_init = config.residual_ppo_log_std_init
        net_arch = [64, 64]
        use_sde = False
        sde_sample_freq = -1
    else:
        raise ValueError("method должен быть 'ppo' или 'residual'")

    return PPO(
        "MlpPolicy",
        env,
        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=batch_size,
        gamma=gamma,
        gae_lambda=config.ppo_gae_lambda,
        clip_range=config.ppo_clip_range,
        policy_kwargs={"log_std_init": log_std_init, "net_arch": net_arch},
        use_sde=use_sde,
        sde_sample_freq=sde_sample_freq,
        seed=config.seed,
        verbose=verbose,
    )
