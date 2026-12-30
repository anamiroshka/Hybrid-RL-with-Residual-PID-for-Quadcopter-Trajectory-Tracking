"""Единая оценка PID, PPO и Hybrid на одинаковых массах и состояниях."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from config import COURSEWORK_DIR, DEFAULT_CONFIG, MODELS_DIR, RESULTS_DIR, ExperimentConfig
from residual_env import ResidualPIDEnv
from trajectory_env import TrajectoryAviary, apply_mass_randomization


VARIANTS = {
    "PID": {"method": "pid", "dr": None, "seed": -1},
    "PPO_DR": {"method": "ppo", "dr": True, "seed": 42},
    "Hybrid_DR": {"method": "residual", "dr": True, "seed": 43},
}
DEFAULT_MASS_FACTORS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5]
_MODEL_CACHE = {}


def experiment_model_path(method: str, domain_randomization: bool, seed: int) -> Path:
    if method == "ppo":
        return MODELS_DIR / "ppo_drone_model.zip"
    if method == "residual":
        return MODELS_DIR / "residual_ppo_model.zip"
    raise ValueError(f"Неизвестный метод: {method}")


def _load_model(path: Path):
    key = str(path.resolve())
    if key not in _MODEL_CACHE:
        if not path.exists():
            raise FileNotFoundError(f"Не найдена модель: {path}")
        _MODEL_CACHE[key] = PPO.load(str(path))
    return _MODEL_CACHE[key]


def run_episode(
    variant: str,
    training_seed: int,
    mass_factor: float,
    eval_seed: int,
    config: ExperimentConfig,
    model_path: Path | None = None,
):
    method = VARIANTS[variant]["method"]
    if method == "ppo":
        env = TrajectoryAviary(config=config, gui=False, domain_randomization=False)
    else:
        env = ResidualPIDEnv(config=config, gui=False, domain_randomization=False)

    model = _load_model(model_path) if method != "pid" else None
    max_steps = int(round(config.episode_duration_sec * config.control_freq_hz))
    rows = []
    errors = []
    rewards = []
    residual_norms = []

    try:
        obs, info = env.reset(seed=eval_seed)
        base_env = env.unwrapped
        mass_kg = apply_mass_randomization(
            base_env, config, mass_factor=mass_factor
        )
        base_env.current_mass_kg = mass_kg

        for step in range(max_steps):
            if method == "pid":
                action = np.zeros(4, dtype=np.float32)
            else:
                action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            error = float(info["tracking_error"])
            errors.append(error)
            rewards.append(float(reward))
            residual = info.get("residual_rpm", np.zeros(4))
            residual_norms.append(float(np.mean(np.abs(residual))))
            rows.append(
                {
                    "variant": variant,
                    "method": method,
                    "training_seed": training_seed,
                    "eval_seed": eval_seed,
                    "mass_factor": mass_factor,
                    "mass_kg": mass_kg,
                    "step": step + 1,
                    "time_sec": info["simulation_time"],
                    "x": float(obs[0]),
                    "y": float(obs[1]),
                    "z": float(obs[2]),
                    "target_x": float(info["target_pos"][0]),
                    "target_y": float(info["target_pos"][1]),
                    "target_z": float(info["target_pos"][2]),
                    "tracking_error": error,
                    "reward": float(reward),
                    "residual_abs_rpm": residual_norms[-1],
                }
            )
            if terminated or truncated:
                break
    finally:
        env.close()

    steps_completed = len(errors)
    if terminated:
        outcome = "crash_or_tilt"
    elif truncated and steps_completed < max_steps:
        outcome = "safety_truncation"
    else:
        outcome = "completed"
    error_array = np.asarray(errors, dtype=np.float64)
    episode = {
        "variant": variant,
        "method": method,
        "training_seed": training_seed,
        "eval_seed": eval_seed,
        "mass_factor": mass_factor,
        "mass_kg": mass_kg,
        "steps": steps_completed,
        "duration_sec": float(info["simulation_time"]),
        "mean_error_m": float(np.mean(error_array)),
        "rmse_m": float(np.sqrt(np.mean(error_array**2))),
        "max_error_m": float(np.max(error_array)),
        "final_error_m": float(error_array[-1]),
        "total_reward": float(np.sum(rewards)),
        "mean_residual_abs_rpm": float(np.mean(residual_norms)),
        "success": int(outcome == "completed"),
        "crashed": int(terminated),
        "outcome": outcome,
    }
    return episode, rows


def _summaries(episodes: pd.DataFrame):
    aggregations = {
        "episodes": ("rmse_m", "size"),
        "mean_error_m": ("mean_error_m", "mean"),
        "rmse_mean_m": ("rmse_m", "mean"),
        "rmse_std_m": ("rmse_m", lambda values: float(np.std(values, ddof=0))),
        "max_error_m": ("max_error_m", "max"),
        "success_rate": ("success", "mean"),
        "crash_rate": ("crashed", "mean"),
        "mean_residual_abs_rpm": ("mean_residual_abs_rpm", "mean"),
    }
    by_mass = (
        episodes.groupby(["variant", "mass_factor"], as_index=False)
        .agg(**aggregations)
        .sort_values(["variant", "mass_factor"])
    )
    with_condition = episodes.copy()
    with_condition["condition"] = np.where(
        with_condition["mass_factor"].between(0.8, 1.2),
        "in_range_0.8_1.2",
        "zero_shot",
    )
    overall = (
        with_condition.groupby(["variant", "condition"], as_index=False)
        .agg(**aggregations)
        .sort_values(["variant", "condition"])
    )
    return by_mass, overall


def _save_best_models(episodes: pd.DataFrame, output_dir: Path):
    in_range = episodes[
        (episodes["method"] != "pid")
        & episodes["mass_factor"].between(0.8, 1.2)
    ]
    scores = (
        in_range.groupby(["variant", "method", "training_seed"], as_index=False)["rmse_m"]
        .mean()
    )
    best_rows = []
    for variant, group in scores.groupby("variant"):
        best = group.sort_values("rmse_m").iloc[0]
        dr = VARIANTS[variant]["dr"]
        model_path = experiment_model_path(best["method"], dr, int(best["training_seed"]))
        best_rows.append(
            {
                "variant": variant,
                "training_seed": int(best["training_seed"]),
                "in_range_rmse_m": float(best["rmse_m"]),
                "model_path": str(model_path.relative_to(COURSEWORK_DIR.parent)),
            }
        )
    pd.DataFrame(best_rows).to_csv(output_dir / "best_models.csv", index=False)


def evaluate_models(
    seeds=None,
    mass_factors=DEFAULT_MASS_FACTORS,
    variants=None,
    output_dir: Path | None = None,
    config: ExperimentConfig = DEFAULT_CONFIG,
):
    output_dir = output_dir or RESULTS_DIR / "final"
    output_dir.mkdir(parents=True, exist_ok=True)
    variants = list(variants or VARIANTS.keys())
    episode_rows = []
    step_rows = []

    for variant in variants:
        method = VARIANTS[variant]["method"]
        dr = VARIANTS[variant]["dr"]
        run_seeds = [VARIANTS[variant]["seed"]]
        for training_seed in run_seeds:
            model_path = (
                experiment_model_path(method, dr, training_seed)
                if method != "pid" else None
            )
            for mass_factor in mass_factors:
                episode, steps = run_episode(
                    variant=variant,
                    training_seed=training_seed,
                    mass_factor=float(mass_factor),
                    eval_seed=1_000,
                    config=config,
                    model_path=model_path,
                )
                episode_rows.append(episode)
                step_rows.extend(steps)
                print(
                    f"{variant} seed={training_seed} mass={mass_factor:.1f}: "
                    f"RMSE={episode['rmse_m']:.4f} м, {episode['outcome']}",
                    flush=True,
                )

    episodes = pd.DataFrame(episode_rows)
    episodes.to_csv(output_dir / "episode_metrics.csv", index=False)
    pd.DataFrame(step_rows).to_csv(output_dir / "step_metrics.csv", index=False)
    by_mass, overall = _summaries(episodes)
    by_mass.to_csv(output_dir / "summary_by_mass.csv", index=False)
    overall.to_csv(output_dir / "summary_overall.csv", index=False)
    _save_best_models(episodes, output_dir)
    (output_dir / "evaluation_config.json").write_text(
        json.dumps(
            {
                "seeds": sorted({
                    VARIANTS[variant]["seed"]
                    for variant in variants
                    if VARIANTS[variant]["method"] != "pid"
                }),
                "mass_factors": list(mass_factors),
                "variants": variants,
                "eval_seed": 1_000,
                "success_definition": "480 шагов без падения или преждевременного прерывания",
                "config": asdict(config),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Результаты сохранены в {output_dir}", flush=True)
    return episodes, by_mass, overall


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mass-factors", type=float, nargs="+", default=DEFAULT_MASS_FACTORS)
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR / "final")
    args = parser.parse_args()
    evaluate_models(
        mass_factors=args.mass_factors,
        variants=args.variants,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
