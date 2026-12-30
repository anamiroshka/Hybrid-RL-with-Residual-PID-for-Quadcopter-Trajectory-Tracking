"""Построение сравнительных графиков по результатам evaluate.py."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import MODELS_DIR, RESULTS_DIR


LABELS = {
    "PID": "PID",
    "PPO_DR": "PPO with DR",
    "Hybrid_DR": "Hybrid with DR",
}
COLORS = {
    "PID": "black",
    "PPO_DR": "tab:blue",
    "Hybrid_DR": "tab:red",
}


def _save(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_robustness(summary: pd.DataFrame, output_dir: Path):
    fig, axes = plt.subplots(2, 1, figsize=(10, 9), sharex=True)
    for variant in LABELS:
        data = summary[summary["variant"] == variant].sort_values("mass_factor")
        if data.empty:
            continue
        x = data["mass_factor"].to_numpy()
        y = data["rmse_mean_m"].to_numpy()
        std = data["rmse_std_m"].fillna(0).to_numpy()
        axes[0].plot(x, y, marker="o", label=LABELS[variant], color=COLORS[variant])
        axes[0].fill_between(x, np.maximum(0, y - std), y + std, alpha=0.12, color=COLORS[variant])
        axes[1].plot(x, 100 * data["success_rate"], marker="o", label=LABELS[variant], color=COLORS[variant])
    for ax in axes:
        ax.axvspan(0.8, 1.2, color="gray", alpha=0.10, label="Training range" if ax == axes[0] else None)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Episode RMSE, m")
    axes[0].set_title("Robustness to mass variation")
    axes[0].legend(ncol=3)
    axes[1].set_ylabel("Completed episodes, %")
    axes[1].set_xlabel("Mass factor (actual mass / nominal mass)")
    axes[1].set_ylim(-5, 105)
    _save(fig, output_dir / "robustness_by_mass.png")


def plot_overall(overall: pd.DataFrame, output_dir: Path):
    variants = [v for v in LABELS if v in set(overall["variant"])]
    conditions = ["in_range_0.8_1.2", "zero_shot"]
    x = np.arange(len(variants))
    width = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for index, condition in enumerate(conditions):
        subset = overall[overall["condition"] == condition].set_index("variant")
        rmse = [subset.loc[v, "rmse_mean_m"] if v in subset.index else np.nan for v in variants]
        success = [100 * subset.loc[v, "success_rate"] if v in subset.index else np.nan for v in variants]
        offset = (index - 0.5) * width
        axes[0].bar(x + offset, rmse, width, label=condition)
        axes[1].bar(x + offset, success, width, label=condition)
    for ax in axes:
        ax.set_xticks(x, [LABELS[v] for v in variants], rotation=20, ha="right")
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Mean episode RMSE, m")
    axes[1].set_ylabel("Completed episodes, %")
    axes[1].set_ylim(0, 105)
    axes[0].legend(title="Test conditions")
    _save(fig, output_dir / "overall_comparison.png")


def plot_trajectories(steps: pd.DataFrame, output_dir: Path):
    nominal = steps[np.isclose(steps["mass_factor"], 1.0)]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for variant in LABELS:
        data = nominal[nominal["variant"] == variant]
        if data.empty:
            continue
        axes[0].plot(data["x"], data["y"], label=LABELS[variant], color=COLORS[variant])
        axes[1].plot(data["time_sec"], data["z"], label=LABELS[variant], color=COLORS[variant])
    reference = nominal[nominal["variant"] == "PID"]
    if not reference.empty:
        axes[0].plot(reference["target_x"], reference["target_y"], "--", color="gray", label="Reference")
        axes[1].plot(reference["time_sec"], reference["target_z"], "--", color="gray", label="Reference")
    axes[0].set_xlabel("X, m")
    axes[0].set_ylabel("Y, m")
    axes[0].set_aspect("equal", adjustable="box")
    axes[0].set_title("Nominal mass: XY trajectory")
    axes[1].set_xlabel("Time, s")
    axes[1].set_ylabel("Z, m")
    axes[1].set_title("Altitude tracking")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend()
    _save(fig, output_dir / "trajectories_nominal.png")


def plot_training(output_dir: Path):
    runs = [
        ("PPO with DR", MODELS_DIR / "ppo_training_monitor.csv"),
        ("Residual PPO with DR", MODELS_DIR / "residual_training_monitor.csv"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, (label, monitor) in zip(axes, runs):
        if not monitor.exists():
            continue
        data = pd.read_csv(monitor, skiprows=1)
        if data.empty:
            continue
        ax.plot(data["l"].cumsum(), data["r"].rolling(10, min_periods=1).mean())
        ax.set_title(label)
        ax.set_xlabel("Training timesteps")
        ax.set_ylabel("Episode reward (10-episode average)")
        ax.grid(alpha=0.25)
    _save(fig, output_dir / "training_curves.png")


def generate_plots(results_dir=RESULTS_DIR / "final"):
    output_dir = Path(results_dir)
    by_mass = pd.read_csv(output_dir / "summary_by_mass.csv")
    overall = pd.read_csv(output_dir / "summary_overall.csv")
    steps = pd.read_csv(output_dir / "step_metrics.csv")
    plot_robustness(by_mass, output_dir)
    plot_overall(overall, output_dir)
    plot_trajectories(steps, output_dir)
    plot_training(output_dir)
    print(f"Графики сохранены в {output_dir}")


if __name__ == "__main__":
    generate_plots()
