"""Формирование краткого отчёта из фактических CSV результатов."""
import json
from pathlib import Path

import pandas as pd

from config import MODELS_DIR, RESULTS_DIR


def _table(frame: pd.DataFrame, columns, labels):
    lines = ["| " + " | ".join(labels) + " |", "|" + "|".join(["---"] * len(labels)) + "|"]
    for _, row in frame.iterrows():
        values = []
        for column in columns:
            value = row[column]
            if isinstance(value, float):
                values.append(f"{value:.4f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def generate_report(results_dir=RESULTS_DIR / "final"):
    output_dir = Path(results_dir)
    overall = pd.read_csv(output_dir / "summary_overall.csv")
    best = pd.read_csv(output_dir / "best_models.csv")
    config = json.loads((output_dir / "evaluation_config.json").read_text(encoding="utf-8"))

    pivot = overall.pivot(index="variant", columns="condition")
    rows = []
    def value(variant, metric, condition):
        try:
            return pivot.loc[variant, (metric, condition)]
        except KeyError:
            return float("nan")

    for variant in pivot.index:
        rows.append({
            "variant": variant,
            "in_rmse": value(variant, "rmse_mean_m", "in_range_0.8_1.2"),
            "zero_rmse": value(variant, "rmse_mean_m", "zero_shot"),
            "in_success": 100 * value(variant, "success_rate", "in_range_0.8_1.2"),
            "zero_success": 100 * value(variant, "success_rate", "zero_shot"),
        })
    comparison = pd.DataFrame(rows).sort_values("zero_rmse")

    metadata_rows = []
    for path in sorted(MODELS_DIR.glob("*_metadata.json")):
        metadata_rows.append(json.loads(path.read_text(encoding="utf-8")))
    training = pd.DataFrame(metadata_rows)
    if not training.empty:
        training[["run_name", "seed", "requested_timesteps", "actual_timesteps"]].to_csv(
            output_dir / "training_runs.csv", index=False
        )

    best_row = comparison.iloc[0]
    report = f"""# Результаты экспериментов по управлению квадрокоптером

## Протокол

- Контроллеры: классический PID, PPO и Hybrid (PID + Residual PPO).
- Обучающие seed: {config['seeds']}.
- Коэффициенты массы: {config['mass_factors']}.
- Обучающий диапазон: 0,8–1,2; остальные значения являются zero-shot.
- Успешный эпизод: {config['success_definition']}.
- Метрика ошибки: RMSE евклидовой ошибки положения по всем шагам эпизода.
- Все контроллеры стартуют в одной точке круговой траектории; масса задаётся явно и одинаково для сравниваемых запусков.
- Для каждого RL-варианта используются независимо обученные модели с разными seed. PID детерминирован и не требует обучения.

## Сводное сравнение

{_table(comparison, ['variant', 'in_rmse', 'zero_rmse', 'in_success', 'zero_success'], ['Вариант', 'RMSE внутри ±20 %, м', 'Zero-shot RMSE, м', 'Успех внутри, %', 'Zero-shot успех, %'])}

По минимальному среднему zero-shot RMSE в данной серии лидирует **{best_row['variant']}**: {best_row['zero_rmse']:.4f} м. Это результат конкретной серии, а не общее доказательство преимущества подхода.

## Выбранные модели

Используются только финальные PPO и Hybrid-модели. Для каждой модели приведён seed обучения и RMSE внутри обучающего диапазона.

{_table(best, ['variant', 'training_seed', 'in_range_rmse_m'], ['Вариант', 'Seed', 'RMSE внутри диапазона, м'])}

## Графики

- [Робастность к изменению массы](robustness_by_mass.png)
- [Сравнение внутри диапазона и zero-shot](overall_comparison.png)
- [Траектории при номинальной массе](trajectories_nominal.png)
- [Кривые обучения](training_curves.png)

## Файлы данных

- `episode_metrics.csv` — одна строка на эпизод.
- `step_metrics.csv` — пошаговые состояния, цели, ошибки и награды.
- `summary_by_mass.csv` — статистика по каждому коэффициенту массы.
- `summary_overall.csv` — сравнение внутри диапазона и вне его.
- `training_runs.csv` — фактический бюджет всех обучений.
- `best_models.csv` — выбранные модели и пути к ним.

## Ограничения

Результаты относятся к симулятору PyBullet, одной круговой траектории и выбранному бюджету PPO. Небольшое число seed не заменяет полноценный статистический анализ. Для выводов о SOTA необходимы дополнительные траектории, возмущения и более широкий подбор гиперпараметров.
"""
    (output_dir / "experiment_summary.md").write_text(report, encoding="utf-8")
    print(f"Отчёт сохранён в {output_dir / 'experiment_summary.md'}")


if __name__ == "__main__":
    generate_report()
