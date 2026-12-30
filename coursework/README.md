# PID, PPO и Residual PID + PPO для квадрокоптера

Курсовой проект по отслеживанию круговой траектории в PyBullet. В архив включены только выбранные параметры, два обученных RL-агента, сценарии запуска и итоговые результаты. 

Собственные файлы находятся в `coursework/` и отделены от исходной библиотеки `gym-pybullet-drones`.

## Сравниваемые контроллеры

- **PID** — классический контроллер из библиотеки.
- **PPO_DR** — PPO с прямым управлением моторами и Domain Randomization.
- **Hybrid_DR** — PID + Residual PPO с Domain Randomization.

При обучении масса дрона изменяется в диапазоне 0,8–1,2 от номинальной массы 0,027 кг. Траектория — окружность радиусом 0,5 м на высоте 1 м с периодом 10 с.

## Структура `coursework/`

- `scripts/config.py` - источник конечных параметров эксперимента.
- `scripts/trajectory_env.py` - общая круговая траектория, награда и Domain Randomization.
- `scripts/residual_env.py` - среда Hybrid: суммирование PID и residual-команды PPO.
- `scripts/experiment_utils.py` - создание PPO с параметрами выбранного метода.
- `scripts/residual_pid.py` - демонстрация классического PID.
- `scripts/train_ppo.py` - обучение финального PPO.
- `scripts/train_residual.py` - обучение финального Residual PPO.
- `scripts/play_ppo.py`, `scripts/play_residual.py` - проигрывание обученных моделей.
- `scripts/evaluate.py` - оценка трёх контроллеров в одинаковых условиях.
- `scripts/plot_results.py` - построение итоговых графиков.
- `scripts/report_results.py` - формирование отчёта по CSV.
- `models/` - две финальные модели, их metadata и итоговые кривые обучения.
- `results/final/` - метрики, сводные таблицы, графики и отчёт.
- `tests/` - проверки среды и контроллеров.

## Установка

Рекомендуется Python 3.12. Команды выполняются из корня `gym-pybullet-drones`:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e .
```

Для кнопки запуска в VS Code выберите интерпретатор `.\.venv\Scripts\python.exe`.

## Запуск готовых моделей

Обученные модели уже включены в состав репозитория:

```powershell
# Классический PID
.\.venv\Scripts\python.exe coursework\scripts\residual_pid.py

# PPO; по умолчанию масса выбирается через DR, как при обучении
.\.venv\Scripts\python.exe coursework\scripts\play_ppo.py

# Hybrid: PID + Residual PPO
.\.venv\Scripts\python.exe coursework\scripts\play_residual.py

# Дополнительная диагностика PPO на фиксированной массе 0,9
.\.venv\Scripts\python.exe coursework\scripts\play_ppo.py --mass-factor 0.9
```

Параметр `--mass-factor` предназначен только для диагностики и не заменяет основной DR-запуск или сравнительную оценку. Для запуска без графического окна следует добавить`--no-gui`; число шагов можно задать через `--steps`.

## Повторное обучение

Эти команды переобучают агентов и заменяют соответствующие финальные модели, metadata и monitor CSV:

```powershell
.\.venv\Scripts\python.exe coursework\scripts\train_ppo.py
.\.venv\Scripts\python.exe coursework\scripts\train_residual.py
```


## Конечные параметры

| Параметр | PPO | Residual PPO |
|---|---:|---:|
| Seed | 42 | 43 |
| Запрошенные шаги | 500 000 | 50 000 |
| Learning rate | 0,0001 | 0,0003 |
| `n_steps` | 4096 | 2048 |
| Batch size | 256 | 64 |
| Gamma | 0,999 | 0,99 |
| GAE lambda | 0,95 | 0,95 |
| Clip range | 0,2 | 0,2 |
| `log_std_init` | −1,0 | −1,5 |
| Сеть | 128 × 128 | 64 × 64 |
| gSDE | Да, `sde_sample_freq=4` | Нет |

Для Hybrid максимальная residual-поправка равна 500 RPM на мотор. Оба RL-агента обучены с DR массы 0,8–1,2.

## Оценка и результаты

```powershell
# 3 контроллера × 11 коэффициентов массы = 33 эпизода
.\.venv\Scripts\python.exe coursework\scripts\evaluate.py

# Графики и текстовый отчёт
.\.venv\Scripts\python.exe coursework\scripts\plot_results.py
.\.venv\Scripts\python.exe coursework\scripts\report_results.py

# Автоматические тесты
.\.venv\Scripts\python.exe -m pytest coursework/tests -q
```

Коэффициенты массы: 0,5; 0,6; 0,7; 0,8; 0,9; 1,0; 1,1; 1,2; 1,3; 1,4; 1,5. Значения 0,8–1,2 относятся к обучающему диапазону, остальные - к zero-shot. Начальное состояние, eval seed и масса совпадают для сравниваемых контроллеров. Успех — 480 шагов без падения или преждевременного прерывания.

### Фактические результаты включённых моделей

| Контроллер | RMSE внутри ±20 %, м | Zero-shot RMSE, м | Успех внутри | Zero-shot успех | Всего успешных |
|---|---:|---:|---:|---:|---:|
| PID | 0,0297 | 0,1444 | 100 % | 50 % | 8 / 11 |
| PPO_DR | 0,8666 | 0,9411 | 40 % | 0 % | 2 / 11 |
| Hybrid_DR | 0,0295 | 0,1153 | 100 % | 50 % | 8 / 11 |

PPO завершает полные эпизоды только при коэффициентах массы 0,9 и 1,0. В стандартном DR-проигрывании с коэффициентом 1,1096 эпизод завершается после 143 шагов со средней ошибкой 0,6069 м. PID и Hybrid досрочно завершаются при коэффициентах 0,5–0,7; при 1,3–1,5 оба проходят все 480 шагов. Поэтому результаты не следует представлять как универсальную устойчивость любого из контроллеров.

`results/final/` содержит:

- `episode_metrics.csv` и `step_metrics.csv` - эпизодные и пошаговые данные;
- `summary_by_mass.csv` и `summary_overall.csv` - сравнительные таблицы;
- `training_runs.csv` и `best_models.csv` - сведения о финальных обучениях и моделях;
- `evaluation_config.json` - точная конфигурация оценки;
- `robustness_by_mass.png`, `overall_comparison.png`, `trajectories_nominal.png`, `training_curves.png`;
- `experiment_summary.md` - отчёт.

Результаты получены в симуляторе PyBullet для круговой траектории и финальных моделей PPO и Residual PPO.