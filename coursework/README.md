# Курсовая работа: PID, PPO и Residual PID + PPO

Собственные файлы проекта находятся в `coursework/`; исходная библиотека `gym-pybullet-drones` сохранена отдельно.

## Версия v0.1 — основа и конфигурация

Эта версия сохраняет исходные рабочие скрипты и добавляет `scripts/config.py` с общими параметрами будущих экспериментов. Подключение конфигурации и общей траекторной среды выполняется в v0.2.

- `residual_pid.py` — движение по кругу под управлением PID, сохранение логов и графиков.
- `train_ppo.py` — обучение PPO в исходной среде `HoverAviary`.
- `residual_env.py` — исходная обёртка PID + residual PPO с рандомизацией массы.
- `train_residual.py` — обучение residual-агента.
- `play_ppo.py` — визуализация сохранённой PPO-модели.
- `config.py` — единая конфигурация и функция круговой траектории.

Сохранённые модели в `models/` относятся к исходной задаче зависания (`HoverAviary`).

## Установка

Из корня распакованного репозитория:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e .
```

Для проекта используется Python 3.12. В текущей рабочей копии уже настроенная среда `.venv` в архив не включена.

## Запуск

Команды выполняются из корня репозитория:

```powershell
.\.venv\Scripts\python.exe coursework\scripts\residual_pid.py
.\.venv\Scripts\python.exe coursework\scripts\train_ppo.py
.\.venv\Scripts\python.exe coursework\scripts\train_residual.py
.\.venv\Scripts\python.exe coursework\scripts\play_ppo.py
```

Обучение и визуализация в v0.1 открывают окно PyBullet. Модели сохраняются в `coursework/models/`, результаты PID — в `coursework/results/`.
