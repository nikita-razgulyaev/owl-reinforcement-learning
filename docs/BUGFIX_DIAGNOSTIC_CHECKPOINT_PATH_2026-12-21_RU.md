# Исправление пути к checkpoint в диагностике

Дата: 21.12.2026

## Симптом

Запуск `python experiments/diagnose_policy_distribution.py ...` завершался с `FileNotFoundError` для `runs\owl_bird_fixed_track_2000000_steps.zip.zip`.

## Причина

Stable-Baselines3 автоматически добавляет суффикс `.zip` при загрузке модели. Скрипт передавал путь, уже содержащий `.zip`, из-за чего SB3 искал файл с двойным расширением. Дополнительно прежняя логика определения корня проекта была привязана к структуре transfer-архива и не была надёжна при копировании `experiments/` в обычный Git-репозиторий.

## Исправление

- Скрипт определяет `PROJECT_ROOT` по наличию `owl_env.py` в одном из двух поддерживаемых расположений.
- По умолчанию checkpoint берётся из `runs/` обнаруженного проекта.
- Для `--model` разрешены оба варианта: путь с `.zip` и без него. Перед вызовом `PPO.load()` расширение снимается, если оно уже указано.
- Добавлена проверка существования checkpoint с понятной ошибкой.

## Команда запуска

Из корня Git-репозитория `owl-reinforcement-learning`:

```powershell
python experiments/diagnose_policy_distribution.py --command 0.02 --cycles 2 --output-dir diagnostics_policy_002
```

Если checkpoint лежит не в `runs/`, укажите путь явно (оба варианта допустимы):

```powershell
python experiments/diagnose_policy_distribution.py --model runs/owl_bird_fixed_track_2000000_steps.zip --command 0.02 --cycles 2 --output-dir diagnostics_policy_002
```

или

```powershell
python experiments/diagnose_policy_distribution.py --model runs/owl_bird_fixed_track_2000000_steps --command 0.02 --cycles 2 --output-dir diagnostics_policy_002
```

## Статус проверки

Выполнена синтаксическая проверка Python. Загрузка checkpoint через SB3 и запуск MuJoCo не выполнялись в среде сборки архива; требуется повторить команду на компьютере пользователя. Исправление не меняет checkpoint, observation, action mapping или параметры PPO.
