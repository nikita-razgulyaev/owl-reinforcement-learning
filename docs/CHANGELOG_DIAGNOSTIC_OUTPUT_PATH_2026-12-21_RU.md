# Changelog: организация выходных папок диагностики

Дата: 21.12.2026

## Проблема

Пользователь запускал скрипт из корня Git-репозитория и передавал относительный путь `--output-dir diagnostics_policy_005`. `Path(args.output_dir)` разрешал его от `Path.cwd()`, поэтому новая папка появлялась непосредственно в корне репозитория.

## Исправление

Относительные выходные пути теперь разрешаются относительно расположения диагностического скрипта внутри `experiments/` в следующих файлах:

- `experiments/diagnose_policy_distribution.py`
- `experiments/diagnose_checkpoint_sweep.py`
- `experiments/diagnose_command_sweep.py`
- `experiments/diagnose_rollout_v2.py`

`diagnose_rollout.py` уже формировал output path от каталога самого скрипта, поэтому его поведение не менялось.

У `diagnose_policy_distribution.py` и `diagnose_checkpoint_sweep.py` при неуказанном `--output-dir` дополнительно используется timestamp-подкаталог. Это предотвращает случайное перезаписывание результатов разных запусков.

## Результат пользователя при 0.05 м/с

В архив добавлены его оригинальные CSV/JSON в `experiments/diagnostics_policy_005/`. Сам summary сохранён с дополнительным полем `transfer_archive_relative_path`; исходные значения `files` сохранены, чтобы не искажать контекст первоначального запуска.

## Проверки

- Python syntax compilation для всех диагностических Python-скриптов прошла успешно.
- Реальный запуск MuJoCo после изменения output path в этой среде не выполнялся.
