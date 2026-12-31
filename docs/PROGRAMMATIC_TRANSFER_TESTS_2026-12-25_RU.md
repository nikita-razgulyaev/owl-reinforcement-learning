# Программные тесты переноса без подключения робота

Дата: 25.12.2026

## Что добавлено

Каталог `transfer_tests/` содержит независимый офлайн-контур проверки:

- `transfer_contract_harness.py` — проверка формы observation (52), action (10), finite values, clip/locked action channels, формы IMU-пакета, точного набора шести каналов ног и диапазона градусов для fake actuator.
- `FakeServoStreams` моделирует строгое разделение command и measurement: `device_state` обновляет command, но не создаёт encoder measurement.
- `FakeActuator` — только программная заглушка. Она принимает уже откалиброванные целые градусы для каналов 7, 8, 9, 11, 12, 13; не управляет GPIO/PCA9685 и не конвертирует PPO action в градусы.
- `fixtures/synthetic_esp32_replay.jsonl` — синтетические примеры формата, не реальные записи с платы.
- `test_transfer_contract.py` — 10 unit/replay checks.
- `audit_checkpoint_provenance.py` — читает только metadata checkpoint ZIP; не загружает и не исполняет PPO policy.

Команда из корня пакета:

```bash
python -m unittest discover -s owl-reinforcement-learning/transfer_tests -v
python owl-reinforcement-learning/transfer_tests/audit_checkpoint_provenance.py
python tools/audit_transfer_contract.py
```

## Результаты

- Unit/replay tests: 10/10 passed.
- Static source audit: 19/19 checks passed. Две новые проверки фиксируют, что firmware строит `gravity_body` из нормированного accelerometer, тогда как MuJoCo использует вектор гравитации `[0,0,-1]`, и что IMU обновляется номинально 10 Гц при частоте шага PPO 50 Гц.
- Checkpoint provenance audit: подтверждены SB3 2.9.2, observation shape 52, action shape 10, action bounds [-1,1], net_arch [64,64], counters 200 000 / target 2 000 000 для checkpoint 200k. Для 2M checkpoint counters 2 000 000 / target 2 000 000.
- В checkpoint ZIP отсутствует сериализованная training environment (`env` is null), исходный git commit/hash не записан; в архиве исходников нет `.git`. Следовательно, текущими файлами нельзя криптографически доказать точную ревизию `owl_env.py`, `gait_reference.py` и XML, использованную при обучении.

## Существенные ограничения

1. `FakeActuator` проверяет только маршрутизацию и диапазон. Он не подтверждает servo offsets, направления, K_i, скорость, момент, люфт или реальное положение суставов.
2. Синтетический replay проверяет формат и валидацию пакетов, но не воспроизводит полную обработку реального WebSocket-сервера и не является логом физического робота.
3. `gravity_body` из firmware — нормированный вектор измеренного ускорения. На неподвижном датчике это направление specific force, которое при совпадающих осях обычно противоположно направлению вектора гравитации MuJoCo. Ориентация монтажа MPU6050 ещё не подтверждена; физические оси и знак нельзя окончательно зафиксировать без стендовой проверки. При динамическом ускорении нормированный accelerometer также не является точной оценкой gravity.
4. 10 Гц IMU нельзя считать эквивалентом 50 Гц свежих измерений. Для будущего adapter нужны timestamp, sample-and-hold/interpolation policy, stale-data timeout и отдельно описанная семантика всех 52 features.
5. В шести суставах нет подтверждённых независимых датчиков угла/скорости. Не подменять эти поля нулями или derivative от command.

## Что намеренно не делалось

- PPO checkpoint не загружался и не запускался.
- PPO, reward, observation/action semantics и training code не менялись.
- Не создан production inference adapter и не выбраны формулы перевода action в градусы.
- Сервер и прошивка не запускались; Arduino build не выполнялся.
- Робот не подключался, сервы не двигались.

## Следующее безопасное действие

Собрать реальные обезличенные записи `imu_contacts` и `device_state` с платы в покое и при ручном наклоне корпуса (сервы отключены/обесточены либо механически безопасны). Сверить направление осей и знаки gyro/accel/gravity. Отдельно решить, какие observation features физически измеримы, прежде чем писать PPO inference adapter.
