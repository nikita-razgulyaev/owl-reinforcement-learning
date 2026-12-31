# Матрица доступности 52 observation features для физического робота

Дата: 25.12.2026

Полная машинно-читаемая таблица: `OBSERVATION_FEATURE_AVAILABILITY_2026-12-25.json` и CSV рядом. Индексы и названия сохранены в порядке `_observe()` текущего `owl_env.py`.

## Сводка

| Диапазон | Количество | Физический источник | Статус |
|---|---:|---|---|
| 0–2 gravity | 3 | MPU6050 normalized accelerometer | Есть телеметрия, но sign/frame/динамика не проверены |
| 3–5 gyro | 3 | MPU6050 gyro | Есть сырая телеметрия, оси/bias не проверены |
| 6–15 joint position | 10 | Нет энкодеров | Недоступно как измерение |
| 16–25 joint velocity | 10 | Нет энкодеров | Недоступно |
| 26–35 last action | 10 | Состояние будущего inference adapter | Внутренне вычислимо, adapter отсутствует |
| 36 command | 1 | Команда locomotion | Не подключена к RL |
| 37–38 gait phase | 2 | Внутренние часы adapter | Вычислимо, но не реализовано и требует provenance |
| 39–48 reference pose delta | 10 | `gait_reference.py` | Вычислимо в Python, но требует подтверждения обучающей ревизии |
| 49 lateral velocity | 1 | Нет датчика скорости | Недоступно |
| 50–51 foot contacts | 2 | Две кнопки стоп | Доступны грубо; отличаются от четырёх toe contacts в симуляции |

## Вывод

В текущем аппаратном составе достоверно не формируется полный observation vector 52. Десять joint positions, десять joint velocities и lateral velocity отсутствуют как независимые измерения. Часть полей может быть внутренним состоянием будущего adapter (last_action, command, phase, reference pose), но это не заменяет недостающую обратную связь. Поэтому production PPO inference adapter пока не реализовывать.

`device_state` содержит внутренние `currentServoAngles` ESP32, то есть последние командные/интерполированные значения; оно не является измерением угла вала. Производная этого значения также не является физической joint velocity.

## Ключевой следующий шаг

Не изменяя checkpoint и семантику PPO, согласовать допустимый способ получения joint position/velocity и lateral velocity. Возможные аппаратные решения требуют отдельного выбора компонентов и пользователя; до этого поля остаются unavailable. Одновременно провести bench-проверку осей, знака и bias MPU6050 и определить timestamp/stale-data handling для 10→50 Hz.
