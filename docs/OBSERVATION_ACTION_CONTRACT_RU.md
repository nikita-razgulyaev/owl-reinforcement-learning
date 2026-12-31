# Контракт observation/action PPO ↔ физический робот

Дата аудита исходника: 25.12.2026  
Источник: `project/owl-reinforcement-learning-main/owl_env.py`, `gait_reference.py`, `owl_biped.xml`, firmware Stage 14 и server Stage 14.

## 1. Observation: 52 float

Порядок сформирован непосредственно в `OwlBipedEnv._observe()` через `np.concatenate`. Порядок суставов: `l_turn`, `l_abduct`, `l_hip`, `l_shin`, `l_tarsus`, затем `r_turn`, `r_abduct`, `r_hip`, `r_shin`, `r_tarsus`.

| Индексы | Размер | Поле | Источник / единицы |
|---:|---:|---|---|
| 0–2 | 3 | `gravity_body` | `R_pelvis.T @ [0,0,-1]`; безразмерный вектор направления гравитации в локальных осях pelvis |
| 3–5 | 3 | `gyro` | MuJoCo sensor `gyro` на site `imu` в pelvis; rad/s |
| 6–15 | 10 | `joint_pos_delta` | `qpos[joints] - DEFAULT_POSE`; rad; порядок 10 суставов выше |
| 16–25 | 10 | `joint_vel_scaled` | `qvel[joints] * 0.1`; исходная величина rad/s, в observation подаётся после умножения на 0.1 |
| 26–35 | 10 | `last_action` | Предыдущее действие после clip [-1,1] и блокировки каналов 0,1,5,6; безразмерное |
| 36 | 1 | `command` | заданная линейная скорость; m/s |
| 37–38 | 2 | `gait_phase` | `[sin(left_phase), cos(left_phase)]`; безразмерное; правая нога имеет сдвиг π при вычислении reference/contact phase |
| 39–48 | 10 | `reference_pose_delta` | `reference_joint_pose - DEFAULT_POSE`; rad; тот же порядок 10 суставов |
| 49 | 1 | `lateral_velocity` | `vel` sensor на site `imu`, компонент `[1]`; m/s в локальных осях site/pelvis |
| 50–51 | 2 | `foot_contacts` | bool→float; сначала левая, затем правая; в симуляции контакт есть, если любой из четырёх toe geoms касается пола |

Размерность: 3+3+10+10+10+1+2+10+1+2 = 52.

## 2. Action: 10 float

Action order совпадает с joint order:

| Индекс | Joint | Статус в текущем env | Физический servo ID |
|---:|---|---|---:|
| 0 | L turn | заблокирован, принудительно 0 | 6 (не управляется PPO) |
| 1 | L abduct | заблокирован, принудительно 0 | нет активного PPO mapping |
| 2 | L hip | активен | 7 |
| 3 | L shin | активен | 8 |
| 4 | L tarsus | активен | 9 |
| 5 | R turn | заблокирован, принудительно 0 | 10 (не управляется PPO) |
| 6 | R abduct | заблокирован, принудительно 0 | нет активного PPO mapping |
| 7 | R hip | активен | 11 |
| 8 | R shin | активен | 12 |
| 9 | R tarsus | активен | 13 |

Action space: Box[-1,1]. Перед применением среда clip-ит action и блокирует индексы 0,1,5,6. Далее применяется EMA:
`filtered_action += 0.6 * (applied - filtered_action)`.
Цель актуатора:
`target = DEFAULT_POSE + 0.5 * filtered_action` (rad), затем clip по joint limits MuJoCo.

**Важно:** `reference_pose` входит в observation и reward, но в текущем inspected source не используется как базовая точка target. Не заменять текущую формулу на `reference_pose + residual` без доказательства, что именно эта семантика использовалась при обучении checkpoint.

## 3. Сопоставление с текущей аппаратурой

Доступно по переданному firmware/server patch:
- IMU: `gyro_rad_s`, `accel_g`, `gravity_body`, примерно 10 Hz.
- Контакты: две дискретные кнопки `left_foot` / `right_foot`.
- Servo commands: 22 канала; фактическое измерение углов валов не подтверждено.
- PPO control target: 50 Hz.

Не подтверждено как реальные измерения:
- 10 joint positions;
- 10 joint velocities;
- lateral velocity;
- 50 Hz fresh IMU data;
- 4 toe-level contacts per foot (есть только одна бинарная кнопка на стопу).

В выбранной ранее архитектуре `command` feedback сервер может знать последний заданный угол, но это не измерение фактического положения сервопривода. Если эти значения используются как proxy, их необходимо маркировать как command-derived estimate, а не encoder measurement, и проверить совместимость с распределением observation при обучении. Для скорости сустава производная команды не равна реальной скорости под нагрузкой.

## 4. Критические несовпадения, требующие проверки

1. **Gravity sign/frame:** MuJoCo формирует вектор гравитации как `[0,0,-1]`, преобразованный в pelvis frame. Firmware формирует `gravity_body` как нормированный accelerometer vector. На неподвижном датчике accelerometer обычно измеряет specific force, поэтому знак/ориентация могут быть противоположны MuJoCo. Проверить на столе и при контролируемых наклонах, определить rotation matrix и sign mapping; не подключать сырые значения без проверки.
2. **Gyro axes:** проверить ориентацию MPU6050 относительно pelvis, порядок осей, знаки и bias. Перевести в rad/s (прошивка уже умножает deg/s на DEG2RAD).
3. **Update rate:** IMU ~10 Hz против PPO 50 Hz. Нужны timestamp, stale-data detection и явно выбранный sample-and-hold/filter policy. Не выдавать повторённый пакет за новое измерение.
4. **Joint position/velocity:** текущий servo command не является feedback с вала. Без энкодеров эти признаки остаются не измеренными. Любая модельная оценка должна быть отдельной и валидированной.
5. **Foot contacts:** две кнопки не эквивалентны MuJoCo contact detection по четырём пальцам каждой лапы; проверить момент срабатывания и bounce/debounce.
6. **Action→servo:** mapping ID известен, но индивидуальные neutral offsets, направление и `K_i` (servo degrees per MuJoCo radian) не откалиброваны в физике. Не применять `0.5 rad` как `±0.5°` или как готовую servo scale.

## 5. Следующие действия

1. Зафиксировать точную обучающую версию среды/checkpoint; SB3 archive не содержит хешей `owl_env.py` и XML.
2. Создать тестовые векторы для 52 features и unit tests, которые проверяют порядок/размерность.
3. Провести IMU static orientation test и контролируемые наклоны; записать преобразование sensor frame→pelvis frame.
4. Решить, допустима ли command-derived оценка суставов для выбранного checkpoint. Если нет — определить необходимые датчики/альтернативную модель и не запускать inference как будто observation полный.
5. Измерить offsets/directions/K_i шести физических сервоприводов на поддержанном роботе.
6. После закрытия пунктов — разработать server-side 50 Hz inference adapter, тестировать на replay данных и fake actuator. Свободная ходьба остаётся запрещённой.

## 6. Ограничения этого аудита

Это чтение текущих исходников, а не доказательство, что эти же файлы использовались для обучения 200k checkpoint. Observation shapes 52/10 совпадают, но семантическая совместимость checkpoint ещё требует подтверждения.
