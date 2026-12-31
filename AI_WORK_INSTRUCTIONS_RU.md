# Инструкции ИИ — PPO / MuJoCo

Перед работой прочитать:
1. `../AI_WORK_INSTRUCTIONS_RU.md`
2. `../PROJECT_STATUS_RU.md`
3. `docs/TRANSFER_STATUS_RU.md`
4. `docs/FAST_PATH_TO_PHYSICAL_TESTS_RU.md`
5. Последний диагностический отчёт по задаче.

## Роль компонента

Обучение, оценка и экспорт PPO политики из MuJoCo. Не реализовывать серверный WebSocket или ESP32 hardware control здесь. Результат этой части — checkpoint + строго определённый контракт observation/action + доказательные логи.

## Контракт текущей среды

- Observation 52 float; Action 10 float in [-1,1].
- Control 50 Hz (0.02 s); MuJoCo timestep 0.005 s, decimation 4.
- `ACTION_SCALE=0.5 rad`, `ACTION_SMOOTHING=0.6`.
- Actions 0,1,5,6 locked; active 2,3,4,7,8,9 map to physical servo IDs 7,8,9,11,12,13.
- Current action target in inspected source: `DEFAULT_POSE + ACTION_SCALE * filtered_action`. Reference gait contributes phase/reference features to observation/reward; do not assume it is direct base target.
- `play.py` predicts deterministically. Keep action order and observation order unchanged unless a versioned migration is deliberately implemented.

## Checkpoints

- Historical baseline: `project/owl-reinforcement-learning-main/runs/owl_bird_fixed_track_2000000_steps.zip`, preserve unchanged.
- Current best simulation candidate: `.../owl_bird_fixed_track_200000_steps.zip`, SHA-256 `38959e4b49a5fcdf7fc560364d238ec60cd2e4892ed44b39612fd542a9d7a4a9`.
- 200k passed 500 steps / 10 s at 0.05 m/s with no termination/truncation; max tilt 12.92°. Saturation remains L tarsus 46%, R tarsus 31.2%, R shin 13.8%. It is not hardware-approved.
- Full results: `experiments/diagnostics_policy_200k_10cycles/` and `docs/DIAGNOSTIC_ANALYSIS_POLICY_200K_10CYCLES_2026-12-25_RU.md`.

## Required next work

1. Продолжить аудит checkpoint training provenance: exact `owl_env.py`, `gait_reference.py`, XML, observation order/scaling, action semantics, reward and joint coordinate axes. SB3 zip does not prove source hashes.
2. Produce a machine-readable observation/action contract with field names, units, normalization, frame conventions, freshness/validity and source.
3. Compare MuJoCo joint ranges and directions with hardware servo mapping.
4. Do not start new broad speed/checkpoint sweeps unless a concrete decision depends on them.
5. Do not retrain or alter checkpoint before the semantic audit and user approval.
6. Never infer servo degree conversion from MuJoCo target deltas. Hardware needs measured `offset_i`, direction and `K_i` per joint.

## Safety and evidence

Simulation-only results are not physical validation. Do not output live hardware commands from this component. Never claim the policy is safe for free-standing walking. Preserve all original checkpoints and diagnostic CSV/JSON. Put new experiment outputs under `experiments/` with unique names.


## Дополнение 25.12.2026 — результаты provenance и offline tests

Checkpoint metadata audit находится в `experiments/checkpoint_provenance_audit_2026-12-25.json`. SB3 2.9.2, obs=[52], action=[10], policy net_arch=[64,64]; 200k checkpoint сохранён на 200 000 шагов при target 2 000 000. Checkpoint не содержит serialized env и source commit/hash, поэтому точный обучающий snapshot не доказан. Не считать текущий `owl_env.py` доказанно идентичным обучающему.

Запуск офлайн-тестов: `python -m unittest discover -s owl-reinforcement-learning/transfer_tests -v`. 10/10 passed. Эти тесты валидируют формы и routing, но не запускают MuJoCo/PPO и не доказывают физическую совместимость. Не добавлять action→degrees конвертацию в FakeActuator.

Гравитационная семантика остаётся blocker: firmware normalized accelerometer и MuJoCo down-vector имеют потенциально противоположный знак при одинаковом frame; физический mount MPU6050 неизвестен. Не менять observation без доказательства семантики checkpoint.


## Дополнение 25.12.2026 — 52 feature availability

См. `docs/OBSERVATION_FEATURE_AVAILABILITY_2026-12-25_RU.md` и JSON/CSV. В текущем hardware set нет независимых joint position/velocity measurements и lateral velocity. IMU/contacts 10 Hz; `last_action`, command, phase и reference pose — внутренние состояния будущего adapter, не датчики. Не собирать полный physical observation из неподтверждённых proxy.
