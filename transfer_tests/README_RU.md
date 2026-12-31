# Offline transfer harness

Эти тесты не подключаются к роботу. Они проверяют форму и базовые инварианты контракта, а не физическую совместимость PPO.

Из корня архива:

```bash
python -m unittest discover -s owl-reinforcement-learning/transfer_tests -v
```

`FakeActuator` — программная заглушка; входные значения уже должны быть откалиброванными целыми градусами. Преобразование PPO action → servo degrees намеренно отсутствует, поскольку offsets, directions и K_i не измерены.

`fixtures/synthetic_esp32_replay.jsonl` содержит синтетические пакеты для проверки формата, не реальные данные робота.
