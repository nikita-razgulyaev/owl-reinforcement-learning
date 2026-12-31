#!/usr/bin/env python3
"""
Диагностика PPO-политики совы без изменения checkpoint и параметров обучения.

Запуск из корня проекта:
  python diagnose_rollout.py --model runs/owl_bird_fixed_track_2000000_steps.zip --cycles 8

Результат:
  diagnostics/ppo_rollout.csv
  diagnostics/ppo_rollout_summary.json

Скрипт использует тот же OwlBipedEnv.step(), что и play.py:
  - deterministic PPO inference;
  - clip [-1, 1] и блокировку turn/abduct выполняет сама среда;
  - штатный EMA и ACTION_SCALE остаются без изменений.
При падении симуляции запись останавливается, уже собранные данные сохраняются.
"""

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from owl_env import (
    ACTION_SCALE,
    ACTION_SMOOTHING,
    DECIMATION,
    OwlBipedEnv,
)
from gait_reference import DEFAULT_POSE

JOINTS = [
    "L_turn", "L_abduct", "L_hip", "L_shin", "L_tarsus",
    "R_turn", "R_abduct", "R_hip", "R_shin", "R_tarsus",
]
ACTION_TO_SERVO = {
    2: 7, 3: 8, 4: 9,
    7: 11, 8: 12, 9: 13,
}
ACTIVE_ACTIONS = (2, 3, 4, 7, 8, 9)


def main():
    parser = argparse.ArgumentParser(description="Запись диагностического rollout PPO")
    parser.add_argument(
        "--model",
        default="runs/owl_bird_fixed_track_2000000_steps.zip",
        help="Путь к checkpoint PPO",
    )
    parser.add_argument("--cycles", type=float, default=8.0,
                        help="Сколько циклов походки записать (частота по умолчанию 1 Гц)")
    parser.add_argument("--command", type=float, default=0.08,
                        help="Команда движения вперёд, м/с")
    parser.add_argument("--frequency", type=float, default=1.0,
                        help="Частота gait reference, Гц")
    parser.add_argument("--max-step-length", type=float, default=0.08,
                        help="Максимальная длина шага reference, м")
    parser.add_argument("--out", default="diagnostics",
                        help="Каталог для CSV и JSON")
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parent
    model_path = Path(args.model)
    if not model_path.is_absolute():
        model_path = project_dir / model_path
    if not model_path.exists():
        raise FileNotFoundError(f"Checkpoint не найден: {model_path}")

    output_dir = Path(args.out)
    if not output_dir.is_absolute():
        output_dir = project_dir / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    policy = PPO.load(str(model_path), device="cpu")
    env = OwlBipedEnv(
        randomize=False,
        gait_frequency=args.frequency,
        max_step_length=args.max_step_length,
    )
    obs, _ = env.reset(seed=0)
    env.command = float(args.command)

    dt = float(env.model.opt.timestep * DECIMATION)
    total_steps = max(1, int(round(args.cycles / args.frequency / dt)))
    csv_path = output_dir / "ppo_rollout.csv"
    summary_path = output_dir / "ppo_rollout_summary.json"

    rows = []
    terminated = False
    truncated = False
    stop_reason = "requested_duration_reached"

    try:
        for step in range(total_steps):
            # Снимок состояния до выдачи очередной команды.
            obs_before = obs.copy()
            raw_action, _ = policy.predict(obs_before, deterministic=True)
            raw_action = np.asarray(raw_action, dtype=np.float64).reshape(-1)
            clipped_action = np.clip(raw_action, -1.0, 1.0)
            applied_action = clipped_action.copy()
            applied_action[[0, 1, 5, 6]] = 0.0

            obs, reward, terminated, truncated, _ = env.step(raw_action)

            # env.step() уже применил clip, блокировку, EMA, ACTION_SCALE и joint limits.
            filtered = np.asarray(env.filtered_action, dtype=np.float64).copy()
            target = np.asarray(env.data.ctrl, dtype=np.float64).copy()
            actual = np.asarray(env.data.qpos[env.qpos_ids], dtype=np.float64).copy()
            velocity = np.asarray(env.data.qvel[env.qvel_ids], dtype=np.float64).copy()
            gravity = np.asarray(env._gravity_in_body(), dtype=np.float64)
            contacts = env._foot_contacts().astype(int)
            reference = np.asarray(env._reference_joint_pose(), dtype=np.float64)
            pelvis_xyz = np.asarray(env.data.qpos[:3], dtype=np.float64)

            row = {
                "step": step,
                "time_s": (step + 1) * dt,
                "gait_phase_rad": float(env._gait_phase(0)),
                "gait_phase_sin": float(np.sin(env._gait_phase(0))),
                "gait_phase_cos": float(np.cos(env._gait_phase(0))),
                "command_m_s": float(env.command),
                "reward": float(reward),
                "pelvis_x_m": float(pelvis_xyz[0]),
                "pelvis_y_m": float(pelvis_xyz[1]),
                "pelvis_z_m": float(pelvis_xyz[2]),
                "gravity_body_x": float(gravity[0]),
                "gravity_body_y": float(gravity[1]),
                "gravity_body_z": float(gravity[2]),
                "left_foot_contact": int(contacts[0]),
                "right_foot_contact": int(contacts[1]),
                "terminated": int(terminated),
                "truncated": int(truncated),
            }

            for i, name in enumerate(JOINTS):
                row[f"action_raw_{name}"] = float(raw_action[i])
                row[f"action_clip_{name}"] = float(clipped_action[i])
                row[f"action_applied_{name}"] = float(applied_action[i])
                row[f"action_filtered_{name}"] = float(filtered[i])
                row[f"target_{name}_rad"] = float(target[i])
                row[f"actual_{name}_rad"] = float(actual[i])
                row[f"actual_{name}_delta_default_rad"] = float(actual[i] - DEFAULT_POSE[i])
                row[f"velocity_{name}_rad_s"] = float(velocity[i])
                row[f"reference_{name}_rad"] = float(reference[i])

            rows.append(row)

            if terminated:
                stop_reason = "simulation_fall"
                break
            if truncated:
                stop_reason = "environment_truncated"
                break
    finally:
        env.close()

    if not rows:
        raise RuntimeError("Rollout не содержит ни одной строки")

    fieldnames = list(rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "checkpoint": str(model_path),
        "command_m_s": float(args.command),
        "gait_frequency_hz": float(args.frequency),
        "requested_cycles": float(args.cycles),
        "requested_steps": int(total_steps),
        "recorded_steps": len(rows),
        "recorded_duration_s": float(rows[-1]["time_s"]),
        "completed_cycles_estimate": float(rows[-1]["time_s"] * args.frequency),
        "control_dt_s": dt,
        "control_frequency_hz": 1.0 / dt,
        "action_scale_rad": ACTION_SCALE,
        "action_smoothing_ema": ACTION_SMOOTHING,
        "stop_reason": stop_reason,
        "active_joint_action_indices": list(ACTIVE_ACTIONS),
        "action_to_servo": {str(k): v for k, v in ACTION_TO_SERVO.items()},
        "joint_statistics": {},
    }

    for i, name in enumerate(JOINTS):
        raw = np.array([r[f"action_raw_{name}"] for r in rows])
        clipped = np.array([r[f"action_clip_{name}"] for r in rows])
        filtered = np.array([r[f"action_filtered_{name}"] for r in rows])
        target = np.array([r[f"target_{name}_rad"] for r in rows])
        actual = np.array([r[f"actual_{name}_rad"] for r in rows])
        summary["joint_statistics"][name] = {
            "action_raw_min": float(raw.min()),
            "action_raw_max": float(raw.max()),
            "clip_saturation_fraction": float(np.mean(np.abs(raw) >= 1.0)),
            "filtered_action_min": float(filtered.min()),
            "filtered_action_max": float(filtered.max()),
            "target_rad_min": float(target.min()),
            "target_rad_max": float(target.max()),
            "target_delta_default_deg_min": float(np.rad2deg(target - DEFAULT_POSE[i]).min()),
            "target_delta_default_deg_max": float(np.rad2deg(target - DEFAULT_POSE[i]).max()),
            "actual_rad_min": float(actual.min()),
            "actual_rad_max": float(actual.max()),
            "actual_delta_default_deg_min": float(np.rad2deg(actual - DEFAULT_POSE[i]).min()),
            "actual_delta_default_deg_max": float(np.rad2deg(actual - DEFAULT_POSE[i]).max()),
        }

    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"CSV: {csv_path}")
    print(f"SUMMARY: {summary_path}")
    print(f"Записано: {len(rows)} шагов, {summary['recorded_duration_s']:.2f} с")
    print(f"Оценка циклов: {summary['completed_cycles_estimate']:.2f}")
    print(f"Причина остановки: {stop_reason}")
    print("\nДиапазоны целевых углов относительно DEFAULT_POSE:")
    for name in JOINTS:
        s = summary["joint_statistics"][name]
        print(
            f"  {name:9s}: {s['target_delta_default_deg_min']:+7.2f} .. "
            f"{s['target_delta_default_deg_max']:+7.2f} deg"
        )


if __name__ == "__main__":
    main()
