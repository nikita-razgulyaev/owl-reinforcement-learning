import argparse
import csv
import math
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from owl_env import OwlBipedEnv


def evaluate(policy, speed: float, steps: int, seed: int):
    # randomize=False disables domain randomization, pushes, action delay and pose noise.
    env = OwlBipedEnv(randomize=False)
    obs, _ = env.reset(seed=seed, options={"command": speed})

    pelvis_id = env.pelvis_id
    start_xy = env.data.xpos[pelvis_id, :2].copy()
    max_tilt = 0.0
    max_abs_roll = 0.0
    max_abs_pitch = 0.0
    max_abs_lateral = 0.0
    peak_forward_speed = 0.0
    fall_step = ""
    completed = 0

    for step in range(1, steps + 1):
        action, _ = policy.predict(obs, deterministic=True)
        obs, _, terminated, truncated, _ = env.step(action)
        completed = step

        gravity = env._gravity_in_body()
        roll = math.degrees(math.atan2(gravity[1], -gravity[2]))
        pitch = math.degrees(math.atan2(gravity[0], -gravity[2]))
        tilt = math.degrees(math.acos(float(np.clip(-gravity[2], -1.0, 1.0))))
        velocity = env.data.sensor("vel").data

        max_tilt = max(max_tilt, abs(tilt))
        max_abs_roll = max(max_abs_roll, abs(roll))
        max_abs_pitch = max(max_abs_pitch, abs(pitch))
        max_abs_lateral = max(max_abs_lateral, abs(float(velocity[1])))
        peak_forward_speed = max(peak_forward_speed, float(velocity[0]))

        if terminated:
            fall_step = step
            break
        if truncated:
            break

    end_xy = env.data.xpos[pelvis_id, :2].copy()
    displacement = end_xy - start_xy
    result = {
        "command_m_s": speed,
        "steps_completed": completed,
        "fall_step": fall_step,
        "max_tilt_deg": round(max_tilt, 3),
        "max_abs_roll_deg": round(max_abs_roll, 3),
        "max_abs_pitch_deg": round(max_abs_pitch, 3),
        "max_abs_lateral_speed_m_s": round(max_abs_lateral, 5),
        "peak_forward_speed_m_s": round(peak_forward_speed, 5),
        "forward_displacement_m": round(float(displacement[0]), 5),
        "lateral_displacement_m": round(float(displacement[1]), 5),
    }
    env.close()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default="runs/owl_bird_fixed_track_2000000_steps.zip",
        help="PPO checkpoint path",
    )
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--speeds", type=float, nargs="+",
        default=[0.02, 0.05, 0.075, 0.08],
    )
    parser.add_argument("--csv", default="sweep_results.csv")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Не найдена модель: {model_path}")

    policy = PPO.load(str(model_path), device="cpu")
    rows = []
    print(f"Модель: {model_path}")
    print(f"Шагов на скорость: {args.steps}; seed: {args.seed}")
    for speed in args.speeds:
        result = evaluate(policy, speed, args.steps, args.seed)
        rows.append(result)
        status = f"ПАДЕНИЕ на шаге {result['fall_step']}" if result["fall_step"] else "УСТОЙЧИВ"
        print(
            f"{speed:.3f} м/с: {status}; "
            f"наклон max={result['max_tilt_deg']:.2f}°; "
            f"roll={result['max_abs_roll_deg']:.2f}°; "
            f"lateral={result['max_abs_lateral_speed_m_s']:.4f} м/с; "
            f"смещение Y={result['lateral_displacement_m']:.4f} м"
        )

    with open(args.csv, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Результаты сохранены: {args.csv}")


if __name__ == "__main__":
    main()
