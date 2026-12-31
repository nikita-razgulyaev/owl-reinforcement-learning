#!/usr/bin/env python3
"""Command-sweep diagnostic for the Owl PPO policy. Simulation only."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from owl_env import DECIMATION, OwlBipedEnv
from gait_reference import DEFAULT_POSE

JOINT_NAMES = [
    "L_turn", "L_abduct", "L_hip", "L_shin", "L_tarsus",
    "R_turn", "R_abduct", "R_hip", "R_shin", "R_tarsus",
]
LOCKED = [0, 1, 5, 6]
ACTIVE = [2, 3, 4, 7, 8, 9]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="runs/owl_bird_fixed_track_2000000_steps.zip")
    ap.add_argument("--commands", default="0.02,0.05,0.075,0.08",
                    help="Comma-separated command speeds in m/s")
    ap.add_argument("--cycles", type=float, default=2.0)
    ap.add_argument("--gait-frequency", type=float, default=1.0)
    ap.add_argument("--max-step-length", type=float, default=0.08)
    ap.add_argument("--output-dir", default="diagnostics_command_sweep")
    return ap.parse_args()


def run_one(policy, command, args):
    env = OwlBipedEnv(
        randomize=False,
        gait_frequency=args.gait_frequency,
        max_step_length=args.max_step_length,
    )
    obs_reset, _ = env.reset(seed=0)
    reset_command = float(env.command)
    env.command = float(command)
    # Match play.py's default setup; refresh because command is an observation feature.
    obs = env._observe()
    reset_refresh_diff = float(np.max(np.abs(np.asarray(obs) - np.asarray(obs_reset))))
    dt = float(env.model.opt.timestep * DECIMATION)
    steps_requested = int(round(args.cycles / args.gait_frequency / dt))
    rows = []
    first_sat = None
    first_10 = None
    first_30 = None
    stop_reason = "requested_steps_completed"

    for step in range(steps_requested):
        obs_used = np.asarray(obs, dtype=np.float32).copy()
        action_raw, _ = policy.predict(obs, deterministic=True)
        action_raw = np.asarray(action_raw, dtype=np.float32).reshape(-1)
        if action_raw.size != env.model.nu:
            raise RuntimeError(f"Action size {action_raw.size} != env.model.nu {env.model.nu}")

        ref = env._reference_joint_pose().copy()
        phase = float(env._gait_phase(0))
        obs_next, reward, terminated, truncated, _ = env.step(action_raw)

        clipped = np.clip(action_raw, -1.0, 1.0)
        applied = clipped.copy()
        applied[LOCKED] = 0.0
        filtered = env.filtered_action.copy()
        delayed = env.delayed_action.copy()
        target = env.data.ctrl.copy()
        gravity = env._gravity_in_body().copy()
        tilt = math.degrees(math.acos(float(np.clip(-gravity[2], -1.0, 1.0))))
        contacts = env._foot_contacts()
        t = (step + 1) * dt

        saturated = np.where(np.abs(action_raw) >= 1.0 - 1e-6)[0].tolist()
        if saturated and first_sat is None:
            first_sat = {"step": step, "time_s": t, "indices": saturated}
        if tilt >= 10.0 and first_10 is None:
            first_10 = {"step": step, "time_s": t, "tilt_deg": tilt}
        if tilt >= 30.0 and first_30 is None:
            first_30 = {"step": step, "time_s": t, "tilt_deg": tilt}

        row = {
            "command_m_s": float(command), "step": step, "time_s": t,
            "phase_rad_before_action": phase, "reward": float(reward),
            "tilt_deg": tilt, "pelvis_x_m": float(env.data.qpos[0]),
            "pelvis_y_m": float(env.data.qpos[1]), "pelvis_z_m": float(env.data.qpos[2]),
            "left_foot_contact": int(contacts[0]), "right_foot_contact": int(contacts[1]),
            "terminated": int(terminated), "truncated": int(truncated),
            "raw_saturated_indices": ";".join(map(str, saturated)),
        }
        for i, name in enumerate(JOINT_NAMES):
            row[f"action_raw_{name}"] = float(action_raw[i])
            row[f"action_clipped_{name}"] = float(clipped[i])
            row[f"action_applied_{name}"] = float(applied[i])
            row[f"action_filtered_{name}"] = float(filtered[i])
            row[f"action_delayed_{name}"] = float(delayed[i])
            row[f"target_{name}_rad"] = float(target[i])
            row[f"actual_{name}_rad"] = float(env.data.qpos[env.qpos_ids[i]])
            row[f"actual_{name}_delta_default_deg"] = math.degrees(
                float(env.data.qpos[env.qpos_ids[i]] - DEFAULT_POSE[i])
            )
            row[f"reference_{name}_rad"] = float(ref[i])
        rows.append(row)
        obs = obs_next
        if terminated:
            stop_reason = "simulation_fall"
            break
        if truncated:
            stop_reason = "episode_truncated"
            break

    def stat(name):
        vals = [r[name] for r in rows]
        return {
            "min": float(min(vals)) if vals else None,
            "max": float(max(vals)) if vals else None,
            "mean": float(np.mean(vals)) if vals else None,
            "saturation_fraction": float(np.mean([abs(v) >= 1.0 - 1e-6 for v in vals])) if vals else None,
        }

    joint_stats = {}
    for i, name in enumerate(JOINT_NAMES):
        joint_stats[name] = {
            "raw_action": stat(f"action_raw_{name}"),
            "filtered_action": stat(f"action_filtered_{name}"),
            "target_rad": stat(f"target_{name}_rad"),
            "actual_delta_default_deg": stat(f"actual_{name}_delta_default_deg"),
        }

    summary = {
        "command_m_s": float(command),
        "reset_command_m_s": reset_command,
        "initial_observation_refresh_max_abs_difference": reset_refresh_diff,
        "requested_steps": steps_requested,
        "recorded_steps": len(rows),
        "recorded_duration_s": len(rows) * dt,
        "control_frequency_hz": 1.0 / dt,
        "stop_reason": stop_reason,
        "max_tilt_deg": max((r["tilt_deg"] for r in rows), default=None),
        "first_action_saturation": first_sat,
        "first_balance_warning_10deg": first_10,
        "first_balance_critical_30deg": first_30,
        "joint_statistics": joint_stats,
    }
    env.close()
    return rows, summary


def main():
    args = parse_args()
    commands = [float(x.strip()) for x in args.commands.split(",") if x.strip()]
    if not commands:
        raise ValueError("No commands supplied")
    policy = PPO.load(args.model, device="cpu")
    out = Path(args.output_dir)
    if not out.is_absolute():
        # Store outputs beside this diagnostic script, not in Path.cwd().
        out = Path(__file__).resolve().parent / out
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    all_rows = []
    summaries = []
    for command in commands:
        rows, summary = run_one(policy, command, args)
        all_rows.extend(rows)
        summaries.append(summary)
        print(
            f"command={command:.3f} m/s | steps={summary['recorded_steps']} "
            f"| duration={summary['recorded_duration_s']:.2f}s "
            f"| max_tilt={summary['max_tilt_deg']:.1f}deg "
            f"| stop={summary['stop_reason']}"
        )

    csv_path = out / "command_sweep.csv"
    json_path = out / "command_sweep_summary.json"
    if all_rows:
        with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)
    with json_path.open("w", encoding="utf-8") as f:
        json.dump({
            "checkpoint": args.model,
            "commands_m_s": commands,
            "gait_frequency_hz": args.gait_frequency,
            "cycles_per_command": args.cycles,
            "results": summaries,
            "safety_note": "Simulation only. No physical servo commands are sent.",
        }, f, ensure_ascii=False, indent=2)
    print(f"\nSaved: {csv_path}\nSaved: {json_path}")


if __name__ == "__main__":
    main()
