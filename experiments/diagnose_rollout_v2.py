#!/usr/bin/env python3
"""PPO rollout diagnostic mirroring play.py, with explicit observation auditing."""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from owl_env import DECIMATION, ACTION_SCALE, ACTION_SMOOTHING, DEFAULT_POSE, OwlBipedEnv

JOINT_NAMES = [
    "L_turn", "L_abduct", "L_hip", "L_shin", "L_tarsus",
    "R_turn", "R_abduct", "R_hip", "R_shin", "R_tarsus",
]
LOCKED_ACTIONS = [0, 1, 5, 6]
ACTIVE_ACTIONS = [2, 3, 4, 7, 8, 9]
SERVO_MAP = {2: 7, 3: 8, 4: 9, 7: 11, 8: 12, 9: 13}
# Sign is the calibrated MuJoCo-positive -> servo-angle direction.
SERVO_SIGN = {7: -1, 8: -1, 9: 1, 11: 1, 12: 1, 13: -1}

def observation_names():
    names = []
    names += [f"gravity_body_{a}" for a in "xyz"]
    names += [f"gyro_{a}_rad_s" for a in "xyz"]
    names += [f"joint_pos_delta_{j}_rad" for j in JOINT_NAMES]
    names += [f"joint_vel_scaled_{j}" for j in JOINT_NAMES]
    names += [f"last_action_{j}" for j in JOINT_NAMES]
    names += ["command_m_s", "gait_phase_sin", "gait_phase_cos"]
    names += [f"reference_delta_{j}_rad" for j in JOINT_NAMES]
    names += ["lateral_velocity_m_s", "left_foot_contact", "right_foot_contact"]
    assert len(names) == 52, len(names)
    return names

def jsonable(v):
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/owl_bird_fixed_track_2000000_steps.zip")
    ap.add_argument("--command", type=float, default=0.08)
    ap.add_argument("--cycles", type=float, default=8.0)
    ap.add_argument("--gait-frequency", type=float, default=1.0)
    ap.add_argument("--max-step-length", type=float, default=0.08)
    ap.add_argument("--output-dir", default="diagnostics_v2")
    ap.add_argument("--initial-observation", choices=["refresh", "play"], default="refresh",
                    help="refresh fixes obs after command override; play reproduces play.py's first obs exactly")
    ap.add_argument("--max-steps", type=int, default=0)
    args = ap.parse_args()

    policy = PPO.load(args.model, device="cpu")
    env = OwlBipedEnv(randomize=False, gait_frequency=args.gait_frequency,
                      max_step_length=args.max_step_length)

    # Same initialization sequence as play.py, except optional refresh below.
    obs_reset, _ = env.reset(seed=0)
    reset_command = float(env.command)
    env.command = args.command
    obs_current = env._observe()
    initial_obs_diff = np.asarray(obs_current) - np.asarray(obs_reset)
    obs = obs_current if args.initial_observation == "refresh" else obs_reset.copy()

    dt = float(env.model.opt.timestep * DECIMATION)
    requested_steps = args.max_steps or int(round(args.cycles / args.gait_frequency / dt))
    output = Path(args.output_dir)
    if not output.is_absolute():
        # Store outputs beside this diagnostic script, not in Path.cwd().
        output = Path(__file__).resolve().parent / output
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / "ppo_rollout_v2.csv"
    json_path = output / "ppo_rollout_summary_v2.json"
    obs_names = observation_names()
    rows = []
    events = []
    first_saturation = None
    first_balance_warning = None
    first_balance_critical = None
    stop_reason = "requested_steps_completed"

    for step in range(requested_steps):
        obs_used = np.asarray(obs, dtype=np.float32).copy()
        action_raw, _ = policy.predict(obs, deterministic=True)
        action_raw = np.asarray(action_raw, dtype=np.float32).reshape(-1)
        if action_raw.size != env.model.nu:
            raise RuntimeError(f"Policy action size {action_raw.size} != env.model.nu {env.model.nu}")

        action_clipped = np.clip(action_raw, -1.0, 1.0)
        action_applied = action_clipped.copy()
        action_applied[LOCKED_ACTIONS] = 0.0

        # Reference/phase correspond to the observation and action at step start.
        ref_before = env._reference_joint_pose().copy()
        phase_before = float(env._gait_phase(0))

        # Use the environment's own step() implementation, exactly as play.py does.
        obs_next, reward, terminated, truncated, _ = env.step(action_raw)

        # Snapshot values after physics, as in the previous diagnostic.
        target_ctrl = env.data.ctrl.copy()
        filtered_action = env.filtered_action.copy()
        delayed_action = env.delayed_action.copy()
        contacts = env._foot_contacts()
        gravity = env._gravity_in_body().copy()
        tilt_deg = math.degrees(math.acos(float(np.clip(-gravity[2], -1.0, 1.0))))
        sat_indices = np.where(np.abs(action_raw) >= 1.0 - 1e-6)[0].astype(int).tolist()
        near_sat_indices = np.where(np.abs(action_raw) >= 0.98)[0].astype(int).tolist()
        if sat_indices and first_saturation is None:
            first_saturation = {"step": step, "time_s": (step + 1) * dt, "indices": sat_indices}
            events.append({"type": "first_action_saturation", **first_saturation})
        if tilt_deg >= 10.0 and first_balance_warning is None:
            first_balance_warning = {"step": step, "time_s": (step + 1) * dt, "tilt_deg": tilt_deg}
            events.append({"type": "balance_warning_10deg", **first_balance_warning})
        if tilt_deg >= 30.0 and first_balance_critical is None:
            first_balance_critical = {"step": step, "time_s": (step + 1) * dt, "tilt_deg": tilt_deg}
            events.append({"type": "balance_critical_30deg", **first_balance_critical})

        row = {
            "step": step, "time_s": (step + 1) * dt, "reward": float(reward),
            "command_m_s": float(env.command), "gait_phase_rad": phase_before,
            "tilt_deg": tilt_deg, "pelvis_x_m": float(env.data.qpos[0]),
            "pelvis_y_m": float(env.data.qpos[1]), "pelvis_z_m": float(env.data.qpos[2]),
            "gravity_body_x": float(gravity[0]), "gravity_body_y": float(gravity[1]),
            "gravity_body_z": float(gravity[2]),
            "left_foot_contact": int(contacts[0]), "right_foot_contact": int(contacts[1]),
            "terminated": int(terminated), "truncated": int(truncated),
            "first_saturation_now": int(bool(sat_indices)),
            "saturated_action_indices": ";".join(map(str, sat_indices)),
            "near_saturated_action_indices": ";".join(map(str, near_sat_indices)),
        }
        row.update({f"obs_{name}": float(value) for name, value in zip(obs_names, obs_used)})
        for i, jname in enumerate(JOINT_NAMES):
            row[f"action_raw_{jname}"] = float(action_raw[i])
            row[f"action_clipped_{jname}"] = float(action_clipped[i])
            row[f"action_applied_{jname}"] = float(action_applied[i])
            row[f"action_filtered_{jname}"] = float(filtered_action[i])
            row[f"action_delayed_{jname}"] = float(delayed_action[i])
            row[f"target_{jname}_rad"] = float(target_ctrl[i])
            row[f"actual_{jname}_rad"] = float(env.data.qpos[env.qpos_ids[i]])
            row[f"actual_{jname}_velocity_rad_s"] = float(env.data.qvel[env.qvel_ids[i]])
            row[f"reference_{jname}_rad"] = float(ref_before[i])
            row[f"actual_{jname}_delta_default_deg"] = float(
                math.degrees(env.data.qpos[env.qpos_ids[i]] - DEFAULT_POSE[i]))
        for ai, servo in SERVO_MAP.items():
            joint_i = ai
            delta_deg = math.degrees(target_ctrl[joint_i] - DEFAULT_POSE[joint_i])
            row[f"servo_{servo}_target_delta_deg_K1_preview"] = SERVO_SIGN[servo] * delta_deg
        row.update({f"obs_next_{name}": float(value) for name, value in zip(obs_names, obs_next)})
        rows.append(row)

        obs = obs_next
        if terminated:
            stop_reason = "simulation_fall"
            events.append({"type": "fall", "step": step, "time_s": (step + 1) * dt,
                           "tilt_deg": tilt_deg, "pelvis_z_m": float(env.data.qpos[2])})
            break
        if truncated:
            stop_reason = "environment_truncated"
            break

    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    def stats(key):
        a = np.asarray([r[key] for r in rows], dtype=float)
        return {"min": float(np.min(a)), "max": float(np.max(a)),
                "mean": float(np.mean(a))} if len(a) else {}

    joint_stats = {}
    for i, jname in enumerate(JOINT_NAMES):
        joint_stats[jname] = {
            "raw_action": stats(f"action_raw_{jname}"),
            "filtered_action": stats(f"action_filtered_{jname}"),
            "target_rad": stats(f"target_{jname}_rad"),
            "actual_rad": stats(f"actual_{jname}_rad"),
            "actual_delta_default_deg": stats(f"actual_{jname}_delta_default_deg"),
            "raw_saturation_fraction": float(np.mean([
                abs(r[f"action_raw_{jname}"]) >= 1.0 - 1e-6 for r in rows])) if rows else 0.0,
        }
    summary = {
        "checkpoint": args.model, "command_m_s": args.command,
        "reset_command_m_s": reset_command, "gait_frequency_hz": args.gait_frequency,
        "requested_cycles": args.cycles, "requested_steps": requested_steps,
        "recorded_steps": len(rows), "recorded_duration_s": len(rows) * dt,
        "control_dt_s": dt, "control_frequency_hz": 1.0 / dt,
        "action_scale_rad": ACTION_SCALE, "action_smoothing_ema": ACTION_SMOOTHING,
        "initial_observation_mode": args.initial_observation,
        "initial_observation_max_abs_difference_reset_vs_refreshed":
            float(np.max(np.abs(initial_obs_diff))),
        "initial_observation_different_components": [
            {"name": n, "reset": float(a), "refreshed": float(b)}
            for n, a, b in zip(obs_names, obs_reset, obs_current) if abs(float(a-b)) > 1e-8
        ],
        "observation_size": len(obs_names), "observation_names": obs_names,
        "action_size": int(env.model.nu), "action_indices_locked": LOCKED_ACTIONS,
        "active_joint_action_indices": ACTIVE_ACTIONS, "action_to_servo": SERVO_MAP,
        "servo_direction_sign": SERVO_SIGN, "servo_conversion_coefficient_K": None,
        "stop_reason": stop_reason, "first_action_saturation": first_saturation,
        "first_balance_warning_10deg": first_balance_warning,
        "first_balance_critical_30deg": first_balance_critical,
        "events": events, "joint_statistics": joint_stats,
        "files": {"csv": str(csv_path), "summary_json": str(json_path)},
        "safety_note": "Simulation diagnostics only. No physical servo command was sent. Servo K coefficients are not yet measured; K1 preview columns are not approved servo targets."
    }
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=jsonable),
                         encoding="utf-8")
    print(json.dumps({k: summary[k] for k in [
        "recorded_steps", "recorded_duration_s", "stop_reason",
        "initial_observation_mode", "initial_observation_max_abs_difference_reset_vs_refreshed",
        "first_action_saturation", "first_balance_warning_10deg",
        "first_balance_critical_30deg", "files"]}, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
