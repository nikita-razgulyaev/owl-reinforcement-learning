#!/usr/bin/env python3
"""Inspect PPO Gaussian means/std and clipping during a MuJoCo rollout.

Simulation only: this script never sends commands to the physical robot.
Run from the owl-reinforcement-learning-main project directory.
"""
import argparse
import csv
import json
import math
import sys
from datetime import datetime
from pathlib import Path

# Locate the RL project in either layout:
# 1) script copied into the real repository: <repo>/experiments/script.py
# 2) complete transfer archive: <archive>/experiments/script.py and
#    <archive>/project/owl-reinforcement-learning-main/
_SCRIPT_DIR = Path(__file__).resolve().parent
_CANDIDATE_ROOTS = [
    _SCRIPT_DIR.parent,
    _SCRIPT_DIR.parent / "project" / "owl-reinforcement-learning-main",
]
PROJECT_ROOT = next((p for p in _CANDIDATE_ROOTS if (p / "owl_env.py").is_file()), None)
if PROJECT_ROOT is None:
    raise FileNotFoundError(
        "Cannot locate owl_env.py. Put this script in the repository's experiments/ "
        "folder or preserve the transfer archive's project/owl-reinforcement-learning-main layout."
    )
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
from stable_baselines3 import PPO

from owl_env import DECIMATION, ACTION_SCALE, ACTION_SMOOTHING, OwlBipedEnv
from gait_reference import DEFAULT_POSE

JOINTS = [
    "L_turn", "L_abduct", "L_hip", "L_shin", "L_tarsus",
    "R_turn", "R_abduct", "R_hip", "R_shin", "R_tarsus",
]
ACTIVE = [2, 3, 4, 7, 8, 9]
LOCKED = [0, 1, 5, 6]
SERVO = {2: 7, 3: 8, 4: 9, 7: 11, 8: 12, 9: 13}


def args_parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=None,
                   help="Checkpoint path; .zip may be included or omitted. Default: selected 2M checkpoint in the detected project.")
    p.add_argument("--command", type=float, default=0.05)
    p.add_argument("--cycles", type=float, default=2.0)
    p.add_argument("--gait-frequency", type=float, default=1.0)
    p.add_argument("--max-step-length", type=float, default=0.08)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument(
        "--output-dir",
        default=None,
        help=("Output folder. Relative paths are always placed next to this script "
              "inside experiments/, never in the current working directory."),
    )
    return p.parse_args()


def distribution_stats(mean, std):
    # P(X < -1 or X > 1), X ~ Normal(mean, std); std is clamped for safety.
    std = np.maximum(std, 1e-12)
    z_hi = (1.0 - mean) / (std * math.sqrt(2.0))
    z_lo = (-1.0 - mean) / (std * math.sqrt(2.0))
    erf = np.vectorize(math.erf, otypes=[float])
    p_hi = 0.5 * (1.0 - erf(z_hi))
    p_lo = 0.5 * (1.0 + erf(z_lo))
    return p_lo + p_hi


def main():
    a = args_parse()
    # SB3's open_path appends .zip when a path is supplied. Passing an
    # already suffixed path therefore produces the common .zip.zip error.
    model_path = Path(a.model) if a.model else (PROJECT_ROOT / "runs" / "owl_bird_fixed_track_2000000_steps")
    if not model_path.is_absolute():
        model_path = (Path.cwd() / model_path).resolve()
    if model_path.suffix.lower() == ".zip":
        if not model_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {model_path}")
        model_path = model_path.with_suffix("")
    elif not model_path.is_file() and not Path(str(model_path) + ".zip").is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {model_path} or {model_path}.zip. "
            "Check --model and the current working directory."
        )
    model = PPO.load(str(model_path), device="cpu")
    env = OwlBipedEnv(randomize=False, gait_frequency=a.gait_frequency,
                      max_step_length=a.max_step_length)
    obs_reset, _ = env.reset(seed=0)
    sampled_command = float(env.command)
    # Match play.py exactly: override command after reset and refresh observation.
    env.command = float(a.command)
    obs = env._observe()
    dt = float(env.model.opt.timestep * DECIMATION)
    n_steps = a.max_steps or int(round(a.cycles / a.gait_frequency / dt))
    # Keep every diagnostic artifact beside this script in experiments/.
    # This avoids creating diagnostics_policy_* folders in the repository root
    # merely because the user launched the script from that working directory.
    experiments_root = _SCRIPT_DIR.resolve()
    if a.output_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        command_tag = f"{a.command:.3f}".replace("-", "m").replace(".", "p")
        out = experiments_root / "diagnostics_policy_distribution" / f"command_{command_tag}_{stamp}"
    else:
        requested_out = Path(a.output_dir)
        if requested_out.is_absolute():
            try:
                requested_out.resolve().relative_to(experiments_root)
                out = requested_out
            except ValueError:
                # Explicit paths outside experiments/ are normalized to their
                # final folder name so diagnostic output remains centralized.
                print(
                    f"[diagnostics] Output path is outside experiments/: {requested_out}. "
                    f"Saving instead to {experiments_root / requested_out.name}"
                )
                out = experiments_root / requested_out.name
        else:
            # Even 'diagnostics/foo' is treated as a path below experiments/;
            # no relative output path is resolved from Path.cwd().
            out = experiments_root / requested_out
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "policy_distribution.csv"
    json_path = out / "policy_distribution_summary.json"
    rows = []

    for step in range(n_steps):
        obs_used = np.asarray(obs, dtype=np.float32).copy()
        obs_tensor, _ = model.policy.obs_to_tensor(obs_used)
        with torch.no_grad():
            dist = model.policy.get_distribution(obs_tensor)
            base_dist = dist.distribution
            mean = base_dist.mean.detach().cpu().numpy().reshape(-1)
            std = base_dist.stddev.detach().cpu().numpy().reshape(-1)
        action, _ = model.predict(obs_used, deterministic=True)
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        p_clip = distribution_stats(mean, std)
        phase = float(env._gait_phase(0))
        obs_next, reward, terminated, truncated, _ = env.step(action)
        row = {
            "step": step, "time_s": (step + 1) * dt,
            "command_m_s": float(env.command), "phase_rad": phase,
            "reward": float(reward), "terminated": int(terminated),
            "truncated": int(truncated),
            "tilt_deg": math.degrees(math.acos(float(np.clip(-env._gravity_in_body()[2], -1, 1)))),
        }
        for i, name in enumerate(JOINTS):
            row[f"obs_joint_{name}_delta_rad"] = float(obs_used[6 + i])
            row[f"mean_{name}"] = float(mean[i])
            row[f"std_{name}"] = float(std[i])
            row[f"p_clip_{name}"] = float(p_clip[i])
            row[f"action_clipped_{name}"] = float(action[i])
            row[f"filtered_{name}"] = float(env.filtered_action[i])
            row[f"target_{name}_rad"] = float(env.data.ctrl[i])
            row[f"target_delta_default_deg_{name}"] = math.degrees(float(env.data.ctrl[i] - DEFAULT_POSE[i]))
        rows.append(row)
        obs = obs_next
        if terminated or truncated:
            break

    if rows:
        with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)

    summary = {
        "model": str(model_path) + (".zip" if Path(str(model_path) + ".zip").is_file() else ""), "command_m_s": a.command,
        "sampled_reset_command_m_s": sampled_command,
        "initial_observation_matches_play_sequence": True,
        "gait_frequency_hz": a.gait_frequency,
        "control_frequency_hz": 1.0 / dt,
        "action_scale_rad": ACTION_SCALE,
        "action_smoothing_ema": ACTION_SMOOTHING,
        "requested_steps": n_steps, "recorded_steps": len(rows),
        "recorded_duration_s": len(rows) * dt,
        "stop_reason": "terminated" if rows and rows[-1]["terminated"] else
                       "truncated" if rows and rows[-1]["truncated"] else "requested_steps_completed",
        "action_indices_locked": LOCKED, "active_action_indices": ACTIVE,
        "action_to_physical_servo": SERVO,
        "per_joint": {},
        "output_directory": str(out),
        "files": {
            "csv": str(csv_path.relative_to(_SCRIPT_DIR.parent.resolve())),
            "summary": str(json_path.relative_to(_SCRIPT_DIR.parent.resolve())),
        },
        "safety": "Simulation only. No physical commands are sent. Servo conversion K and real feedback are not inferred.",
    }
    for i, name in enumerate(JOINTS):
        m = np.asarray([r[f"mean_{name}"] for r in rows])
        s = np.asarray([r[f"std_{name}"] for r in rows])
        p = np.asarray([r[f"p_clip_{name}"] for r in rows])
        ac = np.asarray([r[f"action_clipped_{name}"] for r in rows])
        summary["per_joint"][name] = {
            "mean_of_gaussian_mean": float(m.mean()),
            "min_gaussian_mean": float(m.min()),
            "max_gaussian_mean": float(m.max()),
            "mean_gaussian_std": float(s.mean()),
            "mean_probability_unclipped_sample_exceeds_action_bounds": float(p.mean()),
            "deterministic_action_saturation_fraction": float(np.mean(np.abs(ac) >= 1.0 - 1e-6)),
        }
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ["recorded_steps", "recorded_duration_s", "stop_reason", "per_joint", "files"]}, ensure_ascii=False, indent=2))
    env.close()


if __name__ == "__main__":
    main()
