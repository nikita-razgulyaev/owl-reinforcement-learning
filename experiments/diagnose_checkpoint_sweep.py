#!/usr/bin/env python3
"""Quickly compare available PPO checkpoints under one identical MuJoCo rollout.

Simulation only. This script never sends commands to the physical robot.
The output ranks checkpoints by action saturation for triage only; it does not
certify walking stability or physical safety.
"""
import argparse
import csv
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
_CANDIDATE_ROOTS = [
    _SCRIPT_DIR.parent,
    _SCRIPT_DIR.parent / "project" / "owl-reinforcement-learning-main",
]
PROJECT_ROOT = next((p for p in _CANDIDATE_ROOTS if (p / "owl_env.py").is_file()), None)
if PROJECT_ROOT is None:
    raise FileNotFoundError(
        "Cannot locate owl_env.py. Keep this script in the transfer archive's "
        "experiments/ folder or in the repository's experiments/ folder."
    )
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
from stable_baselines3 import PPO

from owl_env import DECIMATION, OwlBipedEnv

JOINTS = [
    "L_turn", "L_abduct", "L_hip", "L_shin", "L_tarsus",
    "R_turn", "R_abduct", "R_hip", "R_shin", "R_tarsus",
]
ACTIVE = [2, 3, 4, 7, 8, 9]
CRITICAL = [3, 4, 8, 9]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint-dir", default=None,
                   help="Folder with SB3 .zip checkpoints; defaults to PROJECT_ROOT/runs")
    p.add_argument("--pattern", default="*.zip", help="Checkpoint filename pattern")
    p.add_argument("--command", type=float, default=0.05)
    p.add_argument("--cycles", type=float, default=2.0)
    p.add_argument("--gait-frequency", type=float, default=1.0)
    p.add_argument("--max-step-length", type=float, default=0.08)
    p.add_argument("--output-dir", default=None,
                   help="Output folder; relative paths are always placed under experiments/")
    return p.parse_args()


def resolve_output_dir(raw):
    experiments_root = _SCRIPT_DIR.resolve()
    if raw is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = experiments_root / "diagnostics_checkpoint_sweep" / stamp
    else:
        requested = Path(raw)
        if requested.is_absolute():
            try:
                requested.resolve().relative_to(experiments_root)
                out = requested
            except ValueError:
                print(f"[diagnostics] Normalizing output folder into experiments/: {requested.name}")
                out = experiments_root / requested.name
        else:
            out = experiments_root / requested
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    return out


def checkpoint_sort_key(path):
    match = re.search(r"(\d+)_steps", path.name)
    return (0, int(match.group(1)), path.name) if match else (1, 0, path.name.lower())


def probability_outside_action_range(mean, std):
    std = np.maximum(np.asarray(std, dtype=np.float64), 1e-12)
    mean = np.asarray(mean, dtype=np.float64)
    z_hi = (1.0 - mean) / (std * math.sqrt(2.0))
    z_lo = (-1.0 - mean) / (std * math.sqrt(2.0))
    erf = np.vectorize(math.erf, otypes=[float])
    return 0.5 * (1.0 - erf(z_hi)) + 0.5 * (1.0 + erf(z_lo))


def run_checkpoint(path, args, steps_requested):
    record = {
        "checkpoint": str(path),
        "status": "ok",
        "recorded_steps": 0,
        "recorded_duration_s": 0.0,
        "stop_reason": "not_started",
    }
    env = None
    try:
        model = PPO.load(str(path.with_suffix("")), device="cpu")
        if tuple(model.observation_space.shape or ()) != (52,):
            raise ValueError(f"Observation shape {model.observation_space.shape}, expected (52,)")
        if tuple(model.action_space.shape or ()) != (10,):
            raise ValueError(f"Action shape {model.action_space.shape}, expected (10,)")

        env = OwlBipedEnv(
            randomize=False,
            gait_frequency=args.gait_frequency,
            max_step_length=args.max_step_length,
        )
        env.reset(seed=0)
        reset_command = float(env.command)
        env.command = float(args.command)
        obs = env._observe()
        dt = float(env.model.opt.timestep * DECIMATION)

        means, stds, actions, tilts = [], [], [], []
        stop_reason = "requested_steps_completed"
        for _ in range(steps_requested):
            obs_used = np.asarray(obs, dtype=np.float32)
            obs_tensor, _ = model.policy.obs_to_tensor(obs_used)
            with torch.no_grad():
                distribution = model.policy.get_distribution(obs_tensor).distribution
                mean = distribution.mean.detach().cpu().numpy().reshape(-1)
                std = distribution.stddev.detach().cpu().numpy().reshape(-1)
            action, _ = model.predict(obs_used, deterministic=True)
            action = np.asarray(action, dtype=np.float32).reshape(-1)
            if action.size != 10:
                raise ValueError(f"Predicted action size {action.size}, expected 10")
            obs, _, terminated, truncated, _ = env.step(action)
            gravity = env._gravity_in_body()
            tilt = math.degrees(math.acos(float(np.clip(-gravity[2], -1.0, 1.0))))
            means.append(mean)
            stds.append(std)
            actions.append(action)
            tilts.append(tilt)
            if terminated or truncated:
                stop_reason = "terminated" if terminated else "truncated"
                break

        means = np.asarray(means)
        stds = np.asarray(stds)
        actions = np.asarray(actions)
        clip_prob = probability_outside_action_range(means, stds)
        record.update({
            "reset_command_m_s": reset_command,
            "command_m_s": float(args.command),
            "recorded_steps": int(len(actions)),
            "recorded_duration_s": float(len(actions) * dt),
            "stop_reason": stop_reason,
            "max_tilt_deg": float(max(tilts)) if tilts else None,
            "critical_joint_saturation_fraction": float(
                np.mean(np.abs(actions[:, CRITICAL]) >= 1.0 - 1e-6)
            ) if len(actions) else None,
            "critical_joint_mean_clip_probability": float(np.mean(clip_prob[:, CRITICAL])) if len(actions) else None,
            "per_joint": {},
        })
        for idx, name in enumerate(JOINTS):
            record["per_joint"][name] = {
                "mean_gaussian_mean": float(np.mean(means[:, idx])),
                "mean_gaussian_std": float(np.mean(stds[:, idx])),
                "mean_probability_sample_outside_bounds": float(np.mean(clip_prob[:, idx])),
                "deterministic_saturation_fraction": float(
                    np.mean(np.abs(actions[:, idx]) >= 1.0 - 1e-6)
                ),
            }
        return record
    except Exception as exc:
        record.update({"status": "skipped_or_failed", "error": f"{type(exc).__name__}: {exc}"})
        return record
    finally:
        if env is not None:
            env.close()


def main():
    args = parse_args()
    if args.command < 0 or args.cycles <= 0 or args.gait_frequency <= 0:
        raise ValueError("command must be >= 0; cycles and gait-frequency must be > 0")

    checkpoint_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else PROJECT_ROOT / "runs"
    if not checkpoint_dir.is_absolute():
        checkpoint_dir = (PROJECT_ROOT / checkpoint_dir).resolve()
    checkpoints = sorted(checkpoint_dir.glob(args.pattern), key=checkpoint_sort_key)
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints matching {args.pattern!r} in {checkpoint_dir}")

    probe_env = OwlBipedEnv(randomize=False)
    try:
        dt = float(probe_env.model.opt.timestep * DECIMATION)
    finally:
        probe_env.close()
    steps_requested = max(1, int(round(args.cycles / args.gait_frequency / dt)))
    out = resolve_output_dir(args.output_dir)
    results = []
    for i, checkpoint in enumerate(checkpoints, 1):
        print(f"[{i}/{len(checkpoints)}] {checkpoint.name}", flush=True)
        results.append(run_checkpoint(checkpoint, args, steps_requested))

    successful = [r for r in results if r["status"] == "ok"]
    ranked = sorted(
        successful,
        key=lambda r: (
            r.get("critical_joint_saturation_fraction", 1.0),
            r.get("critical_joint_mean_clip_probability", 1.0),
            -(r.get("recorded_duration_s", 0.0)),
        ),
    )
    summary = {
        "purpose": "Fast checkpoint triage only; not a walking stability or physical safety certification.",
        "command_m_s": args.command,
        "gait_frequency_hz": args.gait_frequency,
        "cycles_requested": args.cycles,
        "steps_requested": steps_requested,
        "checkpoint_dir": str(checkpoint_dir),
        "total_checkpoints_found": len(checkpoints),
        "successful_checkpoints": len(successful),
        "ranking_criterion": "lowest mean deterministic saturation across active shin/tarsus actions [3,4,8,9], then lowest mean Gaussian probability outside [-1,1]",
        "ranked_candidates": [r["checkpoint"] for r in ranked],
        "results": results,
        "safety": "Simulation only. No physical commands are sent. Low saturation alone does not establish stable walking.",
    }
    json_path = out / "checkpoint_sweep_summary.json"
    csv_path = out / "checkpoint_sweep.csv"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    flat_rows = []
    for r in results:
        row = {k: v for k, v in r.items() if k != "per_joint"}
        if r.get("per_joint"):
            for joint, stats in r["per_joint"].items():
                for stat, value in stats.items():
                    row[f"{joint}_{stat}"] = value
        flat_rows.append(row)
    fields = sorted({key for row in flat_rows for key in row})
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(flat_rows)

    print(json.dumps({
        "successful_checkpoints": len(successful),
        "total_checkpoints_found": len(checkpoints),
        "best_triage_candidate": ranked[0]["checkpoint"] if ranked else None,
        "output_directory": str(out),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
