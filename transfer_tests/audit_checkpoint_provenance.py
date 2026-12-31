#!/usr/bin/env python3
"""Read-only SB3 archive metadata audit; never loads or executes the policy."""
from pathlib import Path
import hashlib, json, zipfile

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "owl-reinforcement-learning/project/owl-reinforcement-learning-main/runs"
SOURCES = ROOT / "owl-reinforcement-learning/project/owl-reinforcement-learning-main"
CHECKPOINTS = [
    RUNS / "owl_bird_fixed_track_200000_steps.zip",
    RUNS / "owl_bird_fixed_track_2000000_steps.zip",
]
SOURCE_FILES = ["owl_env.py", "gait_reference.py", "owl_biped.xml", "train.py"]


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect(path):
    if not path.exists():
        return {"file": path.name, "present": False}
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        data = json.loads(archive.read("data")) if "data" in names else {}
        obs = data.get("observation_space", {})
        act = data.get("action_space", {})
        return {
            "file": path.name,
            "present": True,
            "sha256": sha256(path),
            "stable_baselines3_version": archive.read("_stable_baselines3_version").decode().strip() if "_stable_baselines3_version" in names else None,
            "system_info": archive.read("system_info.txt").decode(errors="replace") if "system_info.txt" in names else None,
            "num_timesteps": data.get("num_timesteps"),
            "total_timesteps_target": data.get("_total_timesteps"),
            "observation_shape": obs.get("_shape"),
            "action_shape": act.get("_shape"),
            "action_low": act.get("low"),
            "action_high": act.get("high"),
            "policy_kwargs": data.get("policy_kwargs"),
            "env_serialized_in_checkpoint": data.get("env") is not None,
            "archive_members": sorted(names),
        }


def main():
    report = {
        "audit": "read-only checkpoint provenance inspection",
        "policy_loaded_or_executed": False,
        "checkpoints": [inspect(p) for p in CHECKPOINTS],
        "current_source_sha256": {name: sha256(SOURCES / name) for name in SOURCE_FILES if (SOURCES / name).exists()},
        "git_metadata_present": (SOURCES / ".git").exists(),
        "conclusion": (
            "Checkpoint archives record SB3/runtime metadata, observation/action spaces and timestep counters, "
            "but do not serialize the training environment or source revision/hash. Current source hashes therefore "
            "cannot prove which exact owl_env.py/gait_reference.py/owl_biped.xml produced the policy."
        ),
    }
    out = ROOT / "owl-reinforcement-learning/experiments/checkpoint_provenance_audit_2026-12-25.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
