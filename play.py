import argparse
import time

import mujoco.viewer
from stable_baselines3 import PPO

from owl_env import DECIMATION, OwlBipedEnv


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", nargs="?", default="runs/owl_final")
    parser.add_argument("--command", type=float, default=0.08, help="forward speed, m/s")
    return parser.parse_args()


def main():
    args = parse_args()
    policy = PPO.load(args.model, device="cpu")
    env = OwlBipedEnv(randomize=False)
    obs, _ = env.reset(seed=0)
    env.command = args.command
    frame_time = env.model.opt.timestep * DECIMATION

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        while viewer.is_running():
            started = time.time()
            action, _ = policy.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                obs, _ = env.reset()
                env.command = args.command
            viewer.sync()
            time.sleep(max(0.0, frame_time - (time.time() - started)))


if __name__ == "__main__":
    main()
