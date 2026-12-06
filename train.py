import argparse
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from owl_env import OwlBipedEnv

RUNS_DIR = Path(__file__).parent / "runs"
NETWORK_SIZE = [64, 64]             # small enough to run on ESP32-S3 later


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=8_000_000)
    parser.add_argument("--envs", type=int, default=8)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--gait-frequency", type=float, default=1.0,
                        help="Частота полного цикла одной лапы, Гц")
    parser.add_argument("--step-length", type=float, default=0.08,
                        help="Максимальная длина переноса лапы, м")
    return parser.parse_args()


def build_model(env, resume):
    if resume:
        print("ВНИМАНИЕ: используйте только checkpoint новой модели с 10 приводами и obs=52; старые модели несовместимы.")
        return PPO.load(resume, env=env)
    return PPO(
        "MlpPolicy", env,
        n_steps=256, batch_size=1024, n_epochs=5,
        learning_rate=3e-4, gamma=0.99, gae_lambda=0.95,
        clip_range=0.2, ent_coef=0.005,
        policy_kwargs=dict(net_arch=NETWORK_SIZE),
        verbose=1,
    )


def main():
    args = parse_args()
    RUNS_DIR.mkdir(exist_ok=True)
    env = make_vec_env(
        OwlBipedEnv, n_envs=args.envs, vec_env_cls=SubprocVecEnv,
        env_kwargs={"gait_frequency": args.gait_frequency,
                    "max_step_length": args.step_length},
    )
    model = build_model(env, args.resume)
    checkpoint = CheckpointCallback(save_freq=max(200_000 // args.envs, 1),
                                    save_path=str(RUNS_DIR), name_prefix="owl_bird_fixed_track")
    model.learn(total_timesteps=args.steps, callback=checkpoint)
    model.save(str(RUNS_DIR / "owl_bird_fixed_track_reference_final"))


if __name__ == "__main__":
    main()
