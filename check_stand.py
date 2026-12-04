import numpy as np

from owl_env import DEFAULT_POSE, OwlBipedEnv

STAND_SECONDS = 5


def main():
    env = OwlBipedEnv(randomize=False)
    env.reset(seed=0)
    steps = int(STAND_SECONDS / (env.model.opt.timestep * 4))
    for _ in range(steps):
        _, _, terminated, _, _ = env.step(np.zeros(env.model.nu))
        if terminated:
            break
    print(f"mass: {env.model.body_mass.sum():.3f} kg")
    print(f"target pelvis height: {env.target_height:.3f} m")
    print(f"after {STAND_SECONDS} s: height {env.data.qpos[2]:.3f} m, "
          f"tilt gravity_z {env._gravity_in_body()[2]:.3f}, fallen={terminated}")
    print(f"max |joint - default|: {np.abs(env.data.qpos[env.qpos_ids] - DEFAULT_POSE).max():.3f} rad")
    print(f"peak servo torque: {np.abs(env.data.actuator_force).max():.3f} N*m (limit 0.15)")


if __name__ == "__main__":
    main()
