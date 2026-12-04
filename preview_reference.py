"""Preview the deterministic bird reference gait without loading/training PPO.

Run: python preview_reference.py --speed 0.08 --gait-frequency 1.2 --step-length 0.12
"""
import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from gait_reference import DEFAULT_POSE, reference_pose

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "owl_biped.xml"
CONTROL_HZ = 50.0


def parse_args():
    parser = argparse.ArgumentParser(description="Предпросмотр эталонной птичьей походки совы")
    parser.add_argument("--speed", type=float, default=0.08, help="Командная скорость, м/с")
    parser.add_argument("--gait-frequency", type=float, default=1.2, help="Частота полного цикла лапы, Гц")
    parser.add_argument("--step-length", type=float, default=0.12, help="Максимальная длина шага, м")
    parser.add_argument("--slow-mo", type=float, default=1.0, help="Замедление: 2 = вдвое медленнее")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.gait_frequency <= 0 or args.step_length <= 0 or args.slow_mo <= 0:
        raise SystemExit("Частота, длина шага и замедление должны быть больше нуля")
    if not 0 <= args.speed <= 0.22:
        raise SystemExit("--speed должен быть в диапазоне 0..0.22 м/с")

    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    joint_names = [f"{side}_{part}" for side in ("l", "r")
                   for part in ("turn", "hip", "shin", "tarsus")]
    joint_ids = [model.joint(name).id for name in joint_names]
    qpos_ids = model.jnt_qposadr[joint_ids]
    joint_low, joint_high = model.jnt_range[joint_ids].T

    mujoco.mj_resetData(model, data)
    data.qpos[qpos_ids] = DEFAULT_POSE
    data.qpos[2] = 0.3
    # Local +X is the owl's forward direction (the three front toes point +X).
    # Rotate the model so this forward direction maps to world -X, which is
    # the direction shown by the side-follow camera below.
    data.qpos[3:7] = [0.0, 0.0, 0.0, 1.0]
    data.ctrl[:] = DEFAULT_POSE
    mujoco.mj_forward(model, data)
    # Place the feet just above the floor. The preview stabilizes torso
    # height/attitude while translating it along +X at the requested speed,
    # so the foot's stance trajectory can be judged as forward walking in the
    # robot's local frame (+X), mapped to world -X by the 180-degree yaw.
    foot_names = [f"{side}_toe_{toe}" for side in ("l", "r")
                  for toe in ("front_outer", "front_middle", "front_inner", "rear")]
    foot_ids = [model.geom(name).id for name in foot_names]
    lowest = min(data.geom_xpos[g][2] - model.geom_size[g][0] for g in foot_ids)
    data.qpos[2] += 0.002 - lowest
    mujoco.mj_forward(model, data)
    fixed_root = data.qpos[:7].copy()

    start = time.perf_counter()
    sim_time = 0.0
    frame_dt = 1.0 / CONTROL_HZ
    print("Эталонная походка запущена. Закройте окно MuJoCo для выхода.")
    print("Направление вперёд: локальная +X / мировая -X. Стопа горизонтальна весь цикл; перекат исключён.")
    print(f"Скорость={args.speed:.2f} м/с, частота={args.gait_frequency:.2f} Гц, "
          f"длина шага до {args.step_length * 100:.0f} см, slow-mo={args.slow_mo:.1f}x")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        # Follow the pelvis instead of leaving the camera at the world origin.
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = model.body("pelvis").id
        viewer.cam.azimuth = 0.0       # behind the robot, looking along its travel direction
        viewer.cam.elevation = -12.0
        viewer.cam.distance = 0.85
        viewer.cam.lookat[:] = data.xpos[model.body("pelvis").id]
        while viewer.is_running():
            frame_start = time.perf_counter()
            phase_time = sim_time
            target = reference_pose(
                2.0 * np.pi * args.gait_frequency * phase_time,
                args.speed, args.gait_frequency, args.step_length,
                joint_low, joint_high
            )
            data.ctrl[:] = np.clip(target, joint_low, joint_high)

            # Run the physics at 50 Hz control updates, retaining the model's 200 Hz physics.
            for substep in range(4):
                mujoco.mj_step(model, data)
                # Stabilize body attitude/height, but advance the root along +X.
                # This makes the preview show forward travel while the stance foot
                # moves backward relative to the body at the matching speed.
                data.qpos[:7] = fixed_root
                data.qpos[0] -= args.speed * (
                    phase_time + (substep + 1) * model.opt.timestep / args.slow_mo
                )
                data.qvel[:6] = 0.0
                mujoco.mj_forward(model, data)
            # Keep the camera target centered on the moving pelvis.
            viewer.cam.lookat[:] = data.xpos[model.body("pelvis").id]
            sim_time += frame_dt / args.slow_mo
            viewer.sync()

            elapsed = time.perf_counter() - frame_start
            wait = frame_dt - elapsed
            if wait > 0:
                time.sleep(wait)


if __name__ == "__main__":
    main()
