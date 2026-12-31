from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

from gait_reference import DEFAULT_POSE, INITIAL_GAIT_PHASE, STANCE_FRACTION, reference_pose

MODEL_PATH = Path(__file__).parent / "owl_biped.xml"

DECIMATION = 4                      # 0.005 s * 4 = 50 Hz, same as PCA9685
MAX_EPISODE_STEPS = 1600            # 32 s; longer continuous gait sequences
ACTION_SCALE = 0.5                  # rad around the default pose
ACTION_SMOOTHING = 0.6              # EMA factor, imitates servo lag
COMMAND_RANGE = (0.02, 0.075)        # m/s; encourage longer strides
STANDING_PROBABILITY = 0.10
MIN_AIR_TIME = 0.18                 # s; discourage tiny shuffling steps
FALL_GRAVITY_Z = -0.5               # torso tilted more than ~60 deg
PUSH_INTERVAL_STEPS = 180
PUSH_FORCE = 0.10                    # N
OBS_SIZE = 52                 # 10 joints + body/contact feedback + gait reference


class OwlBipedEnv(gym.Env):
    def __init__(self, randomize=True, gait_frequency=1.0, max_step_length=0.08):
        self.model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
        self.data = mujoco.MjData(self.model)
        self.randomize = randomize
        self.gait_frequency = float(gait_frequency)
        self.max_step_length = float(max_step_length)
        if self.gait_frequency <= 0 or self.max_step_length <= 0:
            raise ValueError("gait_frequency и max_step_length должны быть больше нуля")
        self.gait_time = 0.0
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_SIZE,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (self.model.nu,), np.float32)

        self.joint_ids = [self.model.joint(f"{side}_{part}").id
                          for side in ("l", "r") for part in ("turn", "abduct", "hip", "shin", "tarsus")]
        self.qpos_ids = self.model.jnt_qposadr[self.joint_ids]
        self.qvel_ids = self.model.jnt_dofadr[self.joint_ids]
        # A foot is in contact if any of its four toes touches the floor.
        self.foot_geom_ids = [
            [self.model.geom(f"{side}_toe_{toe}").id for toe in
             ("front_outer", "front_middle", "front_inner", "rear")]
            for side in ("l", "r")
        ]
        self.floor_geom_id = self.model.geom("floor").id
        self.pelvis_id = self.model.body("pelvis").id
        self.joint_low, self.joint_high = self.model.jnt_range[self.joint_ids].T

        self._base_friction = self.model.geom_friction.copy()
        self._base_mass = self.model.body_mass.copy()
        self._base_gain = self.model.actuator_gainprm[:, 0].copy()
        self._push = np.zeros(2)
        self.target_height = self._measure_standing_height()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._randomize_model()
        self._place_robot()
        self.command = self._sample_command()
        self.last_action = np.zeros(self.model.nu)
        self.filtered_action = np.zeros(self.model.nu)
        self.delayed_action = np.zeros(self.model.nu)
        self.use_delay = self.randomize and self.np_random.random() < 0.5
        self.air_time = np.zeros(2)
        self.was_in_contact = np.ones(2, dtype=bool)
        self.step_count = 0
        self.gait_time = 0.0
        return self._observe(), {}

    def step(self, action):
        action = np.clip(action, -1.0, 1.0).copy()
        # Locked joints: yaw and lateral abduction are not part of the gait.
        action[[0, 1, 5, 6]] = 0.0
        self._apply_action(action)
        self._maybe_push()
        for _ in range(DECIMATION):
            mujoco.mj_step(self.model, self.data)
        self.step_count += 1
        self.gait_time += DECIMATION * self.model.opt.timestep

        contacts = self._foot_contacts()
        reward = self._compute_reward(action, contacts)
        self.last_action = action
        terminated = self._has_fallen()
        truncated = self.step_count >= MAX_EPISODE_STEPS
        return self._observe(), reward, terminated, truncated, {}

    def _apply_action(self, action):
        # The policy cannot move the feet sideways or rotate them in yaw.
        # Only sagittal-plane hip, knee and ankle motion remains learnable.
        action = np.asarray(action, dtype=np.float32).copy()
        action[[0, 1, 5, 6]] = 0.0
        applied = self.delayed_action if self.use_delay else action
        self.delayed_action = action
        self.filtered_action += ACTION_SMOOTHING * (applied - self.filtered_action)
        target = DEFAULT_POSE + ACTION_SCALE * self.filtered_action
        target[[0, 1, 5, 6]] = 0.0
        self.data.ctrl[:] = np.clip(target, self.joint_low, self.joint_high)

    def _observe(self):
        joint_pos = self.data.qpos[self.qpos_ids] - DEFAULT_POSE
        joint_vel = self.data.qvel[self.qvel_ids] * 0.1
        phase = self._gait_phase_features()
        reference_pose = self._reference_joint_pose()
        obs = np.concatenate([
            self._gravity_in_body(),
            self.data.sensor("gyro").data,
            joint_pos,
            joint_vel,
            self.last_action,
            [self.command],
            phase,
            reference_pose - DEFAULT_POSE,
            [self.data.sensor("vel").data[1]],
            self._foot_contacts().astype(np.float32),
        ])
        return obs.astype(np.float32)

    def _compute_reward(self, action, contacts):
        body_velocity = self.data.sensor("vel").data
        gravity = self._gravity_in_body()
        yaw_rate = self.data.sensor("gyro").data[2]
        joint_pos = self.data.qpos[self.qpos_ids]
        joint_vel = self.data.qvel[self.qvel_ids]
        torque = self.data.actuator_force

        velocity_error = (body_velocity[0] - self.command) ** 2 + body_velocity[1] ** 2
        height_error = (self.data.qpos[2] - self.target_height) ** 2
        pitch_tilt = gravity[0] ** 2
        roll_tilt = gravity[1] ** 2
        lateral_speed = body_velocity[1]

        reward = 1.0 * np.exp(-velocity_error / 0.0025)
        reward += 0.2 * np.exp(-yaw_rate ** 2 / 0.25)
        # Roll is weighted more strongly: lateral collapse is the current failure mode.
        reward += 1.2 * np.exp(-14.0 * roll_tilt - 10.0 * pitch_tilt)
        reward -= 0.8 * lateral_speed ** 2
        reward += 0.2
        reward += 1.2 * self._air_time_reward(contacts)
        # Reference-motion imitation: PPO tracks a deterministic alternating bird gait.
        reference_pose = self._reference_joint_pose()
        reference_error = joint_pos - reference_pose
        reference_weights = np.array([0.3, 1.2, 1.0, 1.0, 0.8] * 2)
        weighted_error = np.mean(reference_weights * reference_error ** 2)
        reward += 1.5 * np.exp(-weighted_error / 0.12)
        reward += 0.30 * self._phase_contact_reward(contacts)
        # Reward forward progress while retaining a strong velocity-tracking objective.
        reward += 0.25 * np.clip(body_velocity[0], 0.0, 0.25) / 0.25
        reward -= 35.0 * height_error
        reward -= 0.05 * np.sum((action - self.last_action) ** 2)
        reward -= 0.02 * np.sum(np.abs(torque * joint_vel))
        reward -= 0.05 * np.sum((joint_pos - DEFAULT_POSE) ** 2)
        return float(reward)

    def _gait_phase(self, side_index):
        # Left and right feet are half a cycle out of phase: L -> R -> L.
        side_offset = 0.0 if side_index == 0 else np.pi
        return (INITIAL_GAIT_PHASE + 2.0 * np.pi * self.gait_frequency * self.gait_time + side_offset) % (2.0 * np.pi)

    def _gait_phase_features(self):
        phase = self._gait_phase(0)
        return np.array([np.sin(phase), np.cos(phase)], dtype=np.float32)

    def _reference_joint_pose(self):
        """Forward bird gait: IK tracks the foot path, not isolated joint waves."""
        return reference_pose(
            self._gait_phase(0), self.command, self.gait_frequency,
            self.max_step_length, self.joint_low, self.joint_high
        )

    def _phase_contact_reward(self, contacts):
        if self.command <= 0.015:
            return 0.0
        # A foot is expected to remain in contact through the full stance phase.
        expected_contact = np.array([
            (self._gait_phase(i) % (2.0 * np.pi)) / (2.0 * np.pi) < STANCE_FRACTION
            for i in range(2)
        ])
        return float(np.mean(contacts == expected_contact))

    def _air_time_reward(self, contacts):
        first_contact = contacts & ~self.was_in_contact
        reward = np.sum((self.air_time - MIN_AIR_TIME) * first_contact)
        self.air_time = np.where(contacts, 0.0, self.air_time + DECIMATION * self.model.opt.timestep)
        self.was_in_contact = contacts
        return reward if self.command > 0.02 else 0.0

    def _foot_contacts(self):
        contacts = np.zeros(2, dtype=bool)
        for contact in self.data.contact[:self.data.ncon]:
            pair = {contact.geom1, contact.geom2}
            if self.floor_geom_id not in pair:
                continue
            for index, toe_ids in enumerate(self.foot_geom_ids):
                contacts[index] |= any(foot_id in pair for foot_id in toe_ids)
        return contacts

    def _has_fallen(self):
        too_low = self.data.qpos[2] < 0.6 * self.target_height
        return bool(too_low or self._gravity_in_body()[2] > FALL_GRAVITY_Z)

    def _gravity_in_body(self):
        rotation = self.data.xmat[self.pelvis_id].reshape(3, 3)
        return rotation.T @ np.array([0.0, 0.0, -1.0])

    def _sample_command(self):
        if not self.randomize:
            return 0.08
        if self.np_random.random() < STANDING_PROBABILITY:
            return 0.0
        return float(self.np_random.uniform(*COMMAND_RANGE))

    def _maybe_push(self):
        self.data.xfrc_applied[self.pelvis_id, :3] = 0.0
        if not self.randomize or self.step_count % PUSH_INTERVAL_STEPS > 3:
            return
        if self.step_count % PUSH_INTERVAL_STEPS == 0:
            direction = self.np_random.normal(size=2)
            direction /= np.linalg.norm(direction) + 1e-8
            self._push = PUSH_FORCE * direction * self.np_random.uniform(0.3, 1.0)
        self.data.xfrc_applied[self.pelvis_id, :2] = self._push

    def _randomize_model(self):
        self.model.geom_friction[:] = self._base_friction
        self.model.body_mass[:] = self._base_mass
        self.model.actuator_gainprm[:, 0] = self._base_gain
        self.model.actuator_biasprm[:, 1] = -self._base_gain
        if not self.randomize:
            return
        self.model.geom_friction[:, 0] *= self.np_random.uniform(0.8, 1.2)
        self.model.body_mass[:] *= self.np_random.uniform(0.95, 1.05)
        gain_scale = self.np_random.uniform(0.85, 1.15, self.model.nu)
        self.model.actuator_gainprm[:, 0] = self._base_gain * gain_scale
        self.model.actuator_biasprm[:, 1] = -self._base_gain * gain_scale

    def _place_robot(self):
        mujoco.mj_resetData(self.model, self.data)
        noise = self.np_random.uniform(-0.02, 0.02, len(DEFAULT_POSE)) if self.randomize else 0.0
        self.data.qpos[self.qpos_ids] = DEFAULT_POSE + noise
        self.data.qpos[2] = 0.3
        self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        mujoco.mj_forward(self.model, self.data)
        self.data.qpos[2] += 0.002 - self._lowest_foot_point()
        self.data.ctrl[:] = DEFAULT_POSE
        mujoco.mj_forward(self.model, self.data)

    def _lowest_foot_point(self):
        toe_ids = [geom_id for side_ids in self.foot_geom_ids for geom_id in side_ids]
        return min(self.data.geom_xpos[geom_id][2] - self.model.geom_size[geom_id][0]
                   for geom_id in toe_ids)

    def _measure_standing_height(self):
        self.randomize, previous = False, self.randomize
        self._place_robot()
        height = float(self.data.qpos[2])
        self.randomize = previous
        return height
