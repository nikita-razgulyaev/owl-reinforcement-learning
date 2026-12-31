"""Shared inverse-kinematics reference for a forward, flat-footed owl gait.

Feet remain in fixed lateral tracks. There is no lateral abduction or yaw
steering: gait is produced by alternating forward/backward foot trajectories.
The three toe rays are modelled as a rigid foot plate during stance.
"""
import math
import numpy as np

DEFAULT_POSE = np.array([0.0, 0.0, -0.4, 0.8, -0.4] * 2, dtype=float)
THIGH_LENGTH = 0.06
SHIN_LENGTH = 0.08
FOOT_OFFSET_X = 0.02
FOOT_OFFSET_Z = -0.075
FOOT_CENTER_Z = -0.204
STANCE_FRACTION = 0.66
STRIDE_MULTIPLIER = 1.12  # larger forward reach; capped to preserve balance
SQUAT_DEPTH = 0.001      # minimal whole-body height modulation
SUPPORT_KNEE_BEND_HEIGHT = 0.009  # 9 mm support-leg flexion during opposite swing
# Start with the left foot planted and the right foot already in swing.
INITIAL_GAIT_PHASE = 2.0 * math.pi * 0.16
SWING_HEIGHT = 0.018
SWING_TOE_PITCH = 0.025  # subtle toe clearance during swing; zero at contact


def _clamp(value, low, high):
    return max(low, min(high, value))


def foot_target(phase, stride, stance_fraction=STANCE_FRACTION):
    """Return (forward_x, lift_z, foot_pitch) for one normalized gait phase.

    phase=0 is a flat-foot touchdown.  The stance foot travels backward
    relative to the torso; the swing foot then lifts and advances forward.
    """
    p = phase % (2.0 * math.pi) / (2.0 * math.pi)
    if p < stance_fraction:
        u = p / stance_fraction
        x = 0.5 * stride - stride * u
        return x, 0.0, 0.0

    u = (p - stance_fraction) / (1.0 - stance_fraction)
    # Cubic Hermite keeps horizontal foot velocity continuous at lift-off
    # and touchdown: the foot is stationary in world space at both events.
    tangent = -stride * (1.0 - stance_fraction) / stance_fraction
    h00 = 2.0 * u**3 - 3.0 * u**2 + 1.0
    h10 = u**3 - 2.0 * u**2 + u
    h01 = -2.0 * u**3 + 3.0 * u**2
    h11 = u**3 - u**2
    x = (h00 * (-0.5 * stride) + h10 * tangent
         + h01 * (0.5 * stride) + h11 * tangent)
    lift = SWING_HEIGHT * math.sin(math.pi * u) ** 1.15
    # A small, smooth toe pitch helps clear the ground during swing.
    # It returns to zero at lift-off and touchdown, so contact stays flat.
    pitch = SWING_TOE_PITCH * math.sin(2.0 * math.pi * u)
    return x, lift, pitch


def _swing_envelope(phase, stance_fraction=STANCE_FRACTION):
    """Smooth 0..1 pulse while this leg is in swing."""
    p = phase % (2.0 * math.pi) / (2.0 * math.pi)
    if p < stance_fraction:
        return 0.0
    u = (p - stance_fraction) / (1.0 - stance_fraction)
    return math.sin(math.pi * u) ** 1.2


def solve_leg_ik(foot_x, foot_z, foot_pitch=0.0):
    """Solve hip/shin/tarsus angles for the desired foot centre and pitch."""
    c, s = math.cos(foot_pitch), math.sin(foot_pitch)
    # Position of the toe-plane centre relative to the tarsus pivot.
    offset_x = c * FOOT_OFFSET_X - s * FOOT_OFFSET_Z
    offset_z = s * FOOT_OFFSET_X + c * FOOT_OFFSET_Z
    ankle_x = foot_x - offset_x
    ankle_z = foot_z - offset_z

    # Convert the downward-pointing links to a conventional 2-link plane.
    x, y = -ankle_x, -ankle_z
    radius = math.hypot(x, y)
    minimum = abs(THIGH_LENGTH - SHIN_LENGTH) + 1e-6
    maximum = THIGH_LENGTH + SHIN_LENGTH - 1e-6
    radius = _clamp(radius, minimum, maximum)
    cos_knee = _clamp(
        (radius * radius - THIGH_LENGTH**2 - SHIN_LENGTH**2)
        / (2.0 * THIGH_LENGTH * SHIN_LENGTH), -1.0, 1.0
    )
    shin = math.acos(cos_knee)
    direction = math.atan2(x, y)
    shoulder_offset = math.acos(_clamp(
        (THIGH_LENGTH**2 + radius**2 - SHIN_LENGTH**2)
        / (2.0 * THIGH_LENGTH * radius), -1.0, 1.0
    ))
    hip = direction - shoulder_offset
    # Keep the foot at the requested world pitch; at stance this is zero.
    tarsus = foot_pitch - hip - shin
    return np.array([0.0, hip, shin, tarsus], dtype=float)


def reference_pose(gait_phase, command, gait_frequency, max_step_length,
                   joint_low=None, joint_high=None, roll=0.0, roll_rate=0.0,
                   lateral_velocity=0.0):
    target = DEFAULT_POSE.copy()
    if command <= 0.005:
        return target

    stride = min(
        max_step_length,
        max(0.012, command * STANCE_FRACTION / gait_frequency * STRIDE_MULTIPLIER),
    )
    # The legs are exactly half a cycle apart. Keep whole-body bob minimal;
    # stance-leg knee flexion is applied independently below.
    left_phase = gait_phase
    right_phase = gait_phase + math.pi
    squat_envelope = min(
        1.0,
        _swing_envelope(left_phase) + _swing_envelope(right_phase),
    )
    squat = SQUAT_DEPTH * squat_envelope

    for side in range(2):
        # gait_phase is the LEFT-foot phase. The RIGHT foot is half a
        # cycle ahead, so it swings while the LEFT foot supports the body.
        # Positive phase progression makes the stance foot travel backward
        # relative to the torso while the opposite swing foot advances forward.
        # Short symmetric steps avoid a forward lunge and reduce pelvis pitching.
        phase = gait_phase + (math.pi if side == 1 else 0.0)
        x, lift, pitch = foot_target(phase, stride)
        # While this leg supports the body, the opposite leg is in swing.
        # A small rise of the support-foot target relative to the pelvis makes
        # IK flex the loaded knee slightly. Ground contact anchors the foot,
        # so the bend lowers the pelvis a little instead of lifting the foot.
        # The smooth swing envelope avoids a sudden knee jerk at lift-off.
        opposite_swing = _swing_envelope(phase + math.pi)
        support_bend = SUPPORT_KNEE_BEND_HEIGHT * opposite_swing
        leg = solve_leg_ik(
            x, FOOT_CENTER_Z + squat + lift + support_bend, pitch
        )
        # No lateral leg motion: keep the abduction and yaw joints neutral.
        # Feet stay in their fixed anatomical tracks; gait is generated only
        # by forward/backward stepping and the sagittal-plane leg joints.
        turn = 0.0
        abduct = 0.0
        base = side * 5
        target[base:base + 5] = [turn, abduct, leg[1], leg[2], leg[3]]

    if joint_low is not None and joint_high is not None:
        target = np.clip(target, joint_low, joint_high)
    return target
