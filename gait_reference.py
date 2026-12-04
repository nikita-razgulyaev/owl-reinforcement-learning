"""Shared inverse-kinematics reference for a forward, flat-footed owl gait.

The foot target is expressed relative to the hip pivot.  The three toe rays
are modelled as a rigid foot plate during stance: all toe contact surfaces
share one height and the foot pitch is exactly zero at touchdown/stance.
"""
import math
import numpy as np

DEFAULT_POSE = np.array([0.0, -0.4, 0.8, -0.4] * 2, dtype=float)
THIGH_LENGTH = 0.06
SHIN_LENGTH = 0.08
FOOT_OFFSET_X = 0.02
FOOT_OFFSET_Z = -0.075
FOOT_CENTER_Z = -0.204
STANCE_FRACTION = 0.62
SWING_HEIGHT = 0.035
SWING_TOE_LIFT = 0.0  # keep the whole foot level during both swing and stance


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
    # Keep the entire four-toe foot plate level throughout the cycle.
    # The lift is produced by the leg joints, not by rolling over the toes.
    pitch = 0.0
    return x, lift, pitch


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
                   joint_low=None, joint_high=None):
    target = DEFAULT_POSE.copy()
    if command <= 0.005:
        return target

    stride = min(max_step_length, max(0.02, command * STANCE_FRACTION / gait_frequency))
    for side in range(2):
        phase = gait_phase + (math.pi if side else 0.0)
        x, lift, pitch = foot_target(phase, stride)
        leg = solve_leg_ik(x, FOOT_CENTER_Z + lift, pitch)
        base = side * 4
        target[base:base + 4] = leg

    if joint_low is not None and joint_high is not None:
        target = np.clip(target, joint_low, joint_high)
    return target
