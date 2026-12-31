"""Offline-only contract helpers for PPO/server/ESP32 integration tests.

This module deliberately does NOT convert PPO actions to servo degrees: physical
joint zero, direction and scale are not calibrated yet. FakeActuator only checks
routing/range and records commands; it never touches hardware.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

OBS_SIZE = 52
ACTION_SIZE = 10
LOCKED_ACTION_INDICES = (0, 1, 5, 6)
LEG_ACTION_TO_SERVO = {2: 7, 3: 8, 4: 9, 7: 11, 8: 12, 9: 13}
LEG_SERVO_IDS = frozenset(LEG_ACTION_TO_SERVO.values())
NUM_SERVOS = 22


class ContractError(ValueError):
    """Input does not satisfy the documented transfer contract."""


def _finite_vector(value: Any, length: int, name: str) -> List[float]:
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ContractError(f"{name} must be a sequence of {length} values")
    try:
        result = [float(v) for v in value]
    except (TypeError, ValueError) as exc:
        raise ContractError(f"{name} contains a non-numeric value") from exc
    if not all(math.isfinite(v) for v in result):
        raise ContractError(f"{name} contains NaN or infinity")
    return result


def validate_observation(observation: Sequence[float]) -> List[float]:
    """Validate shape and finiteness only; feature semantics remain unresolved."""
    return _finite_vector(observation, OBS_SIZE, "observation")


def sanitize_policy_action(action: Sequence[float]) -> List[float]:
    """Apply the same locked-channel rule as owl_env; does not scale to servos."""
    values = _finite_vector(action, ACTION_SIZE, "action")
    values = [max(-1.0, min(1.0, v)) for v in values]
    for index in LOCKED_ACTION_INDICES:
        values[index] = 0.0
    return values


def normalize_imu_packet(packet: Mapping[str, Any]) -> Dict[str, Any]:
    """Normalize an ESP32 imu_contacts packet without inventing missing signals."""
    if packet.get("type") != "imu_contacts":
        raise ContractError("packet type must be imu_contacts")
    result: Dict[str, Any] = {"type": "imu_contacts"}
    for key in ("gyro_rad_s", "gravity_body", "accel_g"):
        if key in packet:
            result[key] = _finite_vector(packet[key], 3, key)
    if "gyro_rad_s" not in result and "gravity_body" not in result:
        raise ContractError("IMU packet must contain gyro_rad_s or gravity_body")
    feet = packet.get("foot_contacts")
    if feet is None and ("left_foot" in packet or "right_foot" in packet):
        if "left_foot" not in packet or "right_foot" not in packet:
            raise ContractError("both left_foot and right_foot are required")
        feet = [packet["left_foot"], packet["right_foot"]]
    if feet is not None:
        if not isinstance(feet, (list, tuple)) or len(feet) != 2:
            raise ContractError("foot_contacts must contain exactly two values")
        result["foot_contacts"] = [bool(feet[0]), bool(feet[1])]
    if "ts_ms" in packet:
        try:
            ts = int(packet["ts_ms"])
        except (TypeError, ValueError) as exc:
            raise ContractError("ts_ms must be an integer") from exc
        if ts < 0:
            raise ContractError("ts_ms must be non-negative")
        result["ts_ms"] = ts
    return result


@dataclass
class FakeActuator:
    """No-hardware sink for already calibrated degree commands."""
    min_angle: int = 0
    max_angle: int = 180
    commands: List[Dict[int, int]] = field(default_factory=list)

    def send_leg_targets(self, targets: Mapping[int, Any]) -> Dict[int, int]:
        if set(targets) != set(LEG_SERVO_IDS):
            missing = sorted(LEG_SERVO_IDS - set(targets))
            extra = sorted(set(targets) - set(LEG_SERVO_IDS))
            raise ContractError(f"leg target channels mismatch; missing={missing}, extra={extra}")
        frame: Dict[int, int] = {}
        for channel, raw in targets.items():
            if isinstance(raw, bool):
                raise ContractError(f"servo {channel} target cannot be boolean")
            try:
                value = float(raw)
            except (TypeError, ValueError) as exc:
                raise ContractError(f"servo {channel} target must be numeric") from exc
            if not math.isfinite(value) or not value.is_integer():
                raise ContractError(f"servo {channel} target must be a finite integer degree")
            angle = int(value)
            if not self.min_angle <= angle <= self.max_angle:
                raise ContractError(f"servo {channel} target {angle} outside [{self.min_angle}, {self.max_angle}]")
            frame[int(channel)] = angle
        self.commands.append(dict(frame))
        return frame


@dataclass
class FakeServoStreams:
    """Model the server distinction: device_state syncs commands, not measurements."""
    command_angles: List[Optional[float]] = field(default_factory=lambda: [None] * NUM_SERVOS)
    measured_angles: List[Optional[float]] = field(default_factory=lambda: [None] * NUM_SERVOS)

    def apply_device_state(self, angles: Sequence[Any]) -> None:
        if not isinstance(angles, (list, tuple)) or len(angles) != NUM_SERVOS:
            raise ContractError("device_state angles must contain 22 values")
        parsed = _finite_vector(angles, NUM_SERVOS, "device_state angles")
        if any(not v.is_integer() or not 0 <= v <= 180 for v in parsed):
            raise ContractError("device_state angles must be integer degrees in [0,180]")
        self.command_angles = parsed
        # Intentionally do not modify measured_angles.

    def apply_encoder_measurements(self, angles: Sequence[Any]) -> None:
        if not isinstance(angles, (list, tuple)) or len(angles) != NUM_SERVOS:
            raise ContractError("encoder measurements must contain 22 values")
        parsed = _finite_vector(angles, NUM_SERVOS, "encoder measurements")
        if any(not 0 <= v <= 180 for v in parsed):
            raise ContractError("encoder measurements outside [0,180]")
        self.measured_angles = parsed
