import unittest
import json
from pathlib import Path

from transfer_contract_harness import (
    ContractError, FakeActuator, FakeServoStreams, LEG_SERVO_IDS,
    normalize_imu_packet, sanitize_policy_action, validate_observation,
)


class ObservationTests(unittest.TestCase):
    def test_accepts_52_finite_values(self):
        self.assertEqual(len(validate_observation([0.0] * 52)), 52)

    def test_rejects_wrong_size_and_nan(self):
        with self.assertRaises(ContractError):
            validate_observation([0.0] * 51)
        with self.assertRaises(ContractError):
            validate_observation([float('nan')] + [0.0] * 51)


class ActionTests(unittest.TestCase):
    def test_clips_and_locks_non_leg_channels(self):
        result = sanitize_policy_action([2, -2, .1, .2, .3, .4, .5, .6, .7, .8])
        self.assertEqual([result[i] for i in (0, 1, 5, 6)], [0.0] * 4)
        self.assertEqual(result[2], .1)
        self.assertEqual(result[3], .2)
        self.assertEqual(result[4], .3)
        self.assertEqual(result[7:], [.6, .7, .8])

    def test_rejects_nonfinite_action(self):
        with self.assertRaises(ContractError):
            sanitize_policy_action([0] * 9 + [float('inf')])


class ImuPacketTests(unittest.TestCase):
    def test_accepts_firmware_shaped_packet(self):
        packet = normalize_imu_packet({
            'type': 'imu_contacts', 'ts_ms': 100,
            'gyro_rad_s': [0, 0, 0], 'gravity_body': [0, 0, 1],
            'accel_g': [0, 0, 1], 'foot_contacts': [True, False],
        })
        self.assertEqual(packet['foot_contacts'], [True, False])
        self.assertEqual(packet['ts_ms'], 100)

    def test_rejects_partial_feet_and_invalid_vector(self):
        with self.assertRaises(ContractError):
            normalize_imu_packet({'type': 'imu_contacts', 'gyro_rad_s': [0, 0, 0], 'left_foot': True})
        with self.assertRaises(ContractError):
            normalize_imu_packet({'type': 'imu_contacts', 'gyro_rad_s': [0, 0]})


class FakeActuatorTests(unittest.TestCase):
    def test_routes_exactly_six_leg_servo_channels(self):
        actuator = FakeActuator()
        frame = {channel: 90 for channel in LEG_SERVO_IDS}
        self.assertEqual(actuator.send_leg_targets(frame), frame)
        self.assertEqual(len(actuator.commands), 1)

    def test_rejects_non_leg_channel_and_out_of_range(self):
        actuator = FakeActuator()
        with self.assertRaises(ContractError):
            actuator.send_leg_targets({7: 90, 8: 90, 9: 90, 10: 90, 12: 90, 13: 90})
        with self.assertRaises(ContractError):
            actuator.send_leg_targets({7: 90, 8: 90, 9: 90, 11: 90, 12: 181, 13: 90})


class ReplayFixtureTests(unittest.TestCase):
    def test_synthetic_replay_fixture_packets_are_valid(self):
        fixture = Path(__file__).parent / "fixtures/synthetic_esp32_replay.jsonl"
        packets = [json.loads(line) for line in fixture.read_text(encoding="utf-8").splitlines() if line.strip()]
        imu_packets = [p for p in packets if p.get("type") == "imu_contacts"]
        self.assertEqual(len(imu_packets), 2)
        for packet in imu_packets:
            self.assertEqual(normalize_imu_packet(packet)["type"], "imu_contacts")


class StreamSeparationTests(unittest.TestCase):
    def test_device_state_does_not_fabricate_encoder_measurements(self):
        streams = FakeServoStreams()
        streams.apply_device_state([90] * 22)
        self.assertEqual(streams.command_angles[7], 90)
        self.assertIsNone(streams.measured_angles[7])
        streams.apply_encoder_measurements([91] * 22)
        self.assertEqual(streams.measured_angles[7], 91)
        self.assertEqual(streams.command_angles[7], 90)


if __name__ == '__main__':
    unittest.main(verbosity=2)
