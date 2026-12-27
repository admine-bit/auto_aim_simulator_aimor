"""Protocol regression checks for the simulator-side legacy serial bridge."""

import math
import struct
import unittest
import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import bridge


def feedback_meta():
    meta = bytearray(bridge.META_SIZE)
    struct.pack_into("<ff", meta, bridge.POSE_BASE + 64 + 48,
                     0.0, bridge.GIMBAL_FEEDBACK_SCHEMA)
    return meta


class BridgeGimbalOffsetTest(unittest.TestCase):
    def test_reads_signed_degrees_from_simulator_toml(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.toml"
            for yaw, pitch in ((-0.95, -3.3), (1.25, 0.2), (-0.3, 2.0)):
                with self.subTest(yaw=yaw, pitch=pitch):
                    path.write_text(f"[vehicle.gimbal_offset]\nyaw_deg = {yaw}\npitch_deg = {pitch}\n")
                    with patch.object(bridge, "SIMULATOR_CONFIG", path):
                        self.assertEqual(bridge.load_gimbal_offsets(),
                                         {"yaw_deg": yaw, "pitch_deg": pitch})

    def test_runtime_offsets_add_without_changing_source_or_accumulating(self):
        source = {"yaw_offset": 0.4, "pitch_offset": 0.6,
                  "buff_yaw_offset": 0.7, "buff_pitch_offset": 0.6,
                  "buff_big_yaw_offset_deg": -0.1, "buff_big_pitch_offset_deg": 0.65,
                  "camera_matrix": [1.0, 0.0, 2.0], "nested": {"enabled": True}}
        before = json.loads(json.dumps(source))
        offsets = {"yaw_deg": -0.95, "pitch_deg": -3.3}
        first = bridge.apply_gimbal_offsets(source, offsets)
        second = bridge.apply_gimbal_offsets(source, offsets)
        self.assertAlmostEqual(first["yaw_offset"], -0.55)
        self.assertAlmostEqual(first["pitch_offset"], -2.7)
        self.assertEqual(first, second)
        for key in ("buff_yaw_offset", "buff_pitch_offset", "buff_big_yaw_offset_deg",
                    "buff_big_pitch_offset_deg"):
            self.assertEqual(first[key], before[key])
        first["nested"]["enabled"] = False
        first["camera_matrix"][0] = 99.0
        self.assertEqual(source, before)
        self.assertEqual(offsets, {"yaw_deg": -0.95, "pitch_deg": -3.3})

    def test_independent_buff_offsets_override_buff_total_without_affecting_armor(self):
        source = {"yaw_offset": 0.4, "pitch_offset": 0.6,
                  "buff_yaw_offset": 0.3, "buff_pitch_offset": 0.0,
                  "buff_big_yaw_offset_deg": -0.1, "buff_big_pitch_offset_deg": 0.65}
        offsets = {"yaw_deg": -0.44, "pitch_deg": -1.37,
                   "buff_yaw_deg": -0.69, "buff_pitch_deg": -1.75}
        cfg = bridge.apply_gimbal_offsets(source, offsets)
        # Armor sees source + armor trim
        self.assertAlmostEqual(cfg["yaw_offset"], -0.04)
        self.assertAlmostEqual(cfg["pitch_offset"], -0.77)
        # Buff (yaw_offset + buff_yaw_offset) sees source total + buff trim
        self.assertAlmostEqual(cfg["yaw_offset"] + cfg["buff_yaw_offset"],
                               source["yaw_offset"] + source["buff_yaw_offset"] + offsets["buff_yaw_deg"])
        self.assertAlmostEqual(cfg["pitch_offset"] + cfg["buff_pitch_offset"],
                               source["pitch_offset"] + source["buff_pitch_offset"] + offsets["buff_pitch_deg"])
        self.assertEqual(cfg["buff_big_yaw_offset_deg"], source["buff_big_yaw_offset_deg"])
        self.assertEqual(cfg["buff_big_pitch_offset_deg"], source["buff_big_pitch_offset_deg"])

    def test_legacy_simulator_configs_and_missing_axis_default_to_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.toml"
            for text in ("", "[vehicle]\ngimbal_rotation_speed = 3.0\n",
                         "[vehicle.gimbal_offset]\n"):
                with self.subTest(text=text):
                    path.write_text(text)
                    offsets = bridge.load_gimbal_offsets(path)
                    self.assertEqual(offsets, {"yaw_deg": 0.0, "pitch_deg": 0.0})
                    source = {"yaw_offset": 0.4, "pitch_offset": 0.6}
                    self.assertEqual(bridge.apply_gimbal_offsets(source, offsets), source)
            path.write_text("[vehicle.gimbal_offset]\npitch_deg = 0.2\n")
            self.assertEqual(bridge.load_gimbal_offsets(path),
                             {"yaw_deg": 0.0, "pitch_deg": 0.2})

    def test_invalid_simulator_angles_and_tables_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.toml"
            for key in ("yaw_deg", "pitch_deg"):
                for value in ("true", "false", '"0.2"', "nan", "+nan", "-nan",
                              "inf", "+inf", "-inf", "1e1000", "[]", "{}", ""):
                    with self.subTest(key=key, value=value):
                        path.write_text(f"[vehicle.gimbal_offset]\n{key} = {value}\n")
                        with self.assertRaises(RuntimeError):
                            bridge.load_gimbal_offsets(path)
            for text in ("vehicle = 1", "[vehicle]\ngimbal_offset = false"):
                with self.subTest(text=text):
                    path.write_text(text)
                    with self.assertRaises(RuntimeError):
                        bridge.load_gimbal_offsets(path)

    def test_invalid_source_angles_and_nonfinite_sums_are_rejected(self):
        source = {"yaw_offset": 0.4, "pitch_offset": 0.6}
        for key in ("yaw_offset", "pitch_offset"):
            for value in (True, False, "0.2", None, math.nan, math.inf, -math.inf):
                with self.subTest(key=key, value=value):
                    with self.assertRaises(RuntimeError):
                        bridge.apply_gimbal_offsets({**source, key: value}, {})
        for key in ("yaw_deg", "pitch_deg"):
            for value in (True, "0.2", math.nan, math.inf, -math.inf):
                with self.subTest(key=key, value=value):
                    with self.assertRaises(RuntimeError):
                        bridge.apply_gimbal_offsets(source, {key: value})
        with self.assertRaises(RuntimeError):
            bridge.apply_gimbal_offsets({**source, "yaw_offset": 1e308}, {"yaw_deg": 1e308})

    def test_native_compensation_keeps_wire_angles_and_confirmation_unmodified(self):
        config = bridge.apply_gimbal_offsets(
            {"yaw_offset": 0.4, "pitch_offset": 0.6},
            {"yaw_deg": -0.95, "pitch_deg": -3.3})
        yaw = math.radians(config["yaw_offset"])
        pitch = -math.radians(config["pitch_offset"])
        meta = feedback_meta()
        meta[bridge.VISION_MODE_OFFSET] = 3
        feedback_before = bridge.receive_frame(meta, 0.0)
        frame = struct.pack(bridge.TX_FORMAT, 0x5A, 2, yaw, 0, 0, pitch, 0, 0, 0xA5)
        bridge.publish_command(meta, frame)
        command = struct.unpack_from("<QfffB11x", meta, bridge.GIMBAL_CMD_BASE + 64)
        self.assertAlmostEqual(command[1], config["yaw_offset"], places=5)
        self.assertAlmostEqual(command[2], -90.0 + config["pitch_offset"], places=5)
        self.assertEqual(command[4], 1)
        self.assertEqual(len(frame), 27)
        self.assertEqual(len(feedback_before), 49)
        self.assertEqual(bridge.receive_frame(meta, 0.0), feedback_before)
        self.assertEqual(meta[bridge.FIRE_TOGGLE_OFFSET], 0)


class BridgeFeedbackTest(unittest.TestCase):
    def test_pitch_velocity_is_direct_signed_feedback_at_the_new_offsets(self):
        meta = feedback_meta()
        yaw, pitch = 0.2, -0.3
        cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
        cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
        base = bridge.POSE_BASE
        meta[base] = 0x80 | 2
        # The active triple-buffer slot need not be zero. Its pitch rate comes from
        # the same frame snapshot, including when the host resends that snapshot.
        slot = base + 64 + 2 * 64
        struct.pack_into("<Q3f4f4xQ2f", meta, slot, 9, 0, 0, 0,
                         cy * cp, -sy * sp, cy * sp, sy * cp,
                         123, 0.0, bridge.GIMBAL_FEEDBACK_SCHEMA)
        odom_slot = bridge.POSE_BASE + 256 + 64
        struct.pack_into("<Q3f4f4xQ", meta, odom_slot,
                         9, 1.25, -2.5, 3.75, 1, 0, 0, 0, 123)
        for velocity in (0.0, -1.25, 2.5):
            for toggle in (0, 1, 1, 0):
                with self.subTest(velocity=velocity, toggle=toggle):
                    struct.pack_into("<f", meta, slot + 48, velocity)
                    meta[bridge.FIRE_TOGGLE_OFFSET] = toggle
                    before = bytes(meta)
                    frame = bridge.receive_frame(meta, -0.5)
                    self.assertEqual(len(frame), 49)
                    self.assertAlmostEqual(struct.unpack_from("<f", frame, 26)[0], pitch)
                    self.assertEqual(struct.unpack_from("<f", frame, 30)[0], velocity)
                    self.assertEqual(struct.unpack_from("<3f", frame, 34), (1.25, -2.5, 3.25))
                    self.assertEqual(frame[46:49], bytes((1, toggle, 0xA5)))
                    self.assertEqual(bridge.receive_frame(meta, -0.5), frame)
                    self.assertEqual(bytes(meta), before)

    def test_old_or_invalid_pitch_feedback_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "pitch_vel"):
            bridge.receive_frame(bytearray(bridge.META_SIZE), 0.0)
        for rate, schema in ((math.nan, 1.0), (math.inf, 1.0), (-math.inf, 1.0),
                             (0.0, 0.0), (0.0, 2.0), (0.0, math.nan)):
            with self.subTest(rate=rate, schema=schema):
                meta = feedback_meta()
                struct.pack_into("<ff", meta, bridge.POSE_BASE + 64 + 48, rate, schema)
                with self.assertRaisesRegex(RuntimeError, "pitch_vel"):
                    bridge.receive_frame(meta, 0.0)

    def test_tx_pitch_velocity_stays_a_27_byte_ignored_control_slot(self):
        commands = []
        for pitch_velocity in (0.0, -12.0, 8.0):
            meta = feedback_meta()
            meta[bridge.VISION_MODE_OFFSET] = 3
            frame = struct.pack(bridge.TX_FORMAT, 0x5A, 1, .2, 0, 0,
                                -.1, pitch_velocity, 0, 0xA5)
            self.assertEqual(len(frame), 27)
            with patch.object(bridge.time, "time_ns", return_value=123):
                bridge.publish_command(meta, frame)
            commands.append(bytes(meta[bridge.GIMBAL_CMD_BASE:
                                       bridge.GIMBAL_CMD_BASE + 192]))
        self.assertEqual(commands, [commands[0]] * 3)

    def test_feedback_is_current_49_byte_wire_layout_in_all_modes(self):
        meta = feedback_meta()
        for mode in range(6):
            meta[bridge.VISION_MODE_OFFSET] = mode
            for toggle in (0, 1, 1, 0):
                meta[3658] = toggle
                frame = bridge.receive_frame(meta, 0.0)
                self.assertEqual(len(frame), 49)
                self.assertEqual(frame[0], 0x5A)
                self.assertEqual(frame[1], mode)
                self.assertEqual(frame[46], 1)
                self.assertEqual(frame[47], toggle)
                self.assertEqual(frame[48], 0xA5)
        self.assertEqual(bridge.TX_SIZE, 27)

    def test_fire_request_does_not_fabricate_confirmation(self):
        meta = feedback_meta()
        meta[bridge.VISION_MODE_OFFSET] = 3
        frame = struct.pack(bridge.TX_FORMAT, 0x5A, 2, .2, 0, 0, -.1, 0, 0, 0xA5)
        bridge.publish_command(meta, frame)
        self.assertEqual(meta[3658], 0)
        self.assertEqual(bridge.receive_frame(meta, 0.0)[47], 0)
        # Only simulator-side success changes the persistent physical feedback bit.
        meta[3658] = 1
        self.assertEqual(bridge.receive_frame(meta, 0.0)[47], 1)
        self.assertEqual(bridge.receive_frame(meta, 0.0)[47], 1)

    def test_optional_trace_correlates_exact_published_timestamp_without_retry(self):
        meta=feedback_meta()
        meta[bridge.VISION_MODE_OFFSET]=3
        frame=struct.pack(bridge.TX_FORMAT,0x5A,2,.2,0,0,-.1,0,0,0xA5)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"trace.jsonl"
            with patch.dict(os.environ,{"DAEDALUS_FIRE_TRACE":str(path)}):
                bridge.publish_command(meta,frame)
            rows=[json.loads(row) for row in path.read_text().splitlines()]
            self.assertEqual(len(rows),1)
            cmd=struct.unpack_from("<QfffB11x",meta,bridge.GIMBAL_CMD_BASE+64)
            self.assertEqual(rows[0]["request_id"],str(cmd[0]))
            self.assertEqual(rows[0]["fire"],1)
            self.assertEqual(cmd[4],1)

    def test_yaw_velocity_feedback_uses_pose_timestamps_and_wraps(self):
        meta = feedback_meta()
        feedback = bridge.GimbalFeedback()
        base = bridge.POSE_BASE
        meta[base] = 0x80
        for seq, timestamp_ns, yaw_degrees in (
            (1, 1_000_000_000, 179.0),
            (2, 1_020_000_000, -179.0),
        ):
            half_yaw = math.radians(yaw_degrees) / 2.0
            struct.pack_into("<Q3f4f4xQ", meta, base + 64, seq, 0, 0, 0,
                             math.cos(half_yaw), 0, 0, math.sin(half_yaw), timestamp_ns)
            frame = struct.unpack(bridge.RX_FORMAT, bridge.receive_frame(meta, 0.0, feedback))
        self.assertAlmostEqual(frame[7], math.radians(2.0) / 0.02, places=4)
        repeated = struct.unpack(bridge.RX_FORMAT, bridge.receive_frame(meta, 0.0, feedback))
        self.assertAlmostEqual(repeated[7], frame[7], places=5)

    def test_feedback_forwards_vision_mode(self):
        meta = feedback_meta()
        for mode in range(6):
            with self.subTest(mode=mode):
                meta[bridge.VISION_MODE_OFFSET] = mode
                feedback = struct.unpack(
                    bridge.RX_FORMAT, bridge.receive_frame(meta, 0.0))
                self.assertEqual(feedback[1], mode)

        meta[bridge.VISION_MODE_OFFSET] = 255
        feedback = struct.unpack(bridge.RX_FORMAT, bridge.receive_frame(meta, 0.0))
        self.assertEqual(feedback[1], 0)

    def test_idle_mode_blocks_stale_vision_command(self):
        frame = struct.pack(bridge.TX_FORMAT, 0x5A, 2, 0.2, 0, 0, -0.1, 0, 0, 0xA5)
        for vision_mode, expected_distance, expected_fire in ((0, -1.0, 0), (2, 1.0, 1)):
            with self.subTest(vision_mode=vision_mode):
                meta = feedback_meta()
                meta[bridge.VISION_MODE_OFFSET] = vision_mode
                bridge.publish_command(meta, frame)
                command = struct.unpack_from("<QfffB11x", meta, bridge.GIMBAL_CMD_BASE + 64)
                self.assertEqual(command[3], expected_distance)
                self.assertEqual(command[4], expected_fire)

    def test_feedback_applies_configured_height_offset(self):
        meta = feedback_meta()
        tilt = math.radians(25.0) / 2.0
        for channel, position, quaternion in (
            (0, (0.0, 0.0, 0.0), (math.cos(tilt), 0.0, -math.sin(tilt), 0.0)),
            (1, (1.2, -0.4, 0.85), (1.0, 0.0, 0.0, 0.0)),
        ):
            base = bridge.POSE_BASE + channel * 256
            meta[base] = 0x80
            struct.pack_into("<Q3f4f4xQ", meta, base + 64, 1, *position, *quaternion, 123)

        for offset, expected_z in ((0.0, 0.85), (-0.5, 0.35), (-1.0, -0.15)):
            with self.subTest(offset=offset):
                feedback = struct.unpack(
                    bridge.RX_FORMAT, bridge.receive_frame(meta, offset))
                self.assertEqual(feedback[0], 0x5A)
                self.assertEqual(feedback[-1], 0xA5)
                self.assertAlmostEqual(feedback[8], -2.0 * tilt, places=5)
                self.assertAlmostEqual(feedback[12], expected_z, places=5)


if __name__ == "__main__":
    unittest.main()
