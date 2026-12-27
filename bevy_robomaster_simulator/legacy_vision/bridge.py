#!/usr/bin/env python3
"""Bridge Talos poses and real launch feedback to the current imca serial protocol."""

import argparse
import copy
import json
import math
import mmap
import os
import pty
import select
import shutil
import signal
import struct
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import yaml

META_SIZE = 3712
POSE_BASE = 256
GIMBAL_CMD_BASE = 1536
VISION_MODE_OFFSET = 3648 + 9  # RuntimeState.vision_mode
FIRE_TOGGLE_OFFSET = 3648 + 10  # RuntimeState.fire_toggle (formerly reserved padding)
RX_FORMAT = "<BB4f7fBBB"  # 49 bytes: pitch_vel at 30; color/toggle/tail at 46/47/48.
TX_FORMAT = "<BB6fB"
RX_SIZE = struct.calcsize(RX_FORMAT)
TX_SIZE = struct.calcsize(TX_FORMAT)
GIMBAL_FEEDBACK_SCHEMA = 1.0  # Gimbal PoseMeta aux[1], published with aux[0] pitch rad/s.

# ===== 可编辑配置区 =====
SIMULATOR_CONFIG = Path(__file__).resolve().parents[1] / "config.toml"  # 仿真配置迁移时修改；角度补偿在其中的 vehicle.gimbal_offset 调整，重启生效。
FEEDBACK_PERIOD_S = 0.005  # 需要调整串口反馈频率时修改；默认 200 Hz，给视觉的 10 ms 接收契约留出余量。
SERIAL_POLL_S = 0.001  # 调整串口读写轮询间隔时修改；过大会延迟实际击发确认。
# =====================


def finite_angle(value, name):
    if type(value) not in (int, float):
        raise RuntimeError(f"{name} 必须是有限数字，单位为度")
    try:
        angle = float(value)
    except OverflowError as error:
        raise RuntimeError(f"{name} 必须是有限数字，单位为度") from error
    if not math.isfinite(angle):
        raise RuntimeError(f"{name} 必须是有限数字，单位为度")
    return angle


def load_gimbal_offsets(config_path=None):
    """Read simulator trims once at launch; legacy configs default to zero."""
    path = Path(config_path) if config_path is not None else SIMULATOR_CONFIG
    try:
        with path.open("rb") as file:
            config = tomllib.load(file)
    except tomllib.TOMLDecodeError as error:
        raise RuntimeError(f"仿真配置无法解析 {path}: {error}") from error
    vehicle = config.get("vehicle", {})
    if not isinstance(vehicle, dict):
        raise RuntimeError("仿真配置 vehicle 必须是配置表")
    offsets = vehicle.get("gimbal_offset", {})
    if not isinstance(offsets, dict):
        raise RuntimeError("仿真配置 vehicle.gimbal_offset 必须是配置表")
    result = {
        key: finite_angle(offsets.get(key, 0.0), f"vehicle.gimbal_offset.{key}")
        for key in ("yaw_deg", "pitch_deg")
    }
    for key in ("buff_yaw_deg", "buff_pitch_deg"):
        if key in offsets:
            result[key] = finite_angle(offsets[key], f"vehicle.gimbal_offset.{key}")
    return result


def apply_gimbal_offsets(source_config, offsets):
    """Build a fresh runtime config so native aim and fire references share the trim.

    When buff_yaw_deg / buff_pitch_deg are provided, they specify the simulator's
    independent total trim for the buff pipeline (so buff_aimer sees
    source yaw_offset + source buff_yaw_offset + buff_yaw_deg).
    """
    if not isinstance(source_config, dict) or not isinstance(offsets, dict):
        raise RuntimeError("视觉配置和云台补偿必须是配置表")
    config = copy.deepcopy(source_config)
    for axis in ("yaw", "pitch"):
        key = f"{axis}_offset"
        base = finite_angle(source_config.get(key), f"视觉来源 {key}")
        offset = finite_angle(offsets.get(f"{axis}_deg", 0.0), f"vehicle.gimbal_offset.{axis}_deg")
        config[key] = finite_angle(base + offset, f"运行配置 {key}")
        buff_trim_key = f"buff_{axis}_deg"
        if buff_trim_key in offsets:
            buff_key = f"buff_{axis}_offset"
            buff_base = finite_angle(source_config.get(buff_key), f"视觉来源 {buff_key}")
            buff_offset = finite_angle(offsets[buff_trim_key], f"vehicle.gimbal_offset.{buff_trim_key}")
            config[buff_key] = finite_angle(buff_base + (buff_offset - offset), f"运行配置 {buff_key}")
    return config


def trace_command(row):
    # Optional one-write append; never retries or changes the published command.
    path = os.environ.get("DAEDALUS_FIRE_TRACE")
    if not path:
        return
    row["wall_ns"] = str(time.time_ns())
    try:
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            os.write(fd, (json.dumps(row, separators=(",", ":")) + "\n").encode())
        finally:
            os.close(fd)
    except OSError as error:
        print(f"[fire-trace] {error}", file=sys.stderr)


def pose(meta, channel):
    base = POSE_BASE + channel * 256
    state = meta[base]
    index = (state & 0x03) if (state & 0x80) else meta[base + 2]
    # The first existing auxiliary float is the ordinary gimbal's actual pitch rate.
    return struct.unpack_from("<Q3f4f4xQ2f", meta, base + 64 + index * 64)


def camera_calibration(meta):
    info = struct.unpack_from("<Q9dII", meta, 1728)
    camera_pose = pose(meta, 3)
    if info[10:12] != (1440, 1080) or info[1] <= 0 or camera_pose[0] == 0:
        raise RuntimeError("仿真相机标定信息尚未就绪")
    w, x, y, z = camera_pose[4:8]
    rotation = [
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
    ]
    return {
        "camera_matrix": [info[1], 0.0, info[3], 0.0, info[2], info[4], 0.0, 0.0, 1.0],
        "distort_coeffs": list(info[5:10]),
        "R_camera2gimbal": rotation,
        "t_camera2gimbal": list(camera_pose[1:4]),
        # Talos already reports gimbal orientation directly in the world frame.
        "R_gimbal2imubody": [1, 0, 0, 0, 1, 0, 0, 0, 1],
    }


class GimbalFeedback:
    def __init__(self):
        self.last_frame_seq = None
        self.last_timestamp_ns = None
        self.last_yaw = None
        self.yaw_vel = 0.0

    def update(self, frame_seq, timestamp_ns, yaw):
        if frame_seq == self.last_frame_seq:
            return self.yaw_vel
        if self.last_timestamp_ns is not None:
            dt = (timestamp_ns - self.last_timestamp_ns) * 1e-9
            if 0.0 < dt <= 0.25:
                yaw_delta = (yaw - self.last_yaw + math.pi) % (2.0 * math.pi) - math.pi
                self.yaw_vel = yaw_delta / dt
            else:
                self.yaw_vel = 0.0
        self.last_frame_seq = frame_seq
        self.last_timestamp_ns = timestamp_ns
        self.last_yaw = yaw
        return self.yaw_vel


def receive_frame(meta, gimbal_height_offset_m, feedback=None):
    gimbal = pose(meta, 0)
    if gimbal[10] != GIMBAL_FEEDBACK_SCHEMA or not math.isfinite(gimbal[9]):
        raise RuntimeError("云台反馈不含有效 pitch_vel；请同时更新并重启仿真发布端和串口桥")
    odom = pose(meta, 1)
    mode = meta[VISION_MODE_OFFSET]
    if mode > 5:
        mode = 0
    w, x, y, z = gimbal[4:8]
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw_vel = 0.0 if feedback is None else feedback.update(gimbal[0], gimbal[8], yaw)
    # The solver uses this z as the gimbal origin's world height. Keep the
    # simulator-side calibration offset explicit so it can be tuned per scene.
    return struct.pack(RX_FORMAT, 0x5A, mode, w, x, y, z,
                       yaw, yaw_vel, pitch, gimbal[9], odom[1], odom[2],
                       odom[3] + gimbal_height_offset_m,
                       1, meta[FIRE_TOGGLE_OFFSET] & 1, 0xA5)


def publish_command(meta, frame):
    head, command_mode, yaw, yaw_vel, yaw_acc, pitch, pitch_vel, pitch_acc, tail = struct.unpack(
        TX_FORMAT, frame)
    if head != 0x5A or tail != 0xA5 or command_mode > 2 or not all(map(math.isfinite,
                                                                    (yaw, pitch))):
        return
    serial_fire = command_mode == 2
    if meta[VISION_MODE_OFFSET] == 0:
        command_mode = 0
    write_index = meta[GIMBAL_CMD_BASE + 1]
    base = GIMBAL_CMD_BASE + 64 + write_index * 32
    request_id = time.time_ns()
    struct.pack_into("<QfffB11x", meta, base, request_id,
                     math.degrees(yaw), -(90.0 + math.degrees(pitch)),
                     1.0 if command_mode else -1.0, 1 if command_mode == 2 else 0)
    previous = meta[GIMBAL_CMD_BASE]
    meta[GIMBAL_CMD_BASE] = write_index | 0x80
    meta[GIMBAL_CMD_BASE + 1] = previous & 0x03
    trace_command({"event": "publish", "source": "bridge", "request_id": str(request_id),
                   "serial_fire": serial_fire, "fire": int(command_mode == 2),
                   "vision_mode": meta[VISION_MODE_OFFSET], "slot": write_index})


def run(args):
    if not math.isfinite(args.gimbal_height_offset_m):
        raise RuntimeError("云台高度补偿必须是有限数字")
    source = Path(args.source).resolve(strict=True)
    runtime = Path(args.runtime).resolve()
    vision_workdir = Path(args.vision_workdir or runtime).resolve(strict=True)
    gimbal_offsets = load_gimbal_offsets()
    source_config = yaml.safe_load((source / "configs/sentry.yaml").read_text())
    config = apply_gimbal_offsets(source_config, gimbal_offsets)
    if os.environ.get("DAEDALUS_BUFF_AIM_R_CENTER") == "1":
        config["buff_debug_aim_r_center"] = True
        print("[legacy-bridge] DAEDALUS_BUFF_AIM_R_CENTER=1 -> runtime buff_debug_aim_r_center=true", flush=True)
    buff_msg = ""
    if "buff_yaw_deg" in gimbal_offsets or "buff_pitch_deg" in gimbal_offsets:
        buff_msg = (f"; buff_offset_deg yaw={gimbal_offsets.get('buff_yaw_deg', gimbal_offsets['yaw_deg']):+g}, "
                    f"pitch={gimbal_offsets.get('buff_pitch_deg', gimbal_offsets['pitch_deg']):+g} "
                    f"(runtime buff_yaw_offset={config['buff_yaw_offset']:+g}, "
                    f"buff_pitch_offset={config['buff_pitch_offset']:+g})")
    print(f"[legacy-bridge] gimbal_offset_deg yaw={gimbal_offsets['yaw_deg']:+g}, "
          f"pitch={gimbal_offsets['pitch_deg']:+g}; "
          f"runtime yaw_offset={config['yaw_offset']:+g}, "
          f"pitch_offset={config['pitch_offset']:+g}{buff_msg}; restart to apply changes", flush=True)
    runtime.mkdir(parents=True, exist_ok=True)
    for name in ("assets", "model", "rm_vision_core-main"):
        target = runtime / name
        if not target.exists():
            shutil.copytree(source / name, target)
    fd = os.open("/tmp/talos_ipc_meta", os.O_RDWR)
    with os.fdopen(fd, "r+b", buffering=0) as file, mmap.mmap(file.fileno(), META_SIZE) as meta:
        if struct.unpack_from("<II", meta) != (0x54414C05, 2):
            raise RuntimeError("Talos 共享内存版本不匹配")
        master, slave = pty.openpty()
        slave_path = os.ttyname(slave)
        deadline = time.monotonic() + 15.0
        while True:
            try:
                config.update(camera_calibration(meta))
                break
            except RuntimeError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.05)
        config["com_port"] = slave_path
        # The default Daedalus view exposes blue armor to the red-side client.
        config["enemy_color"] = "blue"
        profiles_file = config.get("hik_timing_profiles_file")
        if isinstance(profiles_file, str) and profiles_file and not Path(profiles_file).is_absolute():
            config["hik_timing_profiles_file"] = str((source / "configs" / profiles_file).resolve())
        generated = runtime / "sentry-sim.yaml"
        generated.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
        env = os.environ.copy()
        env["LD_PRELOAD"] = args.shim + (":" + env["LD_PRELOAD"] if env.get("LD_PRELOAD") else "")
        env["IMCA_VISION_DEBUG_WINDOWS"] = "1"
        cmd = [args.vision, str(generated), *(args.vision_arg or [])]
        vision = subprocess.Popen(cmd, cwd=vision_workdir, env=env)
        os.close(slave)
        os.set_blocking(master, False)
        pending = bytearray()
        gimbal_feedback = GimbalFeedback()
        last_status = time.monotonic()
        stop_requested = False

        def request_stop(_signum, _frame):
            nonlocal stop_requested
            stop_requested = True

        previous_sigint = signal.signal(signal.SIGINT, request_stop)
        previous_sigterm = signal.signal(signal.SIGTERM, request_stop)
        print(f"[legacy-bridge] serial={slave_path}, vision_pid={vision.pid}, "
              f"gimbal_height_offset_m={args.gimbal_height_offset_m:+.3f}, "
              f"feedback_bytes={RX_SIZE}, feedback_hz={1.0 / FEEDBACK_PERIOD_S:.0f}", flush=True)
        try:
            while not stop_requested and vision.poll() is None:
                now = time.monotonic()
                if now - last_status >= FEEDBACK_PERIOD_S:
                    try:
                        os.write(master, receive_frame(meta, args.gimbal_height_offset_m,
                                                       gimbal_feedback))
                    except (BlockingIOError, OSError):
                        pass
                    last_status = now
                readable, _, _ = select.select([master], [], [], SERIAL_POLL_S)
                if readable:
                    try:
                        pending.extend(os.read(master, 4096))
                    except (BlockingIOError, OSError):
                        pass
                while pending:
                    start = pending.find(0x5A)
                    if start < 0:
                        pending.clear()
                        break
                    del pending[:start]
                    if len(pending) < TX_SIZE:
                        break
                    if pending[TX_SIZE - 1] != 0xA5:
                        del pending[0]
                        continue
                    publish_command(meta, pending[:TX_SIZE])
                    del pending[:TX_SIZE]
        finally:
            if vision.poll() is None:
                # Let the vision program leave its loop and close VideoWriter.
                vision.send_signal(signal.SIGINT)
                try:
                    vision.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    print("[legacy-bridge] vision did not exit after SIGINT; sending SIGTERM",
                          file=sys.stderr, flush=True)
                    vision.terminate()
                    try:
                        vision.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        vision.kill()
                        vision.wait()
            os.close(master)
            signal.signal(signal.SIGINT, previous_sigint)
            signal.signal(signal.SIGTERM, previous_sigterm)
        return vision.returncode


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--runtime", required=True)
    parser.add_argument("--vision-workdir", help="working directory for vision outputs")
    parser.add_argument("--vision", required=True)
    parser.add_argument("--shim", required=True)
    parser.add_argument("--gimbal-height-offset-m", type=float, default=0.0)
    parser.add_argument("--vision-arg", action="append", default=[],
                        help="extra CLI argument passed to the vision binary (repeatable)")
    args = parser.parse_args()
    try:
        sys.exit(run(args))
    except (OSError, RuntimeError, yaml.YAMLError) as error:
        print(f"[legacy-bridge] ERROR: {error}", file=sys.stderr)
        sys.exit(1)
