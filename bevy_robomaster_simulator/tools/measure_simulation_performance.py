#!/usr/bin/env python3
"""只读采样正在运行的仿真与视觉；直接执行本脚本，无需命令行参数。

需要调整时编辑下方配置区。不会启动或停止进程，不消费 Talos triple buffer，
不改窗口、视觉配置或源码。UDP 9870 被其他观察器占用时只降级采集仿真数据。
图像只观察元数据，不复制像素。到达间隔受轮询精度及本脚本调度影响。
"""

import errno
import json
import math
import os
from pathlib import Path
import re
import select
import socket
import statistics
import struct
import sys
import time


# ==================== 日常可修改配置区 ====================
SAMPLE_SECONDS = 30.0  # 需要更长稳态或复现偶发卡顿时增大采样秒数。
OUTPUT_DIRECTORY = Path("/tmp/aimor_simulation_performance")  # 需要持久保存结果时改为目标目录。
OUTPUT_STEM = "performance"  # 需要区分方案时修改文件名前缀；自动追加时间避免覆盖。
META_PATH = Path("/tmp/talos_ipc_meta")  # Talos 元数据位置改变时调整，不读取图像像素池。
VISION_SOURCE_DIR = Path("/home/ad/code_game/imca_vision_26aim")  # 默认启动器 SOURCE_DIR 改变时同步调整。
ENABLE_VISION_UDP = True  # 已有其他 UDP 观察器时可关闭；视觉 FPS 将明确标为不可测。
UDP_HOST = "127.0.0.1"  # 视觉 Plotter 发送目的地址改变时调整监听地址。
UDP_PORT = 9870  # 视觉 Plotter 发送端口改变时调整；不会复用或抢占已占用端口。
POLL_INTERVAL_SECONDS = 0.002  # 需要更细到达间隔时调小；过小会增加观察器 CPU 开销。
CLOCK_STEP_SUSPICION_MS = 100.0  # 源时间与单调到达间隔偏差超过此值时记录校时嫌疑，不直接判断为卡顿。
SAVE_RAW_SAMPLES = True  # 不需要逐帧复核、希望减少结果文件大小时关闭。
# =========================================================

# Talos v2 固定 ABI；与 crates/talos-ipc/src/layout.rs 一致，不作为调优参数。
META_SIZE = 3712
MAGIC_VERSION = (0x54414C05, 2)
IMAGE_OFFSET = 64
IMAGE_SLOTS_OFFSET = 128
IMAGE_SLOT_SIZE = 32
GROUND_TRUTH_OFFSET = 1984
JUST_FLOAT_TAIL = b"\x00\x00\x80\x7f"


def distribution(values):
    """Nearest-rank percentiles; empty/unavailable data stays null, never zero."""
    values = sorted(value for value in values if math.isfinite(value))
    if not values:
        return None

    def percentile(fraction):
        return values[max(0, math.ceil(len(values) * fraction) - 1)]

    return {
        "n": len(values), "mean": statistics.fmean(values),
        "p50": percentile(0.50), "p95": percentile(0.95),
        "p99": percentile(0.99), "max": values[-1],
        "over20": sum(value > 20.0 for value in values),
        "over33": sum(value > 33.0 for value in values),
        "over50": sum(value > 50.0 for value in values),
    }


def vofa_channel_names(source_dir):
    path = source_dir / "src/auto_buff_debug_mpc.cpp"
    source = path.read_text(encoding="utf-8")
    match = re.search(r"kVofaChannels\s*\[\s*\]\s*=\s*\{(.*?)\}\s*;", source, re.S)
    if not match:
        raise ValueError(f"{path} 中未找到 kVofaChannels[]")
    # Tokenize strings and comments together so quotes in C++ comments are ignored.
    tokens = re.finditer(r'("(?:[^"\\]|\\.)*")|//[^\n]*|/\*.*?\*/', match[1], re.S)
    names = [json.loads(token[1]) for token in tokens if token[1]]
    if not names or len(set(names)) != len(names):
        raise ValueError(f"{path} 的 VOFA 通道为空或存在重名")
    return names


def decode_vision_packet(packet, channels):
    """Return (format, metrics); reject mismatched binary channel counts."""
    if packet.endswith(JUST_FLOAT_TAIL) and len(packet) > 4 and len(packet) % 4 == 0:
        values = struct.unpack(f"<{(len(packet) - 4) // 4}f", packet[:-4])
        if not channels:
            return "justfloat_unmapped", {}
        if len(values) != len(channels):
            raise ValueError(f"VOFA 通道数不匹配：收到 {len(values)}，源码声明 {len(channels)}")
        return "justfloat", dict(zip(channels, values))
    data = json.loads(packet)
    if isinstance(data, dict):
        return "json", data
    if isinstance(data, list) and channels and len(data) == len(channels):
        return "json_array", dict(zip(channels, data))
    raise ValueError("UDP 数据不是 JSON 对象或匹配源码的 VOFA 数组")


class MetaObserver:
    def __init__(self, path):
        self.path = path
        self.fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
        try:
            info = os.fstat(self.fd)
            if info.st_size != META_SIZE:
                raise ValueError(f"Talos v2 元数据应为 {META_SIZE} 字节，实际 {info.st_size}")
            self.identity = (info.st_dev, info.st_ino)
            self.created_ns = None
            self.heartbeat_age_ms = None
            self.unstable_image_reads = 0
            self.unstable_truth_reads = 0
            self._header(os.pread(self.fd, 256, 0))
        except Exception:
            os.close(self.fd)
            raise

    def _header(self, data):
        if len(data) != 256 or struct.unpack_from("<II", data) != MAGIC_VERSION:
            raise ValueError("Talos 元数据不完整或不是受支持的 v2 ABI")
        self.created_ns, heartbeat_ns = struct.unpack_from("<QQ", data, 8)
        self.heartbeat_age_ms = (time.time_ns() - heartbeat_ns) / 1e6 if heartbeat_ns else None

    def read(self):
        # pread avoids SIGBUS if a different process truncates/recreates the backing file.
        first = os.pread(self.fd, 256, 0)
        second = os.pread(self.fd, 256, 0)
        self._header(second)
        image = None
        if len(first) == 256 and first[IMAGE_OFFSET:] == second[IMAGE_OFFSET:]:
            state, write_index, read_index = second[IMAGE_OFFSET:IMAGE_OFFSET + 3]
            ready_index = state & 0x03
            # Only inspect committed ready/read slots. Scanning the maximum of ALL three slots
            # can count the producer's half-written, not-yet-published slot as a new image.
            # Requiring a full permutation also rejects transient index handoffs.
            if {ready_index, write_index, read_index} == {0, 1, 2}:
                candidates = []
                for index in (ready_index, read_index):
                    slot = struct.unpack_from("<QQIIBB", second, IMAGE_SLOTS_OFFSET + index * IMAGE_SLOT_SIZE)
                    seq, stamp, width, height, buffer_id, pixel_format = slot
                    if stamp > 0 and width > 0 and height > 0 and buffer_id < 3 and pixel_format == 0:
                        candidates.append((seq, stamp))
                image = max(candidates, default=None)
            else:
                self.unstable_image_reads += 1
        else:
            self.unstable_image_reads += 1
        first_truth = os.pread(self.fd, 24, GROUND_TRUTH_OFFSET)
        second_truth = os.pread(self.fd, 24, GROUND_TRUTH_OFFSET)
        truth = None
        if first_truth == second_truth and len(second_truth) == 24:
            seq, stamp = struct.unpack_from("<QQ", second_truth)
            if stamp > 0:
                truth = (seq, stamp)
        else:
            self.unstable_truth_reads += 1
        return truth, image, self.created_ns

    def close(self):
        os.close(self.fd)


def append_frame(samples, frame, arrival, generation):
    if frame is None:
        return
    seq, stamp = frame
    if samples and samples[-1]["generation"] == generation:
        last = samples[-1]
        # Deduplicate sequence numbers only. SystemTime can jump forward OR backward during
        # clock correction; keep those source timestamps so the discrepancy remains visible.
        if seq <= last["seq"]:
            return
    samples.append({"arrival_s": arrival, "seq": seq, "timestamp_ns": stamp, "generation": generation})


def summarize_frames(samples):
    pairs = [(a, b) for a, b in zip(samples, samples[1:]) if a["generation"] == b["generation"]]
    source = [(b["timestamp_ns"] - a["timestamp_ns"]) / 1e6 for a, b in pairs]
    arrival = [(b["arrival_s"] - a["arrival_s"]) * 1000 for a, b in pairs]
    suspicions = [
        {"from_seq": a["seq"], "to_seq": b["seq"], "generation": b["generation"],
         "arrival_s": b["arrival_s"], "source_interval_ms": source_ms,
         "arrival_interval_ms": arrival_ms, "difference_ms": source_ms - arrival_ms}
        for (a, b), source_ms, arrival_ms in zip(pairs, source, arrival)
        if abs(source_ms - arrival_ms) > CLOCK_STEP_SUSPICION_MS
    ]
    return {
        "status": "ok" if pairs else "insufficient_fresh_frames",
        "frames_observed": len(samples),
        "observed_fps": len(arrival) * 1000 / sum(arrival) if arrival and sum(arrival) > 0 else None,
        "source_fps": len(source) * 1000 / sum(source) if source and sum(source) > 0 else None,
        "sequence_gaps": sum(max(0, b["seq"] - a["seq"] - 1) for a, b in pairs),
        "source_interval_ms": distribution(source), "arrival_interval_ms": distribution(arrival),
        "nonpositive_source_intervals": sum(value <= 0 for value in source),
        "clock_step_suspicions": suspicions,
    }


def proc_stat(path):
    fields = (path / "stat").read_text().rsplit(") ", 1)[1].split()
    return {
        "cpu_ticks": int(fields[11]) + int(fields[12]), "start_ticks": int(fields[19]),
        "rss_bytes": int(fields[21]) * os.sysconf("SC_PAGE_SIZE"),
        "nice": int(fields[16]), "thread_count": int(fields[17]),
        "affinity": sorted(os.sched_getaffinity(int(path.name))),
    }


def process_snapshot():
    result = {}
    for path in Path("/proc").glob("[0-9]*"):
        try:
            comm = (path / "comm").read_text().strip()
            if comm != "daedalus" and not comm.startswith("auto_buff_debug"):
                continue
            entry = {"pid": int(path.name), "name": comm, **proc_stat(path), "threads": {}}
            try:
                entry["executable"] = os.readlink(path / "exe")
                entry["cmdline"] = (path / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
            except OSError:
                pass
            for task in (path / "task").glob("[0-9]*"):
                try:
                    entry["threads"][task.name] = {"name": (task / "comm").read_text().strip(), **proc_stat(task)}
                except (OSError, ValueError, IndexError):
                    continue
            result[path.name] = entry
        except (OSError, ValueError, IndexError):
            continue
    return result


def process_deltas(before, after, duration):
    def with_cpu(previous, current):
        current = dict(current)
        current["cpu_pct"] = None
        if previous and current["start_ticks"] == previous["start_ticks"]:
            current["cpu_pct"] = (current["cpu_ticks"] - previous["cpu_ticks"]) / os.sysconf("SC_CLK_TCK") / duration * 100
        return current

    result = {}
    for pid, current in after.items():
        previous = before.get(pid)
        entry = with_cpu(previous, current)
        previous_threads = previous.get("threads", {}) if previous else {}
        entry["threads"] = {tid: with_cpu(previous_threads.get(tid), thread) for tid, thread in current["threads"].items()}
        result[pid] = entry
    return result


def json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def main():
    if any(not math.isfinite(value) or value <= 0 for value in
           (SAMPLE_SECONDS, POLL_INTERVAL_SECONDS, CLOCK_STEP_SUSPICION_MS)):
        raise ValueError("配置区的采样时长、轮询间隔和校时嫌疑阈值必须为有限正数")
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S") + f"-{time.time_ns() % 1_000_000_000:09d}"
    output_base = OUTPUT_DIRECTORY / f"{OUTPUT_STEM}-{stamp}"
    warnings, channels = [], []
    try:
        channels = vofa_channel_names(VISION_SOURCE_DIR)
    except (OSError, ValueError) as error:
        warnings.append(f"VOFA 通道映射不可用：{error}；二进制仍可计数，指标名不可用")
    observer = None
    try:
        observer = MetaObserver(META_PATH)
    except (OSError, ValueError) as error:
        warnings.append(f"Talos 采样不可用：{error}")
    sock, udp_status = None, "disabled"
    if ENABLE_VISION_UDP:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            # Deliberately omit SO_REUSEADDR/SO_REUSEPORT: never steal another observer's data.
            sock.bind((UDP_HOST, UDP_PORT))
            sock.setblocking(False)
            udp_status = "listening"
        except OSError as error:
            udp_status = "port_in_use" if error.errno == errno.EADDRINUSE else "bind_failed"
            warnings.append(f"视觉 UDP 采样不可用：{UDP_HOST}:{UDP_PORT} {error}；视觉 FPS 为 null，继续采集仿真")
            sock.close()
            sock = None
    for warning in warnings:
        print(f"[performance] {warning}", file=sys.stderr, flush=True)
    print(f"[performance] 只读采样 {SAMPLE_SECONDS:g} 秒；结果：{output_base}-summary.json", flush=True)
    truth, images, plots, lateness = [], [], [], []
    packet_formats, invalid_packets, first_packet_error = {}, 0, None
    before = process_snapshot()
    start = time.monotonic()
    deadline, next_poll = start + SAMPLE_SECONDS, start
    interrupted = False
    try:
        while time.monotonic() < deadline:
            now = time.monotonic()
            if now >= next_poll:
                lateness.append(max(0.0, (now - next_poll) * 1000))
                if observer:
                    try:
                        gt, image, generation = observer.read()
                        append_frame(truth, gt, now - start, generation)
                        append_frame(images, image, now - start, generation)
                    except (OSError, ValueError) as error:
                        warnings.append(f"Talos 读取中断：{error}")
                        observer.close()
                        observer = None
                next_poll = now + POLL_INTERVAL_SECONDS
            timeout = max(0.0, min(deadline, next_poll) - time.monotonic())
            if sock is None:
                time.sleep(timeout)
                continue
            if not select.select([sock], [], [], timeout)[0]:
                continue
            # Bound draining so unrelated UDP traffic cannot starve the Talos observer.
            for _ in range(256):
                try:
                    packet = sock.recv(65535)
                except BlockingIOError:
                    break
                arrival = time.monotonic() - start
                try:
                    packet_format, metrics = decode_vision_packet(packet, channels)
                    packet_formats[packet_format] = packet_formats.get(packet_format, 0) + 1
                    plots.append({"arrival_s": arrival, "metrics": metrics})
                except (ValueError, UnicodeDecodeError, struct.error) as error:
                    invalid_packets += 1
                    if first_packet_error is None:
                        first_packet_error = str(error)
    except KeyboardInterrupt:
        interrupted = True
        warnings.append("用户中断采样，已保存当前实际样本")
    finally:
        finish = time.monotonic()
        after = process_snapshot()
        if sock:
            sock.close()
    duration = finish - start
    meta_status = {"status": "unavailable" if observer is None else "observed"}
    if observer:
        meta_status.update({"heartbeat_age_ms": observer.heartbeat_age_ms,
                            "unstable_image_reads": observer.unstable_image_reads,
                            "unstable_truth_reads": observer.unstable_truth_reads})
        try:
            info = META_PATH.stat()
            if (info.st_dev, info.st_ino) != observer.identity:
                warnings.append("Talos 元数据文件在采样中被替换；当前结果仅覆盖原实例")
        except OSError as error:
            warnings.append(f"采样结束时无法检查 Talos 文件：{error}")
        if observer.heartbeat_age_ms is None or observer.heartbeat_age_ms > 3000:
            warnings.append("Talos 心跳已过期或未初始化；没有足够新帧时 FPS 为 null")
        observer.close()
    if udp_status == "listening":
        udp_status = "ok" if plots else "no_valid_datagrams"
        if not plots:
            warnings.append("未收到有效视觉 UDP 数据；视觉 FPS 为 null，不推断视觉停转")
    if invalid_packets:
        warnings.append(f"忽略 {invalid_packets} 个无法解码的 UDP 数据报；首个错误：{first_packet_error}")
    truth_stats, image_stats = summarize_frames(truth), summarize_frames(images)
    clock_step_suspicions = [dict(item, stream=name)
                            for name, stats in (("truth", truth_stats), ("images", image_stats))
                            for item in stats["clock_step_suspicions"]]
    if clock_step_suspicions:
        warnings.append(f"有 {len(clock_step_suspicions)} 处源时间/单调到达间隔偏差超过 {CLOCK_STEP_SUSPICION_MS:g} ms；"
                        "已保留原始间隔并记录 clock_step_suspicions，不能据此直接判断卡顿")
    vision_intervals = [(b["arrival_s"] - a["arrival_s"]) * 1000 for a, b in zip(plots, plots[1:])]
    metric_names = sorted({key for sample in plots for key in sample["metrics"] if key.endswith("_ms")})
    vision_metrics = {name: distribution([value for sample in plots
                                        if isinstance((value := sample["metrics"].get(name)), (int, float))])
                      for name in metric_names}
    summary = {
        "sample_started_local": stamp, "duration_s": duration, "interrupted": interrupted,
        "configuration": {"sample_seconds": SAMPLE_SECONDS, "poll_interval_seconds": POLL_INTERVAL_SECONDS,
                          "clock_step_suspicion_ms": CLOCK_STEP_SUSPICION_MS,
                          "meta_path": str(META_PATH), "vision_source_dir": str(VISION_SOURCE_DIR),
                          "udp_address": [UDP_HOST, UDP_PORT], "observer_pid": os.getpid()},
        "truth_fps": truth_stats["observed_fps"], "image_fps": image_stats["observed_fps"],
        "vision_fps": len(plots) / duration if plots and duration > 0 else None,
        "truth": truth_stats, "images": image_stats, "meta": meta_status,
        "clock_step_suspicions": clock_step_suspicions,
        "vision": {"status": udp_status, "frames_observed": len(plots), "packet_formats": packet_formats,
                   "invalid_packets": invalid_packets, "first_packet_error": first_packet_error,
                   "arrival_interval_ms": distribution(vision_intervals), "metrics": vision_metrics,
                   "vofa_channels": channels},
        "wakeup_lateness_ms": distribution(lateness),
        "processes": process_deltas(before, after, duration), "warnings": warnings,
        "measurement_limits": ["只读双采样是尽力一致性诊断，不能替代消费者原子获取 API",
                               "到达间隔受轮询精度和观察器调度影响；源间隔来自仿真时间戳",
                               "源 SystemTime 时间戳可能校时跳变；原始源统计保留跳变，source_fps 也会受影响",
                               "sequence_gaps 是观察到的序号跳跃，不能直接等同丢图；图像可按消费速度跳过源帧",
                               "视觉 UDP 仅统计收到的遥测帧，不能证明检测有效性或源到控制延迟",
                               "CPU 百分比以一个逻辑 CPU 为 100%；新出现或无法读取的进程/线程为 null"],
    }
    summary_path = Path(f"{output_base}-summary.json")
    summary_path.write_text(json.dumps(json_safe(summary), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if SAVE_RAW_SAMPLES:
        samples_path = Path(f"{output_base}-samples.json")
        samples_path.write_text(json.dumps(json_safe({"truth": truth, "images": images, "vision": plots}),
                                           ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
        print(f"[performance] 原始样本：{samples_path}")
    print(json.dumps({"summary": str(summary_path), "duration_s": duration,
                      "truth_fps": summary["truth_fps"], "image_fps": summary["image_fps"],
                      "vision_fps": summary["vision_fps"], "vision_status": udp_status,
                      "warnings": warnings}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError) as error:
        print(f"[performance] 无法完成采样：{error}", file=sys.stderr)
        sys.exit(1)
