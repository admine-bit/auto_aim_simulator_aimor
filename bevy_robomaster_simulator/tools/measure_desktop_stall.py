#!/usr/bin/env python3
"""只读记录桌面响应和本进程唤醒晚点；直接执行，无需命令行参数。

修改下方配置区可调整采样。默认运行 10 分钟，Ctrl+C / SIGTERM 会保存结果。
两个独立线程分别执行 XNoOp+XSync 和单调时钟定时等待；X 请求阻塞时，
另一个线程仍可观察 CPU 调度。不会启动仿真、改变桌面设置、创建窗口、绑定
CPU 或采集键鼠内容，也不安装输入钩子。仅依赖 Python 标准库和系统 libX11。

XSync 往返包含 X 服务排队、传输及请求后本线程失调度；CPU 唤醒晚点包含
本进程调度、Python GIL 和计时器误差。两者都不能证明 GPU 合成、屏幕扫描
输出（scanout）停顿或用户感受。当前进程继承的 CPU 亲和性仍可能限制采样。
"""

import csv
import ctypes
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import queue
import signal
import threading
import time


# ==================== 日常可修改配置区 ====================
SAMPLE_SECONDS = 600.0  # 偶发卡顿难复现时增大；默认 10 分钟后自动保存并退出。
OUTPUT_DIRECTORY = Path("/tmp/aimor_desktop_stall")  # 需要持久保留结果时改目录；每次自动建时间戳子目录。
SAMPLE_HZ = 100.0  # 需要降低观察器开销时调小；两路分别按此频率采样。
STALL_THRESHOLD_MS = 8.0  # 希望标记更短或更长的异常时调整；这是观察阈值，不是卡顿判定。
# =========================================================


def distribution(values, threshold_ms=None):
    """使用 nearest-rank 分位数；不可用的数据保留为 null。"""
    values = sorted(values)
    if not values:
        return None

    def percentile(fraction):
        return values[max(0, math.ceil(len(values) * fraction) - 1)]

    result = {
        "count": len(values),
        "p50_ms": percentile(0.50),
        "p95_ms": percentile(0.95),
        "p99_ms": percentile(0.99),
        "max_ms": values[-1],
    }
    if threshold_ms is not None:
        result["over_threshold_count"] = sum(value > threshold_ms for value in values)
    return result


def advance_deadline(deadline_ns, now_ns, period_ns):
    """长停后跳过已错过的采样点，避免追赶循环额外占用 CPU。"""
    deadline_ns += period_ns
    if deadline_ns <= now_ns:
        deadline_ns += ((now_ns - deadline_ns) // period_ns + 1) * period_ns
    return deadline_ns


def cpu_probe(stop, records, period_ns):
    deadline_ns = time.monotonic_ns() + period_ns
    previous_ns = None
    sample = 0
    while not stop.wait(max(0.0, (deadline_ns - time.monotonic_ns()) / 1e9)):
        now_ns = time.monotonic_ns()
        wall_ns = time.time_ns()
        sample += 1
        records.put(("cpu", sample, wall_ns, now_ns, deadline_ns,
                     (now_ns - deadline_ns) / 1e6,
                     None if previous_ns is None else (now_ns - previous_ns) / 1e6))
        previous_ns = now_ns
        deadline_ns = advance_deadline(deadline_ns, time.monotonic_ns(), period_ns)


def x11_probe(stop, records, period_ns):
    display = None
    try:
        x11 = ctypes.CDLL("libX11.so.6")
        x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
        x11.XOpenDisplay.restype = ctypes.c_void_p
        x11.XNoOp.argtypes = [ctypes.c_void_p]
        x11.XSync.argtypes = [ctypes.c_void_p, ctypes.c_int]
        x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
        display = x11.XOpenDisplay(None)
        if not display:
            raise RuntimeError("无法连接 DISPLAY；X11 数据不可用，CPU 唤醒采样继续。")
        deadline_ns = time.monotonic_ns() + period_ns
        previous_ns = None
        sample = 0
        while not stop.wait(max(0.0, (deadline_ns - time.monotonic_ns()) / 1e9)):
            before_ns = time.monotonic_ns()
            wall_ns = time.time_ns()
            x11.XNoOp(display)
            x11.XSync(display, 0)
            after_ns = time.monotonic_ns()
            sample += 1
            records.put(("x11", sample, wall_ns, before_ns, deadline_ns,
                         (before_ns - deadline_ns) / 1e6,
                         None if previous_ns is None else (before_ns - previous_ns) / 1e6,
                         after_ns, (after_ns - before_ns) / 1e6))
            previous_ns = before_ns
            deadline_ns = advance_deadline(deadline_ns, time.monotonic_ns(), period_ns)
    except Exception as error:
        records.put(("error", "x11", str(error)))
    finally:
        if display:
            x11.XCloseDisplay(display)


def capture(sample_seconds=SAMPLE_SECONDS, output_directory=OUTPUT_DIRECTORY,
            sample_hz=SAMPLE_HZ, threshold_ms=STALL_THRESHOLD_MS):
    """采样入口；日常使用编辑顶部配置，函数参数仅供短时自检复用。"""
    for name, value in (("SAMPLE_SECONDS", sample_seconds), ("SAMPLE_HZ", sample_hz),
                        ("STALL_THRESHOLD_MS", threshold_ms)):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} 必须是大于 0 的有限数值")
    period_ns = round(1e9 / sample_hz)
    if period_ns < 1:
        raise ValueError("SAMPLE_HZ 过高")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    output = Path(output_directory) / f"{stamp}_pid{os.getpid()}"
    output.mkdir(parents=True, exist_ok=False)
    stop = threading.Event()
    records = queue.SimpleQueue()
    errors = []
    reason = "duration_reached"
    previous_handlers = {}

    def handle_signal(signum, _frame):
        nonlocal reason
        reason = signal.Signals(signum).name
        stop.set()

    for signum in (signal.SIGINT, signal.SIGTERM):
        previous_handlers[signum] = signal.signal(signum, handle_signal)
    samples = {"cpu_wake": [], "cpu_interval": [], "x11_rtt": [],
               "x11_wake": [], "x11_interval": []}
    start_ns = time.monotonic_ns()
    start_wall_ns = time.time_ns()
    workers = [
        threading.Thread(target=cpu_probe, args=(stop, records, period_ns),
                         name="cpu-wakeup-probe", daemon=True),
        threading.Thread(target=x11_probe, args=(stop, records, period_ns),
                         name="x11-roundtrip-probe", daemon=True),
    ]
    print(f"只读采样 {sample_seconds:g} 秒，每路 {sample_hz:g} Hz；结果：{output}", flush=True)
    print("超过阈值仅表示观察异常；不能证明屏幕呈现停顿。Ctrl+C 可提前保存。", flush=True)
    with (output / "cpu_wakeup.csv").open("w", newline="", encoding="utf-8") as cpu_file, \
         (output / "x11_roundtrip.csv").open("w", newline="", encoding="utf-8") as x11_file, \
         (output / "events.csv").open("w", newline="", encoding="utf-8") as event_file:
        cpu_csv, x11_csv, event_csv = (csv.writer(f) for f in (cpu_file, x11_file, event_file))
        common = ["sample", "unix_ns", "monotonic_ns", "scheduled_monotonic_ns",
                  "wake_late_ms", "sample_interval_ms"]
        cpu_csv.writerow(common + ["over_threshold"])
        x11_csv.writerow(common + ["end_monotonic_ns", "xsync_rtt_ms", "over_threshold"])
        event_csv.writerow(["stream", "metric", "sample", "unix_ns", "monotonic_ns", "value_ms"])

        def drain_records():
            while True:
                try:
                    record = records.get_nowait()
                except queue.Empty:
                    return
                kind = record[0]
                if kind == "error":
                    errors.append({"stream": record[1], "error": record[2]})
                    print(record[2], flush=True)
                    continue
                _, sample, wall_ns, mono_ns, _deadline, wake_ms, interval_ms, *extra = record
                if kind == "cpu":
                    samples["cpu_wake"].append(wake_ms)
                    if interval_ms is not None:
                        samples["cpu_interval"].append(interval_ms)
                    over = wake_ms > threshold_ms
                    cpu_csv.writerow(list(record[1:]) + [int(over)])
                    metric, value = "wake_late_ms", wake_ms
                else:
                    _end_ns, rtt_ms = extra
                    samples["x11_wake"].append(wake_ms)
                    samples["x11_rtt"].append(rtt_ms)
                    if interval_ms is not None:
                        samples["x11_interval"].append(interval_ms)
                    over = rtt_ms > threshold_ms
                    x11_csv.writerow(list(record[1:]) + [int(over)])
                    metric, value = "xsync_rtt_ms", rtt_ms
                    if wake_ms > threshold_ms:
                        event_csv.writerow([kind, "wake_late_ms", sample, wall_ns, mono_ns, wake_ms])
                if over:
                    event_csv.writerow([kind, metric, sample, wall_ns, mono_ns, value])

        try:
            for worker in workers:
                worker.start()
            next_flush = time.monotonic() + 1.0
            while not stop.is_set():
                drain_records()
                if time.monotonic_ns() - start_ns >= sample_seconds * 1e9:
                    stop.set()
                    break
                if time.monotonic() >= next_flush:
                    for file in (cpu_file, x11_file, event_file):
                        file.flush()
                    next_flush = time.monotonic() + 1.0
                stop.wait(min(0.1, max(0.0, sample_seconds - (time.monotonic_ns() - start_ns) / 1e9)))
        finally:
            stop.set()
            for worker in workers:
                if worker.ident is not None:
                    worker.join(timeout=1.0)
            drain_records()
            unfinished = [worker.name for worker in workers if worker.is_alive()]
            if unfinished:
                errors.append({"stream": "shutdown", "error":
                               f"未完成的探针调用：{unfinished}；已保存完成样本，未将未返回请求记为零。"})
            summary = {
                "start_unix_ns": start_wall_ns,
                "end_unix_ns": time.time_ns(),
                "start_monotonic_ns": start_ns,
                "end_monotonic_ns": time.monotonic_ns(),
                "elapsed_seconds": (time.monotonic_ns() - start_ns) / 1e9,
                "stop_reason": reason,
                "configured_seconds": sample_seconds,
                "sample_hz_per_stream": sample_hz,
                "threshold_ms": threshold_ms,
                "output_directory": str(output),
                "cpu_affinity_inherited": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                "cpu_wakeup_lateness": distribution(samples["cpu_wake"], threshold_ms),
                "x11_roundtrip": distribution(samples["x11_rtt"], threshold_ms),
                "x11_probe_wakeup_lateness": distribution(samples["x11_wake"], threshold_ms),
                "cpu_sample_interval": distribution(samples["cpu_interval"]),
                "x11_sample_interval": distribution(samples["x11_interval"]),
                "unfinished_threads": unfinished,
                "errors": errors,
                "limitations": [
                    "XSync往返包括服务排队、传输及请求后探针线程失调度，不能单独归因为X服务器。",
                    "CPU探针不绑核；继承启动进程亲和性，唤醒误差含调度、计时器和Python GIL影响。",
                    "两路线程共享进程和GIL；ctypes调用释放GIL，但仍不是独立硬件测量。",
                    "两路均不测GPU合成、scanout或用户感受；无异常不能证明视觉卡顿消失。",
                    "sample_interval是观察间隔，正常值约1000/SAMPLE_HZ，不按长停阈值计数。",
                    "超阈值事件只按CPU唤醒晚点、X往返以及X线程唤醒晚点登记。",
                    "不采集键鼠内容、不安装输入钩子、不更改桌面、窗口或仿真。",
                ],
            }
            (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            for signum, handler in previous_handlers.items():
                signal.signal(signum, handler)
    print(f"采样结束（{reason}），已保存：{output / 'summary.json'}", flush=True)
    return summary


if __name__ == "__main__":
    capture()
