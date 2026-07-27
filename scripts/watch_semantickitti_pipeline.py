#!/usr/bin/env python3
import argparse
import csv
from datetime import datetime
import json
import mmap
import os
from pathlib import Path
import re
import shutil
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs" / "semantickitti"
STATUS_PATH = OUTPUT_DIR / "progress.json"
TRAINING_VARIANTS = ("supervised", "unsupervised")
FATAL_PATTERNS = (
    b"Traceback",
    b"CUDA out of memory",
    b"RuntimeError",
    b"loss=nan",
    b"Loss is nan",
    b"Loss is inf",
    b"No space left on device",
    b"FileNotFoundError",
    b"DataLoader worker (pid(s)",
    b"Segmentation fault",
    b"Bus error",
    b"illegal memory access",
    b"CUDNN_STATUS",
    b"KeyboardInterrupt",
)
MIN_FREE_DISK_BYTES = 100 * 1024**3
EXPECTED_VALIDATION_FRAMES = 4071
EVALUATION_COVERAGE_KEYS = (
    "scene_size/number_of_points_validation_step",
    "validation/full_mIoU_sweep_0_step",
    "validation/quantized_mIoU_step",
)
EVALUATION_SUMMARY_KEYS = tuple(
    f"validation/Interactive_metrics/IoU_{index}" for index in range(1, 11)
) + (
    "validation/Interactive_metrics/NoC_50_scene",
    "validation/Interactive_metrics/NoC_65_scene",
    "validation/Interactive_metrics/NoC_80_scene",
    "validation/Interactive_metrics/NoC_85_scene",
    "validation/Interactive_metrics/NoC_90_Scene",
)


def command_output(command):
    completed = subprocess.run(
        command,
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return {
        "returncode": completed.returncode,
        "stdout": completed.stdout.strip(),
        "stderr": completed.stderr.strip(),
    }


def tmux_sessions():
    result = command_output(["tmux", "list-sessions", "-F", "#{session_name}"])
    if result["returncode"] != 0:
        return [], result["stderr"]
    return sorted(line for line in result["stdout"].splitlines() if line), None


def gpu_status():
    result = command_output(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu",
            "--format=csv,noheader,nounits",
        ]
    )
    if result["returncode"] != 0:
        return [], result["stderr"]
    devices = []
    for line in result["stdout"].splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 6:
            continue
        devices.append(
            {
                "index": int(fields[0]),
                "name": fields[1],
                "memory_used_mib": int(fields[2]),
                "memory_total_mib": int(fields[3]),
                "utilization_percent": int(fields[4]),
                "temperature_c": int(fields[5]),
            }
        )
    return devices, None


def count_fatal_patterns(path):
    counts = {pattern.decode("ascii"): 0 for pattern in FATAL_PATTERNS}
    if not path.is_file() or path.stat().st_size == 0:
        return counts
    with path.open("rb") as handle:
        with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as content:
            for pattern in FATAL_PATTERNS:
                count = 0
                offset = 0
                while True:
                    match = content.find(pattern, offset)
                    if match < 0:
                        break
                    count += 1
                    offset = match + len(pattern)
                counts[pattern.decode("ascii")] = count
    return counts


def latest_progress(path):
    if not path.is_file() or path.stat().st_size == 0:
        return None
    with path.open("rb") as handle:
        handle.seek(max(0, path.stat().st_size - 65536))
        tail = handle.read().decode("utf-8", errors="replace").replace("\r", "\n")
    pattern = re.compile(r"Epoch\s+(\d+):\s+(\d+)%.*?\|\s*(\d+)/19130")
    for line in reversed(tail.splitlines()):
        match = pattern.search(line)
        if match:
            return {
                "epoch": int(match.group(1)),
                "percent": int(match.group(2)),
                "step_in_epoch": int(match.group(3)),
                "steps_per_epoch": 19130,
            }
    return None


def checkpoint_status(variant):
    directory = ROOT / "saved" / f"SemanticKITTI-{variant}-multi-full-run"
    checkpoints = []
    for path in directory.glob("*.ckpt"):
        checkpoints.append(
            {
                "name": path.name,
                "bytes": path.stat().st_size,
                "modified_at": datetime.fromtimestamp(path.stat().st_mtime).astimezone().isoformat(),
            }
        )
    return sorted(checkpoints, key=lambda item: item["name"])


def training_status(variant, sessions, now):
    log_path = OUTPUT_DIR / f"{variant}_train.log"
    stat = log_path.stat() if log_path.is_file() else None
    session = "sk_gpu0_pipeline" if variant == "supervised" else "sk_unsup"
    stale_seconds = None if stat is None else max(0.0, now - stat.st_mtime)
    fatal_counts = count_fatal_patterns(log_path)
    fatal_total = sum(fatal_counts.values())
    is_running = session in sessions
    final_checkpoint = (
        ROOT
        / "saved"
        / f"SemanticKITTI-{variant}-multi-full-run"
        / "epoch=29.ckpt"
    )
    training_complete = final_checkpoint.is_file() and final_checkpoint.stat().st_size > 0
    unhealthy_reasons = []
    if is_running and not training_complete and (stale_seconds is None or stale_seconds > 900):
        unhealthy_reasons.append("training_log_stale")
    if not is_running and not training_complete:
        unhealthy_reasons.append("training_session_missing_before_final_checkpoint")
    if fatal_total:
        unhealthy_reasons.append("fatal_pattern_detected")
    return {
        "session": session,
        "session_running": is_running,
        "training_complete": training_complete,
        "log_path": str(log_path.relative_to(ROOT)),
        "log_bytes": 0 if stat is None else stat.st_size,
        "log_modified_at": (
            None if stat is None else datetime.fromtimestamp(stat.st_mtime).astimezone().isoformat()
        ),
        "log_stale_seconds": stale_seconds,
        "progress": latest_progress(log_path),
        "fatal_pattern_counts": fatal_counts,
        "checkpoints": checkpoint_status(variant),
        "healthy": not unhealthy_reasons,
        "unhealthy_reasons": unhealthy_reasons,
    }


def inspect_evaluation_metrics(path):
    coverage = {key: 0 for key in EVALUATION_COVERAGE_KEYS}
    summary_keys = set()
    try:
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                for key in EVALUATION_COVERAGE_KEYS:
                    if row.get(key) not in (None, ""):
                        coverage[key] += 1
                for key in EVALUATION_SUMMARY_KEYS:
                    if row.get(key) not in (None, ""):
                        summary_keys.add(key)
    except (OSError, csv.Error):
        return {
            "path": str(path.relative_to(ROOT)),
            "processed_frames": 0,
            "coverage": coverage,
            "summary_metric_count": 0,
            "complete": False,
        }
    return {
        "path": str(path.relative_to(ROOT)),
        "processed_frames": min(coverage.values()),
        "coverage": coverage,
        "summary_metric_count": len(summary_keys),
        "complete": all(
            count == EXPECTED_VALIDATION_FRAMES for count in coverage.values()
        )
        and len(summary_keys) == len(EVALUATION_SUMMARY_KEYS),
    }


def evaluation_status():
    completed = []
    progress = {}
    for variant in TRAINING_VARIANTS:
        for mode in ("click", "line", "box", "text", "unified"):
            matches = sorted(
                (ROOT / "saved").glob(f"*-SemanticKITTI-{variant}-{mode}-eval")
            )
            metrics = sorted(
                path
                for directory in matches
                for path in directory.glob("csv/version_*/metrics.csv")
                if path.stat().st_size > 0
            )
            if not metrics:
                continue
            inspections = [inspect_evaluation_metrics(path) for path in metrics]
            best = max(
                inspections,
                key=lambda item: (item["complete"], item["processed_frames"]),
            )
            name = f"{variant}-{mode}"
            progress[name] = best
            if best["complete"]:
                completed.append(name)
    completion_path = (
        ROOT
        / "results"
        / "semantickitti_multi_interaction"
        / "completion_audit.json"
    )
    completion_status = None
    if completion_path.is_file() and completion_path.stat().st_size > 0:
        try:
            completion_status = json.loads(
                completion_path.read_text(encoding="utf-8")
            ).get("status")
        except (OSError, json.JSONDecodeError):
            completion_status = "invalid"
    return {
        "trained_model_evaluations_with_metrics": completed,
        "trained_model_evaluation_progress": progress,
        "completed_count": len(completed),
        "expected_count": 10,
        "completion_audit_status": completion_status,
        "final_results_present": completion_status == "passed",
    }


def collect_snapshot():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    now = time.time()
    sessions, tmux_error = tmux_sessions()
    devices, gpu_error = gpu_status()
    disk_usage = shutil.disk_usage(ROOT)
    disk = {
        "total_bytes": disk_usage.total,
        "used_bytes": disk_usage.used,
        "free_bytes": disk_usage.free,
        "used_percent": 100.0 * disk_usage.used / disk_usage.total,
        "minimum_free_bytes": MIN_FREE_DISK_BYTES,
    }
    training = {
        variant: training_status(variant, sessions, now)
        for variant in TRAINING_VARIANTS
    }
    evaluation = evaluation_status()
    active_pipeline_sessions = sorted(
        session
        for session in ("sk_gpu0_pipeline", "sk_gpu1_pipeline", "sk_unsup")
        if session in sessions
    )
    unhealthy_reasons = [
        f"{variant}:{reason}"
        for variant, status in training.items()
        for reason in status["unhealthy_reasons"]
    ]
    if tmux_error:
        unhealthy_reasons.append("tmux_status_unavailable")
    if gpu_error:
        unhealthy_reasons.append("gpu_status_unavailable")
    if disk_usage.free < MIN_FREE_DISK_BYTES:
        unhealthy_reasons.append("disk_space_below_100_gib")
    return {
        "collected_at": datetime.now().astimezone().isoformat(),
        "healthy": not unhealthy_reasons,
        "unhealthy_reasons": unhealthy_reasons,
        "tmux_sessions": sessions,
        "active_pipeline_sessions": active_pipeline_sessions,
        "tmux_error": tmux_error,
        "gpus": devices,
        "gpu_error": gpu_error,
        "disk": disk,
        "training": training,
        "evaluation": evaluation,
    }


def write_snapshot(snapshot):
    temporary_path = STATUS_PATH.with_suffix(".json.tmp")
    temporary_path.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary_path, STATUS_PATH)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=int, default=300)
    args = parser.parse_args()
    while True:
        snapshot = collect_snapshot()
        write_snapshot(snapshot)
        print(
            json.dumps(
                {
                    "collected_at": snapshot["collected_at"],
                    "healthy": snapshot["healthy"],
                    "unhealthy_reasons": snapshot["unhealthy_reasons"],
                    "training_progress": {
                        variant: status["progress"]
                        for variant, status in snapshot["training"].items()
                    },
                    "completed_evaluations": snapshot["evaluation"]["completed_count"],
                }
            ),
            flush=True,
        )
        final_and_idle = (
            snapshot["evaluation"]["final_results_present"]
            and not snapshot["active_pipeline_sessions"]
        )
        if not args.watch or final_and_idle:
            break
        time.sleep(max(30, args.interval))


if __name__ == "__main__":
    main()
