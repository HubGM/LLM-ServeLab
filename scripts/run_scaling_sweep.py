#!/usr/bin/env python3
"""Bounded reproducible closed/open-loop sweep driver for Prompt 3C."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def parse_levels(value: str) -> list[float]:
    levels = [float(item.strip()) for item in value.split(",") if item.strip()]
    if not levels or any(level <= 0 for level in levels):
        raise argparse.ArgumentTypeError("levels must be positive comma-separated values")
    return levels


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--backend-name", required=True)
    parser.add_argument("--worker-id-hint")
    parser.add_argument("--mode", choices=("closed_loop", "open_loop"), default="closed_loop")
    parser.add_argument("--levels", type=parse_levels, default=parse_levels("1,2,4,8,16,32"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--repeat-number", type=int)
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--warmup-duration", type=float, default=10.0)
    parser.add_argument("--max-concurrency", type=int, default=128)
    parser.add_argument("--max-error-rate", type=float, default=0.02)
    parser.add_argument("--max-total-minutes", type=float, default=55.0)
    parser.add_argument("--recovery-seconds", type=float, default=5.0)
    parser.add_argument("--drain-timeout-seconds", type=float, default=90.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-completed", action="store_true")
    parser.add_argument("--rerun-failed", action="store_true")
    parser.add_argument("--summary-out", type=Path, required=True)
    return parser


def run_one(args: argparse.Namespace, level: float, repeat: int) -> tuple[dict[str, Any], Path]:
    command = [sys.executable, "-m", "benchmark.cli", "--config", str(args.config), "--mode", args.mode,
               "--url", args.url, "--backend-name", args.backend_name,
               "--duration", str(args.duration), "--warmup-duration", str(args.warmup_duration),
               "--max-concurrency", str(args.max_concurrency),
               "--drain-timeout-seconds", str(args.drain_timeout_seconds)]
    if args.worker_id_hint:
        command += ["--worker-id-hint", args.worker_id_hint]
    if args.mode == "closed_loop":
        command += ["--concurrency", str(int(level))]
    else:
        command += ["--request-rate", str(level)]
    timeout = args.warmup_duration + args.duration + args.drain_timeout_seconds + 15
    completed = subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
        timeout=timeout,
    )
    if completed.returncode:
        raise RuntimeError(f"benchmark failed at level={level} repeat={repeat}: {completed.stderr[-500:]}")
    result_line = next((line for line in completed.stdout.splitlines() if line.startswith("results: ")), None)
    if result_line is None:
        raise RuntimeError("benchmark did not print a result directory")
    directory = Path(result_line.split(": ", 1)[1])
    return json.loads((directory / "summary.json").read_text(encoding="utf-8")), directory


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def run_key(args: argparse.Namespace, level: float, repeat: int) -> str:
    workload = args.config.stem
    return f"{args.backend_name}__{workload}__{args.mode}__{level:g}__{repeat}"


def main() -> int:
    args = build_parser().parse_args()
    if (
        args.repeats <= 0
        or (args.repeat_number is not None and args.repeat_number <= 0)
        or args.duration <= 0
        or not 0 <= args.max_error_rate <= 1
    ):
        raise SystemExit("invalid repeat, duration, or error-rate limit")
    started = time.monotonic()
    previous: dict[str, Any] = {}
    if args.resume and args.summary_out.is_file():
        previous = json.loads(args.summary_out.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = list(previous.get("rows", []))
    by_key = {row["run_key"]: row for row in rows if "run_key" in row}
    stop_reason: str | None = None
    repeat_numbers = (
        [args.repeat_number]
        if args.repeat_number is not None
        else list(range(1, args.repeats + 1))
    )
    for level in args.levels:
        for repeat in repeat_numbers:
            key = run_key(args, level, repeat)
            existing = by_key.get(key)
            if existing and existing.get("status") == "COMPLETED" and (args.resume or args.skip_completed):
                continue
            if existing and existing.get("status") in {"FAILED", "PARTIAL", "CANCELLED"} and not args.rerun_failed:
                continue
            if time.monotonic() - started > args.max_total_minutes * 60:
                stop_reason = "total_time_limit"; break
            running = {"run_key": key, "level": level, "repeat": repeat, "status": "RUNNING"}
            by_key[key] = running
            rows = [row for row in rows if row.get("run_key") != key] + [running]
            atomic_json(args.summary_out, {"mode": args.mode, "rows": rows, "stop_reason": None})
            try:
                summary, directory = run_one(args, level, repeat)
            except subprocess.TimeoutExpired:
                running["status"] = "CANCELLED"
                running["error"] = "run_timeout"
                atomic_json(args.summary_out, {"mode": args.mode, "rows": rows, "stop_reason": "run_timeout"})
                stop_reason = "run_timeout"
                break
            except Exception as exc:
                running["status"] = "FAILED"
                running["error"] = str(exc)[-500:]
                atomic_json(args.summary_out, {"mode": args.mode, "rows": rows, "stop_reason": "run_failed"})
                stop_reason = "run_failed"
                break
            reliability = summary["reliability"]
            row = {
                "run_key": key, "level": level, "repeat": repeat,
                "status": "COMPLETED" if summary["validity"]["status"] == "VALID" else "PARTIAL",
                "validity": summary["validity"]["status"], "result_directory": directory.name,
                "completed_rps": summary["traffic"]["completed_rps"],
                "goodput_rps": summary["slo"]["goodput_rps"],
                "error_rate": 1 - (reliability["success_rate"] or 0),
                "timeout_rate": reliability["timeout_rate"],
                "ttft_p95_seconds": summary["latency"]["ttft"]["p95"],
                "e2e_p95_seconds": summary["latency"]["e2e"]["p95"],
            }
            by_key[key] = row
            rows = [item for item in rows if item.get("run_key") != key] + [row]
            atomic_json(directory / "run_status.json", {"run_key": key, "status": row["status"], "validity": row["validity"]})
            atomic_json(args.summary_out, {"mode": args.mode, "rows": rows, "stop_reason": None})
            if row["error_rate"] > args.max_error_rate:
                stop_reason = "error_rate_limit"; break
            time.sleep(args.recovery_seconds)
        if stop_reason:
            break
    atomic_json(args.summary_out, {"mode": args.mode, "rows": rows, "stop_reason": stop_reason})
    print(args.summary_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
