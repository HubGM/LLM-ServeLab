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
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--warmup-duration", type=float, default=10.0)
    parser.add_argument("--max-concurrency", type=int, default=128)
    parser.add_argument("--max-error-rate", type=float, default=0.02)
    parser.add_argument("--max-total-minutes", type=float, default=55.0)
    parser.add_argument("--recovery-seconds", type=float, default=5.0)
    parser.add_argument("--summary-out", type=Path, required=True)
    return parser


def run_one(args: argparse.Namespace, level: float, repeat: int) -> tuple[dict[str, Any], Path]:
    command = [sys.executable, "-m", "benchmark.cli", "--config", str(args.config), "--mode", args.mode,
               "--url", args.url, "--backend-name", args.backend_name,
               "--duration", str(args.duration), "--warmup-duration", str(args.warmup_duration),
               "--max-concurrency", str(args.max_concurrency)]
    if args.worker_id_hint:
        command += ["--worker-id-hint", args.worker_id_hint]
    if args.mode == "closed_loop":
        command += ["--concurrency", str(int(level))]
    else:
        command += ["--request-rate", str(level)]
    completed = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, check=False)
    if completed.returncode:
        raise RuntimeError(f"benchmark failed at level={level} repeat={repeat}: {completed.stderr[-500:]}")
    result_line = next((line for line in completed.stdout.splitlines() if line.startswith("results: ")), None)
    if result_line is None:
        raise RuntimeError("benchmark did not print a result directory")
    directory = Path(result_line.split(": ", 1)[1])
    return json.loads((directory / "summary.json").read_text(encoding="utf-8")), directory


def main() -> int:
    args = build_parser().parse_args()
    if args.repeats <= 0 or args.duration <= 0 or not 0 <= args.max_error_rate <= 1:
        raise SystemExit("invalid repeat, duration, or error-rate limit")
    started = time.monotonic()
    rows: list[dict[str, Any]] = []
    stop_reason: str | None = None
    for level in args.levels:
        for repeat in range(1, args.repeats + 1):
            if time.monotonic() - started > args.max_total_minutes * 60:
                stop_reason = "total_time_limit"; break
            summary, directory = run_one(args, level, repeat)
            reliability = summary["reliability"]
            rows.append({
                "level": level, "repeat": repeat, "result_directory": directory.name,
                "completed_rps": summary["traffic"]["completed_rps"],
                "goodput_rps": summary["slo"]["goodput_rps"],
                "error_rate": 1 - (reliability["success_rate"] or 0),
                "timeout_rate": reliability["timeout_rate"],
                "ttft_p95_seconds": summary["latency"]["ttft"]["p95"],
                "e2e_p95_seconds": summary["latency"]["e2e"]["p95"],
            })
            if rows[-1]["error_rate"] > args.max_error_rate:
                stop_reason = "error_rate_limit"; break
            time.sleep(args.recovery_seconds)
        if stop_reason:
            break
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps({"mode": args.mode, "rows": rows, "stop_reason": stop_reason}, indent=2) + "\n", encoding="utf-8")
    print(args.summary_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
