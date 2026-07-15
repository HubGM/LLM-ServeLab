#!/usr/bin/env python3
"""Run the bounded, resumable Prompt 3CR-E2 repeated scaling matrix."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark.repeated_stats import deterministic_path_order


PATHS = (
    "single-direct",
    "single-gateway",
    "dual-round-robin",
    "dual-least-active",
)
LOADS = (12, 20, 8)
REPEAT_SEEDS = {2: 3202, 3: 3203}
WORKER_URLS = (
    "http://127.0.0.1:18610/v1/chat/completions",
    "http://127.0.0.1:18611/v1/chat/completions",
)
CONTAINERS = (
    ("llm-servelab-sglang-3cr-e2-a", "sglang-3cr-e2-a"),
    ("llm-servelab-sglang-3cr-e2-b", "sglang-3cr-e2-b"),
)
PATH_CONFIG = {
    "single-direct": (None, WORKER_URLS[0], "sglang-3cr-e2-a"),
    "single-gateway": (
        "configs/server-sglang-3cr-e2-a.yaml",
        "http://127.0.0.1:18682/v1/chat/completions",
        "sglang-3cr-e2-a",
    ),
    "dual-round-robin": (
        "configs/server-sglang-3cr-e2-two-workers.yaml",
        "http://127.0.0.1:18681/v1/chat/completions",
        None,
    ),
    "dual-least-active": (
        "configs/server-sglang-3cr-e2-two-workers-least-active.yaml",
        "http://127.0.0.1:18681/v1/chat/completions",
        None,
    ),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", default="2,3")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--rerun-failed", action="store_true")
    parser.add_argument("--recovery-seconds", type=float, default=5.0)
    return parser


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def load_manifest(path: Path) -> dict[str, Any]:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {
        "experiment": "prompt-3cr-e2",
        "classification": "REPEATED_VALIDATION",
        "loads_rps": list(LOADS),
        "repeat_seeds": REPEAT_SEEDS,
        "orders": {},
        "runs": [],
    }


def run_key(repeat: int, load: int, path: str) -> str:
    return f"repeat={repeat}|load={load}|path={path}"


def parse_repeats(value: str) -> list[int]:
    repeats = [int(item) for item in value.split(",") if item.strip()]
    if not repeats or any(repeat not in REPEAT_SEEDS for repeat in repeats):
        raise ValueError("repeats must be a comma-separated subset of 2,3")
    return repeats


def gateway_port(config: str) -> int:
    return 18682 if config.endswith("e2-a.yaml") else 18681


@contextmanager
def gateway_process(config: str | None, label: str) -> Iterator[None]:
    if config is None:
        yield
        return
    port = gateway_port(config)
    with socket.socket() as probe:
        probe.settimeout(0.5)
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            raise RuntimeError(f"refusing to use occupied Gateway port {port}")
    log_path = ROOT / "runtime" / "logs" / f"gateway-e2-{label}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ)
    environment.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
    with log_path.open("ab") as log:
        process = subprocess.Popen(
            [sys.executable, "-m", "servelab.server.app", "--config", config],
            cwd=ROOT,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            wait_for_health(f"http://127.0.0.1:{port}/health", process)
            yield
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    process.wait(timeout=10)


def wait_for_health(url: str, process: subprocess.Popen[bytes]) -> None:
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Gateway exited before ready with {process.returncode}")
        try:
            response = httpx.get(url, timeout=2.0)
            if response.status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"Gateway readiness timeout: {url}")


async def prewarm_workers(requests_per_worker: int = 4) -> None:
    payload = {
        "model": "/models/model",
        "messages": [
            {"role": "user", "content": " ".join(["alpha", "beta"] * 64)}
        ],
        "max_tokens": 32,
        "stream": True,
        "temperature": 0.0,
    }

    async def send(client: httpx.AsyncClient, url: str) -> None:
        async with client.stream("POST", url, json=payload) as response:
            response.raise_for_status()
            async for _ in response.aiter_bytes():
                pass

    async with httpx.AsyncClient(timeout=120.0) as client:
        await asyncio.gather(
            *(
                send(client, url)
                for url in WORKER_URLS
                for _ in range(requests_per_worker)
            )
        )


def validated_container_pids() -> set[int]:
    allowed: set[int] = set()
    for name, worker in CONTAINERS:
        inspected = subprocess.run(
            [
                "docker",
                "container",
                "inspect",
                "--format",
                '{{.State.Status}}|{{index .Config.Labels "com.llm-servelab.project"}}|'
                '{{index .Config.Labels "com.llm-servelab.owner"}}|'
                '{{index .Config.Labels "com.llm-servelab.stage"}}|'
                '{{index .Config.Labels "com.llm-servelab.worker-id"}}',
                name,
            ],
            text=True,
            capture_output=True,
            check=True,
        ).stdout.strip()
        expected = f"running|LLM-ServeLab|chyan|prompt-3cr-e2|{worker}"
        if inspected != expected:
            raise RuntimeError(f"ownership/state mismatch for {name}: {inspected}")
        top = subprocess.run(
            ["docker", "top", name, "-eo", "pid"],
            text=True,
            capture_output=True,
            check=True,
        ).stdout.splitlines()[1:]
        allowed.update(int(line.strip()) for line in top if line.strip().isdigit())
    return allowed


def assert_target_gpus_owned() -> None:
    allowed = validated_container_pids()
    output = subprocess.run(
        ["nvidia-smi", "pmon", "-i", "0,1", "-c", "1"],
        text=True,
        capture_output=True,
        check=True,
    ).stdout
    observed: set[int] = set()
    for line in output.splitlines():
        fields = line.split()
        if not fields or fields[0].startswith("#") or len(fields) < 2:
            continue
        if fields[1].isdigit():
            observed.add(int(fields[1]))
    unexpected = observed - allowed
    if unexpected:
        raise RuntimeError(f"unexpected process on target GPUs: {sorted(unexpected)}")


def gpu_snapshot() -> list[dict[str, float | int]]:
    output = subprocess.run(
        [
            "nvidia-smi",
            "-i",
            "0,1",
            "--query-gpu=index,memory.used,utilization.gpu,power.draw,temperature.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        capture_output=True,
        check=True,
    ).stdout
    rows = []
    for line in output.splitlines():
        index, memory, utilization, power, temperature = (
            item.strip() for item in line.split(",")
        )
        rows.append(
            {
                "gpu_id": int(index),
                "memory_used_mib": int(memory),
                "utilization_percent": int(utilization),
                "power_watts": float(power),
                "temperature_celsius": int(temperature),
            }
        )
    return rows


def sweep_command(
    *, repeat: int, load: int, path: str, config: str, url: str, worker_hint: str | None,
    rerun_failed: bool,
) -> tuple[list[str], Path, str]:
    backend = f"3cr-e2-{path}"
    summary_path = ROOT / "runtime" / "manifests" / f"3cr-e2-{path}.json"
    command = [
        sys.executable,
        "scripts/run_scaling_sweep.py",
        "--config",
        config,
        "--url",
        url,
        "--backend-name",
        backend,
        "--mode",
        "open_loop",
        "--levels",
        str(load),
        "--repeat-number",
        str(repeat),
        "--duration",
        "20",
        "--warmup-duration",
        "5",
        "--drain-timeout-seconds",
        "90",
        "--max-concurrency",
        "128",
        "--max-error-rate",
        "0.02",
        "--max-total-minutes",
        "3",
        "--recovery-seconds",
        "0",
        "--resume",
        "--skip-completed",
        "--summary-out",
        str(summary_path),
    ]
    if worker_hint:
        command += ["--worker-id-hint", worker_hint]
    if rerun_failed:
        command.append("--rerun-failed")
    key = f"{backend}__{Path(config).stem}__open_loop__{load}__{repeat}"
    return command, summary_path, key


def find_sweep_row(summary_path: Path, key: str) -> dict[str, Any]:
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    return next(row for row in payload["rows"] if row.get("run_key") == key)


def main() -> int:
    args = build_parser().parse_args()
    repeats = parse_repeats(args.repeats)
    manifest = load_manifest(args.manifest)
    by_key = {row["run_key"]: row for row in manifest["runs"]}
    for repeat in repeats:
        seed = REPEAT_SEEDS[repeat]
        config = f"configs/benchmark/sglang-3cr-e2-r{repeat}.yaml"
        for load in LOADS:
            order = deterministic_path_order(PATHS, repeat_seed=seed, load_rps=load)
            manifest["orders"][f"repeat={repeat}|load={load}"] = order
            atomic_json(args.manifest, manifest)
            for order_index, path in enumerate(order):
                key = run_key(repeat, load, path)
                existing = by_key.get(key)
                if existing and existing.get("status") == "COMPLETED" and existing.get("validity") == "VALID":
                    continue
                gateway_config, url, worker_hint = PATH_CONFIG[path]
                row = {
                    "run_key": key,
                    "repeat": repeat,
                    "seed": seed,
                    "load_rps": load,
                    "path": path,
                    "order_index": order_index,
                    "status": "RUNNING",
                }
                by_key[key] = row
                manifest["runs"] = [
                    item for item in manifest["runs"] if item.get("run_key") != key
                ] + [row]
                atomic_json(args.manifest, manifest)
                with gateway_process(gateway_config, f"r{repeat}-l{load}-{path}"):
                    assert_target_gpus_owned()
                    asyncio.run(prewarm_workers())
                    before = gpu_snapshot()
                    command, summary_path, sweep_key = sweep_command(
                        repeat=repeat,
                        load=load,
                        path=path,
                        config=config,
                        url=url,
                        worker_hint=worker_hint,
                        rerun_failed=args.rerun_failed,
                    )
                    completed = subprocess.run(command, cwd=ROOT, check=False)
                    if completed.returncode:
                        row.update(status="FAILED", error="sweep_command_failed")
                        atomic_json(args.manifest, manifest)
                        raise RuntimeError(f"sweep failed: {key}")
                    sweep_row = find_sweep_row(summary_path, sweep_key)
                    after = gpu_snapshot()
                    assert_target_gpus_owned()
                row.update(
                    status=sweep_row["status"],
                    validity=sweep_row.get("validity"),
                    result_directory=sweep_row.get("result_directory"),
                    pre_run_gpu=before,
                    post_run_gpu=after,
                )
                atomic_json(args.manifest, manifest)
                if row["status"] != "COMPLETED" or row["validity"] != "VALID":
                    raise RuntimeError(f"run failed validity gate: {key}")
                time.sleep(args.recovery_seconds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
