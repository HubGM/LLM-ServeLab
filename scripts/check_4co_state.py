from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark.g1 import POINT_STATUSES, atomic_write_json


CONTAINERS = {
    "llm-servelab-sglang-4co-a": "sglang-4co-a",
    "llm-servelab-sglang-4co-b": "sglang-4co-b",
}
PORTS = (18810, 18811, 18820, 18821, 18880, 18881)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read exact-name Prompt 4C-O runtime state"
    )
    parser.add_argument(
        "--state-dir",
        default="runtime/4co/state",
    )
    parser.add_argument(
        "--record-cleanup",
        choices=("COMPLETED", "PARTIAL", "FAILED", "CANCELLED"),
    )
    return parser.parse_args()


def container_state(name: str, worker_id: str) -> dict[str, Any]:
    result = subprocess.run(
        [
            "docker",
            "container",
            "inspect",
            name,
            "--format",
            '{{.State.Status}}|{{.State.Pid}}|{{.Image}}|'
            '{{index .Config.Labels "com.llm-servelab.project"}}|'
            '{{index .Config.Labels "com.llm-servelab.owner"}}|'
            '{{index .Config.Labels "com.llm-servelab.stage"}}|'
            '{{index .Config.Labels "com.llm-servelab.worker-id"}}',
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return {"name": name, "status": "ABSENT", "ownership": "NOT_PRESENT"}
    fields = result.stdout.strip().split("|")
    if len(fields) != 7:
        return {
            "name": name,
            "status": "UNKNOWN",
            "ownership": "UNCONFIRMED",
        }
    labels_match = fields[3:] == [
        "LLM-ServeLab",
        "chyan",
        "prompt-4co",
        worker_id,
    ]
    return {
        "name": name,
        "status": fields[0],
        "pid": int(fields[1]) if fields[1].isdigit() else None,
        "image_id": fields[2],
        "ownership": "CONFIRMED" if labels_match else "UNCONFIRMED",
    }


def gpu_state() -> list[dict[str, Any]]:
    output = subprocess.run(
        [
            "nvidia-smi",
            "--id=0,1",
            "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    rows = []
    for line in output:
        fields = [field.strip() for field in line.split(",")]
        rows.append(
            {
                "index": int(fields[0]),
                "name": fields[1],
                "memory_used_mib": float(fields[2]),
                "memory_total_mib": float(fields[3]),
                "utilization_percent": float(fields[4]),
                "temperature_c": float(fields[5]),
                "power_watts": float(fields[6]),
            }
        )
    return rows


def listening_ports() -> list[int]:
    listening: set[int] = set()
    for path in (Path("/proc/net/tcp"), Path("/proc/net/tcp6")):
        for line in path.read_text(encoding="utf-8").splitlines()[1:]:
            fields = line.split()
            if len(fields) >= 4 and fields[3] == "0A":
                listening.add(int(fields[1].split(":")[1], 16))
    return sorted(set(PORTS) & listening)


def state_files(state_dir: Path) -> dict[str, Any]:
    result: dict[str, Any] = {}
    if not state_dir.exists():
        return result
    for path in sorted(state_dir.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            result[path.name] = {"status": "UNREADABLE"}
            continue
        points = payload.get("points", {})
        counts = {status: 0 for status in POINT_STATUSES}
        if isinstance(points, dict):
            for point in points.values():
                status = point.get("status")
                if status in counts:
                    counts[status] += 1
        result[path.name] = {
            "schema_version": payload.get("schema_version"),
            "run_id": payload.get("run_id"),
            "point_status_counts": counts,
            "cleanup": payload.get("cleanup"),
        }
    return result


def record_cleanup(state_dir: Path, status: str, snapshot: dict[str, Any]) -> None:
    payload = {
        "schema_version": "servelab-4co-cleanup-v1",
        "status": status,
        "timestamp_unix": time.time(),
        "containers": snapshot["containers"],
        "gpus": snapshot["gpus"],
        "listening_ports": snapshot["listening_ports"],
    }
    atomic_write_json(state_dir / "cleanup.json", payload)


def main() -> int:
    args = parse_args()
    state_dir = ROOT / args.state_dir
    snapshot = {
        "timestamp_unix": time.time(),
        "containers": [
            container_state(name, worker)
            for name, worker in CONTAINERS.items()
        ],
        "gpus": gpu_state(),
        "listening_ports": listening_ports(),
        "state_files": state_files(state_dir),
    }
    if args.record_cleanup:
        record_cleanup(state_dir, args.record_cleanup, snapshot)
    print(json.dumps(snapshot, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
