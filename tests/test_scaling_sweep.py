from __future__ import annotations

import json
import sys
from pathlib import Path

from scripts import run_scaling_sweep


def _arguments(config: Path, summary: Path) -> list[str]:
    return [
        "run_scaling_sweep.py",
        "--config",
        str(config),
        "--url",
        "http://127.0.0.1:9999/v1/chat/completions",
        "--backend-name",
        "test-backend",
        "--mode",
        "open_loop",
        "--levels",
        "8",
        "--repeats",
        "1",
        "--duration",
        "1",
        "--warmup-duration",
        "0",
        "--recovery-seconds",
        "0",
        "--resume",
        "--skip-completed",
        "--summary-out",
        str(summary),
    ]


def test_resume_skips_completed_run(tmp_path: Path, monkeypatch) -> None:
    config = tmp_path / "fixed.yaml"
    summary = tmp_path / "suite.json"
    key = "test-backend__fixed__open_loop__8__1"
    summary.write_text(
        json.dumps(
            {
                "mode": "open_loop",
                "rows": [{"run_key": key, "status": "COMPLETED"}],
                "stop_reason": None,
            }
        ),
        encoding="utf-8",
    )

    def unexpected_run(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("completed run should have been skipped")

    monkeypatch.setattr(run_scaling_sweep, "run_one", unexpected_run)
    monkeypatch.setattr(sys, "argv", _arguments(config, summary))

    assert run_scaling_sweep.main() == 0
    assert json.loads(summary.read_text(encoding="utf-8"))["rows"][0]["status"] == "COMPLETED"


def test_resume_replaces_stale_running_run(tmp_path: Path, monkeypatch) -> None:
    config = tmp_path / "fixed.yaml"
    summary = tmp_path / "suite.json"
    result_directory = tmp_path / "result"
    key = "test-backend__fixed__open_loop__8__1"
    summary.write_text(
        json.dumps(
            {
                "mode": "open_loop",
                "rows": [{"run_key": key, "status": "RUNNING"}],
                "stop_reason": None,
            }
        ),
        encoding="utf-8",
    )

    benchmark_summary = {
        "reliability": {"success_rate": 1.0, "timeout_rate": 0.0},
        "traffic": {"completed_rps": 8.0},
        "slo": {"goodput_rps": 7.5},
        "latency": {"ttft": {"p95": 0.1}, "e2e": {"p95": 1.0}},
        "validity": {"status": "VALID"},
    }

    monkeypatch.setattr(
        run_scaling_sweep,
        "run_one",
        lambda args, level, repeat: (benchmark_summary, result_directory),
    )
    monkeypatch.setattr(run_scaling_sweep.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(sys, "argv", _arguments(config, summary))

    assert run_scaling_sweep.main() == 0
    payload = json.loads(summary.read_text(encoding="utf-8"))
    assert payload["rows"] == [
        {
            "completed_rps": 8.0,
            "e2e_p95_seconds": 1.0,
            "error_rate": 0.0,
            "goodput_rps": 7.5,
            "level": 8.0,
            "repeat": 1,
            "result_directory": "result",
            "run_key": key,
            "status": "COMPLETED",
            "timeout_rate": 0.0,
            "ttft_p95_seconds": 0.1,
            "validity": "VALID",
        }
    ]
    assert json.loads(
        (result_directory / "run_status.json").read_text(encoding="utf-8")
    )["status"] == "COMPLETED"
