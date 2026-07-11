from __future__ import annotations

import gzip
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from benchmark.records import RequestRecord, TokenTimestampPolicy


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_ROOT = PROJECT_ROOT / "benchmark" / "results"
RESULTS_ROOT = Path(os.environ.get("SERVELAB_RESULTS_DIR", DEFAULT_RESULTS_ROOT))
UTC = getattr(datetime, "UTC", timezone.utc)


def create_run_id(now: datetime | None = None) -> str:
    timestamp = (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")
    return f"{timestamp}-{uuid.uuid4().hex[:8]}"


def validate_results_root(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    expected = DEFAULT_RESULTS_ROOT.resolve()
    if resolved != expected:
        raise ValueError(
            f"Benchmark results must be written under {expected}; got {resolved}"
        )
    return resolved


class GzipRequestWriter:
    def __init__(self, path: Path, max_size_mb: float) -> None:
        if max_size_mb <= 0:
            raise ValueError("max_result_size_mb must be greater than 0")
        self.path = path
        self.max_bytes = int(max_size_mb * 1024 * 1024)
        self._raw = path.open("xb")
        self._gzip = gzip.GzipFile(fileobj=self._raw, mode="wb", compresslevel=6)
        self.detail_truncated = False
        self.omitted_records = 0
        self.written_records = 0

    @property
    def bytes_written(self) -> int:
        self._gzip.flush()
        self._raw.flush()
        return self._raw.tell()

    def write(
        self,
        record: RequestRecord,
        token_timestamp_policy: TokenTimestampPolicy,
    ) -> bool:
        current_size = self.bytes_written
        if current_size >= self.max_bytes:
            self.detail_truncated = True
            self.omitted_records += 1
            return False
        effective_policy = token_timestamp_policy
        if current_size >= int(self.max_bytes * 0.8):
            effective_policy = "none"
            self.detail_truncated = True
        payload = record.to_dict(effective_policy)
        encoded = (json.dumps(payload, sort_keys=True) + "\n").encode("utf-8")
        if current_size + len(encoded) + 128 > self.max_bytes:
            if effective_policy != "none":
                effective_policy = "none"
                self.detail_truncated = True
                payload = record.to_dict(effective_policy)
                encoded = (json.dumps(payload, sort_keys=True) + "\n").encode(
                    "utf-8"
                )
            if current_size + len(encoded) + 128 > self.max_bytes:
                self.detail_truncated = True
                self.omitted_records += 1
                return False
        self._gzip.write(encoded)
        self._gzip.flush()
        self._raw.flush()
        self.written_records += 1
        if self._raw.tell() >= self.max_bytes:
            self.detail_truncated = True
        return True

    def close(self) -> None:
        if not self._gzip.closed:
            self._gzip.close()
        if not self._raw.closed:
            self._raw.close()

    def __enter__(self) -> GzipRequestWriter:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class ResultStorage:
    def __init__(
        self,
        *,
        run_id: str,
        results_root: Path = RESULTS_ROOT,
        max_result_size_mb: float = 256.0,
    ) -> None:
        self.results_root = validate_results_root(results_root)
        self.results_root.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.run_dir = self.results_root / run_id
        self.run_dir.mkdir(exist_ok=False)
        self.request_writer = GzipRequestWriter(
            self.run_dir / "requests.jsonl.gz", max_result_size_mb
        )

    def write_json(self, name: str, payload: dict[str, Any]) -> Path:
        path = self.run_dir / name
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite result file: {path}")
        path.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return path

    def write_text(self, name: str, text: str) -> Path:
        path = self.run_dir / name
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite result file: {path}")
        path.write_text(text, encoding="utf-8")
        return path

    def close(self) -> None:
        self.request_writer.close()


def disk_snapshot(path: Path) -> dict[str, int | str]:
    usage = os.statvfs(path)
    return {
        "path": str(path.resolve()),
        "filesystem_device": str(os.stat(path).st_dev),
        "total_bytes": usage.f_blocks * usage.f_frsize,
        "available_bytes": usage.f_bavail * usage.f_frsize,
    }
