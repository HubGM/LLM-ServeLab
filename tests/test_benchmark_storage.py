from __future__ import annotations

import gzip
import json
import shutil
import uuid

from benchmark.manifest import manifest_contains_sensitive_keys, sanitize_arguments
from benchmark.records import RequestRecord, select_token_timestamps
from benchmark.storage import RESULTS_ROOT, ResultStorage


def make_record() -> RequestRecord:
    record = RequestRecord(
        request_id="storage-record",
        workload="synthetic",
        mode="closed_loop",
        stream=True,
        scheduled_time=1.0,
        actual_send_time=1.0,
        first_token_time=1.1,
        end_time=1.5,
        token_timestamps=[1.1 + index * 0.01 for index in range(100)],
        http_status=200,
        input_tokens=32,
        expected_output_tokens=100,
        actual_output_tokens=100,
    )
    record.finalize()
    return record


def test_sampled_token_timestamps_are_bounded() -> None:
    timestamps = [float(index) for index in range(1000)]
    sampled = select_token_timestamps(timestamps, "sampled", max_points=64)
    assert len(sampled) <= 64
    assert sampled[0] == 0.0
    assert sampled[-1] == 999.0


def test_gzip_request_writer() -> None:
    run_id = f"test-{uuid.uuid4().hex}"
    storage = ResultStorage(run_id=run_id, max_result_size_mb=1)
    try:
        assert storage.request_writer.write(make_record(), "sampled")
        storage.close()
        with gzip.open(storage.run_dir / "requests.jsonl.gz", "rt") as handle:
            payload = json.loads(handle.readline())
        assert payload["request_id"] == "storage-record"
        assert len(payload["token_timestamps"]) <= 64
    finally:
        storage.close()
        shutil.rmtree(RESULTS_ROOT / run_id, ignore_errors=True)


def test_max_result_size_stops_detail_writes() -> None:
    run_id = f"test-{uuid.uuid4().hex}"
    storage = ResultStorage(run_id=run_id, max_result_size_mb=0.001)
    try:
        for _ in range(20):
            storage.request_writer.write(make_record(), "full")
        storage.close()
        assert storage.request_writer.detail_truncated
        assert (storage.run_dir / "requests.jsonl.gz").stat().st_size <= 1200
    finally:
        storage.close()
        shutil.rmtree(RESULTS_ROOT / run_id, ignore_errors=True)


def test_manifest_sanitization_keeps_tokenizer_but_removes_secrets() -> None:
    sanitized = sanitize_arguments(
        {
            "api_key": "never-store-this",
            "authorization": "Bearer secret",
            "tokenizer": "dummy",
            "token_timestamps": "sampled",
            "url": "https://user:password@example.com/api?token=secret&mode=test",
        }
    )
    assert "api_key" not in sanitized
    assert "authorization" not in sanitized
    assert sanitized["tokenizer"] == "dummy"
    assert sanitized["url"] == "https://example.com/api?mode=test"
    assert not manifest_contains_sensitive_keys({"arguments": sanitized})
