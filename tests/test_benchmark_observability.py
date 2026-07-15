from benchmark.observability import (
    _distribution,
    gateway_base_url,
    parse_nvidia_smi_samples,
)


def test_gpu_sample_parser_skips_invalid_rows() -> None:
    samples = parse_nvidia_smi_samples(
        "0, 123, 77, 222.5, 64\ninvalid\n1, 456, 88, 250.0, 66\n"
    )
    assert samples == [
        {
            "gpu_id": 0,
            "memory_used_mib": 123,
            "utilization_gpu_percent": 77,
            "power_draw_watts": 222.5,
            "temperature_celsius": 64,
        },
        {
            "gpu_id": 1,
            "memory_used_mib": 456,
            "utilization_gpu_percent": 88,
            "power_draw_watts": 250.0,
            "temperature_celsius": 66,
        },
    ]


def test_gateway_base_url_drops_chat_completion_path() -> None:
    assert gateway_base_url("http://127.0.0.1:18081/v1/chat/completions") == "http://127.0.0.1:18081"


def test_event_loop_lag_distribution() -> None:
    summary = _distribution([0.0, 0.01, 0.02])
    assert summary["count"] == 3
    assert summary["p50"] == 0.01
    assert summary["p95"] is not None
