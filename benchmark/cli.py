from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
from typing import Any

import yaml

from benchmark.runner import BenchmarkConfig, run_benchmark
from benchmark.slo import SLOConfig
from benchmark.storage import RESULTS_ROOT
from benchmark.tokenizer import TokenizerLoadError, create_tokenizer
from benchmark.workloads import WorkloadConfig


def build_parser(defaults: dict[str, Any] | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run an LLM-ServeLab benchmark.")
    parser.add_argument("--config", type=Path, help="YAML benchmark configuration")
    parser.add_argument("--url", required=False)
    parser.add_argument("--mode", choices=("closed_loop", "open_loop"))
    parser.add_argument("--concurrency", type=int)
    parser.add_argument("--max-concurrency", type=int)
    parser.add_argument("--num-requests", type=int)
    parser.add_argument("--duration", type=float)
    parser.add_argument("--request-rate", type=float)
    parser.add_argument(
        "--arrival-distribution", choices=("constant", "poisson", "burst")
    )
    parser.add_argument(
        "--workload",
        choices=(
            "synthetic",
            "no_shared_prefix",
            "mixed",
            "shared_prefix",
            "multi_turn",
            "jsonl_trace",
        ),
    )
    parser.add_argument("--input-len", type=int)
    parser.add_argument("--output-len", type=int)
    parser.add_argument(
        "--input-len-distribution",
        choices=("fixed", "uniform", "normal", "lognormal"),
    )
    parser.add_argument(
        "--output-len-distribution",
        choices=("fixed", "uniform", "normal", "lognormal"),
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--shared-prefix-len", type=int)
    parser.add_argument("--prefix-groups", type=int)
    parser.add_argument("--prefix-churn-rate", type=float)
    parser.add_argument("--trace-path", type=Path)
    parser.add_argument("--tokenizer")
    parser.add_argument("--model-name")
    parser.add_argument("--backend-name")
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--stream", dest="stream", action="store_true")
    parser.add_argument("--no-stream", dest="stream", action="store_false")
    parser.add_argument("--timeout-seconds", type=float)
    parser.add_argument("--drain-timeout-seconds", type=float)
    parser.add_argument("--warmup-requests", type=int)
    parser.add_argument("--warmup-duration", type=float)
    parser.add_argument("--stabilization-seconds", type=float)
    parser.add_argument(
        "--token-timestamps", choices=("none", "sampled", "full")
    )
    parser.add_argument("--max-result-size-mb", type=float)
    parser.add_argument("--slo-ttft-ms", type=float)
    parser.add_argument("--slo-tpot-ms", type=float)
    parser.add_argument("--slo-e2e-ms", type=float)
    parser.add_argument("--server-config", type=Path)
    parser.add_argument("--observe-gpu-ids")
    parser.add_argument("--observation-interval-seconds", type=float)
    parser.add_argument("--runtime-metadata-path", type=Path)
    parser.add_argument("--worker-id-hint")
    parser.set_defaults(
        url=None,
        mode="closed_loop",
        concurrency=1,
        max_concurrency=256,
        num_requests=None,
        duration=None,
        request_rate=None,
        arrival_distribution="constant",
        workload="synthetic",
        input_len=128,
        output_len=32,
        input_len_distribution="fixed",
        output_len_distribution="fixed",
        seed=1,
        shared_prefix_len=64,
        prefix_groups=4,
        prefix_churn_rate=0.0,
        trace_path=None,
        tokenizer="dummy",
        model_name="mock-llm",
        backend_name="mock",
        temperature=None,
        stream=False,
        timeout_seconds=60.0,
        drain_timeout_seconds=60.0,
        warmup_requests=0,
        warmup_duration=0.0,
        stabilization_seconds=0.2,
        token_timestamps="sampled",
        max_result_size_mb=256.0,
        slo_ttft_ms=None,
        slo_tpot_ms=None,
        slo_e2e_ms=None,
        server_config=None,
        observe_gpu_ids="",
        observation_interval_seconds=1.0,
        runtime_metadata_path=None,
        worker_id_hint=None,
    )
    if defaults:
        parser.set_defaults(**defaults)
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", type=Path)
    known, _ = pre_parser.parse_known_args(argv)
    defaults = load_yaml_config(known.config) if known.config else {}
    args = build_parser(defaults).parse_args(argv)
    if args.url is None:
        raise ValueError("--url is required (directly or through --config)")
    return args


def load_yaml_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"Benchmark config does not exist: {path}")
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError("Benchmark YAML root must be a mapping")
    allowed = {action.dest for action in build_parser()._actions}
    unknown = sorted(set(payload) - allowed)
    if unknown:
        raise ValueError(f"Unknown benchmark config key(s): {', '.join(unknown)}")
    return payload


def config_from_args(args: argparse.Namespace) -> BenchmarkConfig:
    workload = WorkloadConfig(
        workload=args.workload,
        input_len=args.input_len,
        output_len=args.output_len,
        input_len_distribution=args.input_len_distribution,
        output_len_distribution=args.output_len_distribution,
        seed=args.seed,
        shared_prefix_len=args.shared_prefix_len,
        prefix_groups=args.prefix_groups,
        prefix_churn_rate=args.prefix_churn_rate,
        trace_path=args.trace_path,
    )
    slo = SLOConfig(
        ttft_seconds=_milliseconds_to_seconds(args.slo_ttft_ms),
        tpot_seconds=_milliseconds_to_seconds(args.slo_tpot_ms),
        e2e_seconds=_milliseconds_to_seconds(args.slo_e2e_ms),
    )
    return BenchmarkConfig(
        url=args.url,
        mode=args.mode,
        model_name=args.model_name,
        backend_name=args.backend_name,
        temperature=args.temperature,
        stream=args.stream,
        workload=workload,
        concurrency=args.concurrency,
        max_concurrency=args.max_concurrency,
        num_requests=args.num_requests,
        duration=args.duration,
        request_rate=args.request_rate,
        arrival_distribution=args.arrival_distribution,
        warmup_requests=args.warmup_requests,
        warmup_duration=args.warmup_duration,
        stabilization_seconds=args.stabilization_seconds,
        timeout_seconds=args.timeout_seconds,
        drain_timeout_seconds=args.drain_timeout_seconds,
        token_timestamps=args.token_timestamps,
        max_result_size_mb=args.max_result_size_mb,
        slo=slo,
        server_config=args.server_config,
        results_root=RESULTS_ROOT,
        observe_gpu_ids=_parse_gpu_ids(args.observe_gpu_ids),
        observation_interval_seconds=args.observation_interval_seconds,
        runtime_metadata_path=args.runtime_metadata_path,
        worker_id_hint=args.worker_id_hint,
    )


def main(argv: list[str] | None = None) -> int:
    try:
        args = parse_args(argv)
        tokenizer = create_tokenizer(args.tokenizer)
        config = config_from_args(args)
        config.validate()
        result = asyncio.run(run_benchmark(config, tokenizer))
    except (ValueError, TokenizerLoadError) as exc:
        print(f"benchmark configuration error: {exc}")
        return 2
    except KeyboardInterrupt:
        print("benchmark interrupted")
        return 130

    traffic = result.summary["traffic"]
    print(f"run_id: {result.run_id}")
    print(f"results: {result.run_directory}")
    print(f"successful_requests: {traffic['successful_requests']}")
    print(f"completed_rps: {traffic['completed_rps']}")
    return 0


def _milliseconds_to_seconds(value: float | None) -> float | None:
    if value is None:
        return None
    if value <= 0:
        raise ValueError("SLO values must be greater than 0")
    return value / 1000.0


def _parse_gpu_ids(value: str) -> tuple[int, ...]:
    if not value:
        return ()
    try:
        return tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as exc:
        raise ValueError("--observe-gpu-ids must be a comma-separated integer list") from exc


if __name__ == "__main__":
    raise SystemExit(main())
