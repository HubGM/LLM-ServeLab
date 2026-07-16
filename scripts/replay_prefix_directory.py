#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from servelab.prefix.replay import replay_suite


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Replay a trace through the Prefix Directory")
    parser.add_argument("--config", required=True)
    parser.add_argument("--trace-jsonl")
    parser.add_argument("--scenario")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--max-blocks", type=int)
    parser.add_argument("--ttl-seconds", type=float)
    parser.add_argument("--restart-at", type=int)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


async def run(args: argparse.Namespace) -> dict[str, Any]:
    with Path(args.config).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    if args.scenario:
        config["scenario"] = args.scenario
    if args.seed is not None:
        config["seed"] = args.seed
    directory = config.setdefault("directory", {})
    if args.max_blocks is not None:
        directory["max_blocks"] = args.max_blocks
    if args.ttl_seconds is not None:
        directory["ttl_seconds"] = args.ttl_seconds
    if args.restart_at is not None:
        config["restart_at"] = args.restart_at
    scenarios = config.pop("scenarios", None)
    if scenarios is None:
        return await replay_suite(config, trace_path=args.trace_jsonl)
    summaries = []
    for scenario_override in scenarios:
        scenario_config = _deep_merge(config, scenario_override)
        summaries.append(await replay_suite(scenario_config, trace_path=args.trace_jsonl))
    return {
        "schema_version": "servelab-prefix-replay-suite-v1",
        "scenarios": summaries,
    }


def main() -> None:
    args = parse_args()
    summary = asyncio.run(run(args))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(output)
    print(
        json.dumps(
            {
                "output": str(output),
                "scenario_count": len(summary.get("scenarios", [summary])),
            }
        )
    )


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


if __name__ == "__main__":
    main()
