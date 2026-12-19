"""
Run multi-turn conversation performance benchmarks against an
OpenAI-compatible chat endpoint (e.g. a vLLM server) using `vllm-bench`.

Each --config file is a scenario: its keys are passed straight through as
`vllm-bench` CLI flags (snake_case -> --kebab-case). See
configs/multiturn/*.yaml for examples. Pass --config multiple times to run
several scenarios in one invocation.

Requires the `vllm-bench` binary on PATH:
https://github.com/vllm-project/vllm-bench

Typical usage:

    python3 scripts/evaluate/multiturn.py \\
      --base-url http://localhost:8000/v1 \\
      --model mistralai/Ministral-3-3B-Instruct-2512 \\
      --config configs/multiturn/synthetic_fixed_turns.yaml
"""

import argparse
import json

import lm_toolkit

from lm_toolkit.backends import OpenAIBackend
from lm_toolkit.benchmarks.multiturn import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run multi-turn benchmark scenarios via vllm-bench."
    )
    parser.add_argument(
        "--base-url",
        default="http://localhost:8000/v1",
        help="OpenAI-compatible endpoint.",
    )
    parser.add_argument(
        "--api-key",
        default="EMPTY",
        help="API key sent to the OpenAI-compatible endpoint.",
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Model name served by the backend.",
    )
    parser.add_argument(
        "--config",
        required=True,
        nargs="+",
        help="One or more scenario YAML files, e.g. configs/multiturn/synthetic_fixed_turns.yaml",
    )
    parser.add_argument(
        "--output",
        help="If set, write the combined JSON results to this path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    tasks = [load_config(path) for path in args.config]
    backend = OpenAIBackend(base_url=args.base_url, api_key=args.api_key)

    results = lm_toolkit.evaluate(
        model=args.model,
        tasks=tasks,
        backend=backend,
        benchmark="multiturn",
    )

    print()
    print(json.dumps(results, indent=2, ensure_ascii=False))

    if args.output:
        with open(args.output, "w", encoding="utf-8") as file:
            json.dump(results, file, indent=2, ensure_ascii=False)

        print()
        print(f"Results written to {args.output}")


if __name__ == "__main__":
    main()
