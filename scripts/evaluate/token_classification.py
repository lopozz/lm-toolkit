"""Evaluate an existing UPOS checkpoint without training.

    uv run python scripts/evaluate/token_classification.py \
      --model <fine-tuned-pos-checkpoint> \
      --config-path configs/ds/text/ud-pos-ita.yml --results-dir results

Results are cached per model/task. Use --overwrite-strategy always after
changing settings. --limit runs a smoke test without reading or writing cache.
"""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--revision", help="Model/tokenizer Hub revision; recorded as metadata only"
    )
    parser.add_argument(
        "--config-path", type=Path, default=Path("configs/ds/text/ud-pos-ita.yml")
    )
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--overwrite-strategy",
        choices=("only-missing", "always"),
        default="only-missing",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--limit",
        type=int,
        help="Evaluate at most N sentences per task without caching",
    )
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_length < 3:
        parser.error("batch-size must be positive and max-length must be at least 3")
    if args.limit is not None and args.limit < 1:
        parser.error("limit must be positive")

    import yaml
    from lm_toolkit import evaluate
    from lm_toolkit.tasks.token_classification import build_tasks

    tasks = build_tasks(yaml.safe_load(args.config_path.read_text()))
    results = evaluate(
        model=args.model,
        tasks=tasks,
        backend=None,
        benchmark="token_classification",
        kwargs={
            "results_dir": args.results_dir,
            "overwrite_strategy": args.overwrite_strategy,
            "revision": args.revision,
            "batch_size": args.batch_size,
            "max_length": args.max_length,
            "device": args.device,
            "limit": args.limit,
        },
    )
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
