"""Evaluate a fine-tuned sequence-classification checkpoint on the test split of its task.

    uv run python scripts/evaluate/sequence_classification.py \
      --model <fine-tuned checkpoint> --tasks IronITA --results-dir results

A checkpoint is trained for one task and can only be scored on it: pass that task. Results
are cached per model/task. Use --overwrite-strategy always after changing settings.
--limit runs a smoke test without reading or writing cache.
"""

import argparse
import json
from pathlib import Path

import yaml


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--revision", help="Model/tokenizer Hub revision; recorded as metadata only"
    )
    parser.add_argument(
        "--tasks", nargs="+", required=True, help="Registered task names"
    )
    parser.add_argument("--split", default="test")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--overwrite-strategy",
        choices=("only-missing", "always"),
        default="only-missing",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--limit", type=int, help="Evaluate at most N examples per task without caching"
    )
    args = parser.parse_args()
    # A run of scripts/train/sequence_classification.py says which task it was trained for.
    # (next to the run's checkpoint-N folders, or in the model folder itself).
    model = Path(args.model)
    saved = next(
        (
            f
            for f in (model / "config.yaml", model.parent / "config.yaml")
            if f.exists()
        ),
        None,
    )
    if saved:
        trained = yaml.safe_load(saved.read_text())["dataset"]["name"]
        assert args.tasks == [trained], (
            f"{args.model} was trained on {trained}, not {args.tasks}"
        )
    return args


def main():
    args = parse_args()
    from lm_toolkit import evaluate
    from lm_toolkit.tasks.sequence_classification import build_tasks

    results = evaluate(
        model=args.model,
        tasks=build_tasks({"tasks": args.tasks, "split": args.split}),
        backend=None,
        benchmark="sequence_classification",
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
    print(json.dumps({r["metadata"]["task"]: r["scores"] for r in results}, indent=2))


if __name__ == "__main__":
    main()
