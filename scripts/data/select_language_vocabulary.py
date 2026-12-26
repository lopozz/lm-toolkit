"""Select Language Vocabulary using paragraph frequency, without training.

Counts, for each token ID, the nonempty paragraphs containing it (at most once
per paragraph). Each nonempty line of a text row is a paragraph. Dataset, split,
text column and optional block sampling (see lm_toolkit.vocabulary.load_texts) come
from the dataset config. The frequency threshold is applied
later, by scripts/export/load_what_you_need.py.

    uv run python scripts/data/select_language_vocabulary.py \
      --model jhu-clsp/mmBERT-base \
      --config-path configs/ds/text/wikipedia-ita.yml

Writes outputs/vocabulary/mmBERT-base-wikipedia-ita.json unless --output is given.

Choose a representative corpus distinct from your evaluation data.
Reference: https://aclanthology.org/2020.sustainlp-1.16/
"""

import argparse
import json
import os
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", help="Model/tokenizer Hub revision")
    parser.add_argument(
        "--config-path", type=Path, default=Path("configs/ds/text/wikipedia-ita.yml")
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Default: outputs/vocabulary/<model>-<config name>.json",
    )
    parser.add_argument("--max-paragraphs", type=int)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.output is None:
        name = f"{Path(args.model).name}-{args.config_path.stem}.json"
        args.output = Path("outputs/vocabs") / name
    assert not args.output.exists(), "Output already exists; choose a new output file"
    return args


def main():
    args = parse_args()

    import yaml
    from tqdm import tqdm
    from transformers import AutoTokenizer
    from lm_toolkit.vocabulary import count_paragraphs, load_texts

    cfg = yaml.safe_load(args.config_path.read_text(encoding="utf-8"))

    model = str(Path(args.model).resolve()) if Path(args.model).is_dir() else args.model
    tokenizer = AutoTokenizer.from_pretrained(
        model, revision=args.revision, use_fast=True
    )
    texts, n_rows = load_texts(cfg)
    if args.max_paragraphs is None:
        # The whole dataset is read: its row count gives a real progress bar and the
        # time left. A line count has no known total.
        texts = tqdm(texts, total=n_rows, desc="Counting rows", unit=" rows")
    lines = (line for text in texts for line in text.splitlines())
    if args.max_paragraphs is not None:
        lines = tqdm(
            lines, total=args.max_paragraphs, desc="Counting lines", unit=" lines"
        )
    counts, total = count_paragraphs(
        tokenizer, lines, args.batch_size, args.max_paragraphs
    )

    stats = {
        "model": model,
        "model_revision": args.revision,
        "vocabulary_size": len(tokenizer),
        "corpus": cfg,
        "paragraphs": total,
        "counts": dict(sorted(counts.items(), key=lambda item: (-item[1], item[0]))),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Counted {total:,} paragraphs; {len(counts):,}/{len(tokenizer):,} tokens seen."
    )
    print(f"Saved {args.output}", flush=True)
    # Finalizing the half-read parquet stream aborts Python (an Arrow thread bug),
    # so skip the shutdown now that everything is written.
    os._exit(0)


if __name__ == "__main__":
    main()
