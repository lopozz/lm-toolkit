"""Load What You Need: Smaller Versions of Multilingual BERT

Multilingual Transformer models devote a substantial share of their
parameters to vocabulary embeddings. When deployment targets only a subset
of languages, reducing this vocabulary can shrink the model while retaining
the pretrained weights for the selected tokens.

Abdaoui et al. select vocabulary items from target-language corpora and
evaluate the resulting smaller multilingual BERT models on XNLI. They report
comparable performance with up to 45% fewer parameters. These findings
concern the paper's models and experiments; this adaptation requires its
own downstream evaluation.

Reference:
    Amine Abdaoui, Camille Pradel, and Gregoire Sigel. 2020.
    Load What You Need: Smaller Versions of Multilingual BERT.
    Proceedings of SustaiNLP: Workshop on Simple and Efficient Natural Language
    Processing, pages 119–123.
    https://aclanthology.org/2020.sustainlp-1.16/
    Paper: https://aclanthology.org/2020.sustainlp-1.16.pdf

This script:
Adapts vocabulary reduction to Hugging Face checkpoints (encoders such as
mmBERT, BERT or XLM-R, and decoder-only models) with a fast BPE, WordPiece or
Unigram tokenizer, using paragraph-frequency statistics.

The export contains a matching model and tokenizer with remapped token IDs.
The base model is exported by default; --keep-head also reduces the language-model
head (masked-LM or causal-LM) and bias, preserving weight tying. The vocabulary and
parameter reduction is printed before the model is validated and saved.

--token-stats takes one or more counts files (one per corpus, all counted with the
same model). A token is kept if it reaches the threshold in at least one of them.

Original implementation:
    https://github.com/Geotrend-research/smaller-transformers

Example:
    uv run python scripts/export/load_what_you_need.py \
      --model jhu-clsp/mmBERT-base \
      --token-stats outputs/vocabulary/mmBERT-base-wikipedia-ita.json \
      --output models/mmbert-base-ita-reduced

"""

import json
import shutil
import torch
import argparse

from pathlib import Path
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForMaskedLM,
    AutoTokenizer,
)

from lm_toolkit.vocabulary import (
    is_emoji_token,
    reduce_model_embeddings,
    reduce_tokenizer,
    special_config_ids,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--token-stats",
        type=Path,
        nargs="+",
        required=True,
        help="One or more counts files from select_language_vocabulary.py, merged",
    )
    parser.add_argument(
        "--min-paragraph-frequency",
        type=float,
        default=0.00005,
        help="Keep tokens in at least this fraction of paragraphs",
    )
    parser.add_argument(
        "--min-emoji-frequency",
        type=float,
        help="A lower threshold for emoji tokens only (default: the same as the rest)",
    )
    parser.add_argument("--keep-head", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace an existing model folder"
    )
    args = parser.parse_args()
    assert args.min_emoji_frequency is None or (
        0 <= args.min_emoji_frequency <= args.min_paragraph_frequency
    ), "min-emoji-frequency must be between 0 and min-paragraph-frequency"
    assert 0 <= args.min_paragraph_frequency <= 1, (
        "min-paragraph-frequency must be a fraction between 0 and 1"
    )
    assert args.overwrite or not args.output.exists(), (
        "Output already exists; choose a new directory or pass --overwrite"
    )
    return args


def main():
    args = parse_args()

    stats = [json.loads(path.read_text()) for path in args.token_stats]
    model_name = (
        str(Path(args.model).resolve()) if Path(args.model).is_dir() else args.model
    )
    revision = stats[0]["model_revision"]
    assert all(
        s["model"] == model_name and s["model_revision"] == revision for s in stats
    ), "Statistics were collected for a different source model or revision"
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, revision=revision, use_fast=True
    )
    # Merge the corpora: a token's frequency is the largest share of paragraphs it
    # reaches in any one of them, so a token that is common in one corpus is kept
    # and a large corpus cannot hide a smaller one.
    frequency = {}
    for s in stats:
        for i, n in s["counts"].items():
            frequency[int(i)] = max(frequency.get(int(i), 0), n / s["paragraphs"])
    assert set(frequency) <= set(tokenizer.get_vocab().values()), (
        "Statistics contain IDs outside the tokenizer"
    )
    selected = [i for i, f in frequency.items() if f >= args.min_paragraph_frequency]
    if args.min_emoji_frequency is not None:
        emoji = [
            i
            for i, f in frequency.items()
            if args.min_emoji_frequency <= f < args.min_paragraph_frequency
            and is_emoji_token(tokenizer, i)
        ]
        selected += emoji
        print(f"Emoji tokens added by the lower threshold: {len(emoji):,}")
    config = AutoConfig.from_pretrained(model_name, revision=revision)
    reduced, old_ids = reduce_tokenizer(tokenizer, selected, special_config_ids(config))
    assert len(old_ids) < config.vocab_size, (
        "Selection does not reduce the model vocabulary; increase the threshold"
    )

    head_class = (
        AutoModelForCausalLM
        if config.architectures[0].endswith("ForCausalLM")
        else AutoModelForMaskedLM
    )
    model_class = head_class if args.keep_head else AutoModel
    model = model_class.from_pretrained(
        model_name, revision=revision, config=config, attn_implementation="eager"
    ).eval()
    original_parameters = model.num_parameters()
    # Reference output for a few ordinary tokens, compared after the reduction.
    special = set(tokenizer.all_special_ids) | special_config_ids(config)
    probe_ids = [i for i in old_ids if i not in special][:8]
    assert probe_ids, "No non-special tokens available for validation"
    inputs = torch.tensor([probe_ids])
    with torch.inference_mode():
        expected = model.base_model(input_ids=inputs).last_hidden_state.clone()
    mapping = reduce_model_embeddings(model, old_ids, args.keep_head)
    reduced_parameters = model.num_parameters()

    print(
        f"\nVocabulary: {config.vocab_size:,} -> {len(old_ids):,} tokens "
        f"({1 - len(old_ids) / config.vocab_size:.1%} fewer)\n"
        f"Parameters: {original_parameters:,} -> {reduced_parameters:,} "
        f"({1 - reduced_parameters / original_parameters:.1%} fewer)\n"
        f"Output: {args.output}"
    )
    if args.output.exists():  # only now, so a failed run keeps the old export
        assert (args.output / "config.json").exists(), (
            "Refusing to overwrite a folder that is not a model export"
        )
        shutil.rmtree(args.output)
    args.output.mkdir(parents=True)
    model.save_pretrained(args.output)
    reduced.save_pretrained(args.output)
    loaded = model_class.from_pretrained(
        args.output, attn_implementation="eager"
    ).eval()
    assert loaded.get_input_embeddings().num_embeddings == len(
        AutoTokenizer.from_pretrained(args.output)
    ), "Reloaded model and tokenizer have different vocabulary sizes"
    with torch.inference_mode():
        actual = loaded.base_model(
            input_ids=torch.tensor([[mapping[i] for i in probe_ids]])
        ).last_hidden_state
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
    print(f"Validated model and tokenizer saved to {args.output}")


if __name__ == "__main__":
    main()
