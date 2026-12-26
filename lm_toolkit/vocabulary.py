"""Vocabulary selection and BPE reduction for Load What You Need.

No tokenizer is trained: retained pieces keep their original embeddings and
merge order. Fast BPE, WordPiece and Unigram tokenizers are supported.
"""

import copy
import json
import re
from collections import Counter, defaultdict


EMOJI = re.compile(
    "[\U0001f000-\U0001faff\u2600-\u27bf\u2b00-\u2bff\u2300-\u23ff\u2190-\u21ff"
    "\u2900-\u297f\u3030\u303d\u3297\u3299\u00a9\u00ae\u203c\u2049\u2122\u2139"
    "\ufe0f\u200d\u20e3]"
)


def is_emoji_token(tokenizer, token_id):
    """True if the token's text is made only of emoji and pictographic symbols."""
    text = tokenizer.decode([token_id]).strip()
    return bool(text) and all(EMOJI.match(char) for char in text)


def load_texts(cfg):
    """The text rows of a dataset config, as `(iterator of strings, row count or None)`.

    Keys of `cfg`: `dataset`, `dataset_config`, `dataset_revision`, `split` (default
    "train") and `text_column` (default "text"). Without `blocks_per_file` the dataset
    is streamed in its own order. With it, the dataset's parquet files are listed under
    `file_prefix` (default `<dataset_config>/<split>-`) and `blocks_per_file` random row groups (blocks of
    consecutive rows, drawn with `seed`) are read from each file, reading only the text
    column. This gives a spread-out sample of a dataset whose files are sorted (by
    forum, for example), where its first rows would not be representative.
    """
    column = cfg.get("text_column", "text")
    split = cfg.get("split", "train")
    if cfg.get("blocks_per_file"):
        texts = _sample_blocks(cfg, column, split)
        return iter(texts), len(texts)

    from datasets import load_dataset

    rows = load_dataset(
        cfg["dataset"],
        name=cfg.get("dataset_config"),
        revision=cfg.get("dataset_revision"),
        split=split,
        streaming=True,
    )
    splits = rows.info.splits
    n_rows = splits[split].num_examples if splits and split in splits else None
    return (row[column] for row in rows), n_rows


def _sample_blocks(cfg, column, split):
    import random
    from concurrent.futures import ThreadPoolExecutor

    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, HfFileSystem
    from tqdm import tqdm

    dataset, revision = cfg["dataset"], cfg.get("dataset_revision")
    prefix = cfg.get("file_prefix") or f"{cfg['dataset_config']}/{split}-"
    files = sorted(
        f
        for f in HfApi().list_repo_files(
            dataset, repo_type="dataset", revision=revision
        )
        if f.startswith(prefix) and f.endswith(".parquet")
    )
    assert files, f"No parquet files named {prefix}*.parquet in {dataset}"
    root = f"datasets/{dataset}" + (f"@{revision}" if revision else "")
    fs = HfFileSystem()

    def read(path):
        # A generator per file keeps the choice independent of the thread order.
        rng = random.Random(f"{cfg.get('seed', 0)}-{path}")
        with fs.open(f"{root}/{path}", "rb") as handle:
            parquet = pq.ParquetFile(handle)
            n = parquet.metadata.num_row_groups
            blocks = rng.sample(range(n), min(cfg["blocks_per_file"], n))
            tables = [parquet.read_row_group(b, columns=[column]) for b in blocks]
        return [t for table in tables for t in table.column(column).to_pylist() if t]

    with ThreadPoolExecutor(cfg.get("workers", 16)) as pool:
        per_file = list(
            tqdm(
                pool.map(read, files),
                total=len(files),
                desc="Reading blocks",
                unit=" files",
            )
        )
    return [text for texts in per_file for text in texts]


def count_paragraphs(tokenizer, paragraphs, batch_size=64, max_paragraphs=None):
    if batch_size < 1 or (max_paragraphs is not None and max_paragraphs < 1):
        raise ValueError("Batch size and paragraph limit must be positive")
    counts = Counter()
    total = 0
    batch = []

    def consume(texts):
        encoded = tokenizer(
            texts, add_special_tokens=False, truncation=False, padding=False
        )
        for ids in encoded["input_ids"]:
            counts.update(set(ids))

    for paragraph in paragraphs:
        if not isinstance(paragraph, str):
            raise ValueError("The text column must contain strings")
        if not paragraph.strip():
            continue
        batch.append(paragraph)
        total += 1
        if len(batch) == batch_size:
            consume(batch)
            batch.clear()
        if max_paragraphs is not None and total >= max_paragraphs:
            break
    if batch:
        consume(batch)
    if not total:
        raise ValueError("No nonempty paragraphs found")
    return dict(sorted(counts.items())), total


def special_config_ids(config):
    ids = set()
    for key, value in config.to_dict().items():
        if key.endswith(("_token_id", "_token_ids")) and value is not None:
            ids.update(value if isinstance(value, (list, tuple)) else [value])
    return ids


def _remap_processor(processor, mapping):
    if processor is None:
        return
    kind = processor["type"]
    if kind == "TemplateProcessing":
        for token in processor["special_tokens"].values():
            token["ids"] = [mapping[i] for i in token["ids"]]
    elif kind in ("BertProcessing", "RobertaProcessing"):
        for key in ("cls", "sep"):
            processor[key][1] = mapping[processor[key][1]]
    elif kind == "Sequence":
        for child in processor["processors"]:
            _remap_processor(child, mapping)
    elif kind != "ByteLevel":
        raise ValueError(f"Unsupported tokenizer post-processor: {kind}")


def reduce_tokenizer(tokenizer, selected_ids, required_ids=()):
    """Keep only some vocabulary pieces of a fast BPE, WordPiece or Unigram tokenizer.

    Besides the selected and required IDs, every special token, every byte-fallback
    piece and, for BPE, every piece the merges need is kept. Characters whose piece is
    not selected are encoded as bytes, or as the unknown token without byte fallback.
    """
    from tokenizers import Tokenizer

    assert tokenizer.is_fast, "A fast tokenizer is required"
    state = json.loads(tokenizer.backend_tokenizer.to_str())
    model = state["model"]
    kind = model["type"]
    assert kind in ("BPE", "WordPiece", "Unigram"), f"Unsupported tokenizer: {kind}"
    assert not (
        kind == "BPE"
        and (
            model.get("dropout")
            or model.get("continuing_subword_prefix")
            or model.get("end_of_word_suffix")
        )
    ), "BPE dropout and subword affixes are not supported"
    vocab = tokenizer.get_vocab()
    inverse = {i: token for token, i in vocab.items()}
    assert len(inverse) == len(vocab), "Tokenizer vocabulary contains duplicate IDs"
    keep_ids = set(selected_ids) | set(required_ids) | set(tokenizer.all_special_ids)
    keep_ids.update(token["id"] for token in state["added_tokens"])
    if state.get("padding"):
        keep_ids.add(state["padding"]["pad_id"])
    if model.get("unk_token"):
        keep_ids.add(vocab[model["unk_token"]])
    if model.get("unk_id") is not None:
        keep_ids.add(model["unk_id"])
    # Keep the byte pieces (a few hundred), so that a character whose own piece was
    # dropped is still encoded as bytes instead of being lost: the `<0xNN>` fallback
    # pieces, or, for a byte-level BPE, its one-character base pieces.
    byte_level = "ByteLevel" in json.dumps(state.get("pre_tokenizer"))
    keep_ids.update(
        i
        for token, i in vocab.items()
        if re.fullmatch(r"<0x[0-9A-Fa-f]{2}>", token)
        or (byte_level and len(token) == 1)
    )

    # Post-processors may refer to tokens not marked special in tokenizer config.
    def processor_ids(processor):
        if not processor:
            return
        kind = processor["type"]
        if kind == "TemplateProcessing":
            for value in processor["special_tokens"].values():
                keep_ids.update(value["ids"])
        elif kind in ("BertProcessing", "RobertaProcessing"):
            keep_ids.update(processor[key][1] for key in ("cls", "sep"))
        elif kind == "Sequence":
            for child in processor["processors"]:
                processor_ids(child)

    processor_ids(state.get("post_processor"))
    missing = keep_ids - inverse.keys()
    assert not missing, f"Required IDs are absent from tokenizer: {sorted(missing)}"
    retained = {inverse[i] for i in keep_ids}
    if kind == "BPE":
        # A merge can only be applied if its two parts and its result survive.
        merges = []
        dependencies = defaultdict(set)
        for merge in model["merges"]:
            a, b = merge.split(" ") if isinstance(merge, str) else merge
            assert all(piece in model["vocab"] for piece in (a, b, a + b)), (
                f"BPE merge references a missing piece: {merge}"
            )
            merges.append((a, b, merge))
            dependencies[a + b].update((a, b))
        pending = list(retained)
        while pending:
            for dependency in dependencies.get(pending.pop(), ()):
                if dependency not in retained:
                    retained.add(dependency)
                    pending.append(dependency)
        model["merges"] = [merge for a, b, merge in merges if a + b in retained]
    old_ids = sorted(vocab[token] for token in retained)
    mapping = {old: new for new, old in enumerate(old_ids)}
    if kind == "Unigram":  # a list of [piece, score]; the position is the ID
        model["vocab"] = [piece for piece in model["vocab"] if piece[0] in retained]
        if model.get("unk_id") is not None:
            model["unk_id"] = mapping[model["unk_id"]]
    else:
        model["vocab"] = {
            token: mapping[i]
            for token, i in model["vocab"].items()
            if token in retained
        }
    for token in state["added_tokens"]:
        token["id"] = mapping[token["id"]]
    _remap_processor(state.get("post_processor"), mapping)
    if state.get("padding"):
        state["padding"]["pad_id"] = mapping[state["padding"]["pad_id"]]
    reduced = copy.deepcopy(tokenizer)
    reduced._tokenizer = Tokenizer.from_str(json.dumps(state))
    expected = {inverse[old]: new for old, new in mapping.items()}
    assert reduced.get_vocab() == expected, (
        "Rebuilt tokenizer vocabulary differs from the ID mapping"
    )
    return reduced, old_ids


def reduce_model_embeddings(model, old_ids, keep_head=False):
    import torch

    mapping = {old: new for new, old in enumerate(old_ids)}
    if len(mapping) != len(old_ids) or not old_ids:
        raise ValueError("Retained IDs must be nonempty and unique")
    embedding = model.get_input_embeddings()
    if min(old_ids) < 0 or max(old_ids) >= embedding.num_embeddings:
        raise ValueError("Tokenizer ID is outside the model embedding matrix")
    config_ids = special_config_ids(model.config)
    if config_ids - mapping.keys():
        raise ValueError("A model special-token ID was removed")
    padding_idx = (
        mapping[embedding.padding_idx] if embedding.padding_idx is not None else None
    )
    index = torch.tensor(old_ids, device=embedding.weight.device)
    weights = embedding.weight.detach().index_select(0, index).clone()
    replacement = torch.nn.Embedding(
        len(old_ids),
        embedding.embedding_dim,
        padding_idx=padding_idx,
        _weight=weights,
    )
    replacement.weight.requires_grad_(embedding.weight.requires_grad)
    decoder = model.get_output_embeddings() if keep_head else None
    if keep_head and not isinstance(decoder, torch.nn.Linear):
        raise ValueError("Expected a linear language-model decoder")
    if decoder is not None:
        output = torch.nn.Linear(
            decoder.in_features,
            len(old_ids),
            bias=decoder.bias is not None,
            device=decoder.weight.device,
            dtype=decoder.weight.dtype,
        )
        with torch.no_grad():
            output.weight.copy_(
                decoder.weight.index_select(0, index.to(decoder.weight.device))
            )
            if decoder.bias is not None:
                output.bias.copy_(
                    decoder.bias.index_select(0, index.to(decoder.bias.device))
                )
        model.set_output_embeddings(output)
    model.set_input_embeddings(replacement)
    model.config.vocab_size = len(old_ids)
    for key, value in model.config.to_dict().items():
        if key.endswith(("_token_id", "_token_ids")) and value is not None:
            setattr(
                model.config,
                key,
                [mapping[i] for i in value]
                if isinstance(value, (list, tuple))
                else mapping[value],
            )
    if keep_head:
        model.tie_weights()
    return mapping
