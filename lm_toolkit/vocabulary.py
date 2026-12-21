"""Vocabulary selection and BPE reduction for Load What You Need.

No tokenizer is trained: retained pieces keep their original embeddings and
merge order. This implementation targets fast BPE tokenizers such as mmBERT's.
"""

import copy
import json
import re
from collections import Counter, defaultdict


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


def reduce_bpe_tokenizer(tokenizer, selected_ids, required_ids=()):
    from tokenizers import Tokenizer

    if not tokenizer.is_fast:
        raise ValueError("A fast tokenizer with a serialized BPE model is required")
    state = json.loads(tokenizer.backend_tokenizer.to_str())
    bpe = state["model"]
    if bpe["type"] != "BPE":
        raise ValueError(f"Expected BPE, found {bpe['type']}")
    if (
        bpe.get("dropout")
        or bpe.get("continuing_subword_prefix")
        or bpe.get("end_of_word_suffix")
    ):
        raise ValueError("BPE dropout and subword affixes are not supported")
    vocab = tokenizer.get_vocab()
    inverse = {i: token for token, i in vocab.items()}
    if len(inverse) != len(vocab):
        raise ValueError("Tokenizer vocabulary contains duplicate IDs")
    keep_ids = set(selected_ids) | set(required_ids) | set(tokenizer.all_special_ids)
    keep_ids.update(token["id"] for token in state["added_tokens"])
    if state.get("padding"):
        keep_ids.add(state["padding"]["pad_id"])
    # Keep every base character and fallback byte, including rare scripts. This
    # preserves the tokenizer's ability to represent arbitrary input text.
    keep_ids.update(
        i
        for token, i in bpe["vocab"].items()
        if len(token) == 1 or re.fullmatch(r"<0x[0-9A-Fa-f]{2}>", token)
    )
    if bpe.get("unk_token"):
        keep_ids.add(vocab[bpe["unk_token"]])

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
    if missing := keep_ids - inverse.keys():
        raise ValueError(f"Required IDs are absent from tokenizer: {sorted(missing)}")
    retained = {inverse[i] for i in keep_ids}
    required_count = len(retained)
    merges = []
    dependencies = defaultdict(set)
    for merge in bpe["merges"]:
        parts = merge.split(" ") if isinstance(merge, str) else merge
        if len(parts) != 2:
            raise ValueError(f"Invalid BPE merge: {merge}")
        a, b = parts
        if any(piece not in bpe["vocab"] for piece in (a, b, a + b)):
            raise ValueError(f"BPE merge references a missing piece: {merge}")
        merges.append((a, b, merge))
        dependencies[a + b].update((a, b))
    pending = list(retained)
    while pending:
        for dependency in dependencies.get(pending.pop(), ()):
            if dependency not in retained:
                retained.add(dependency)
                pending.append(dependency)
    old_ids = sorted(vocab[token] for token in retained)
    mapping = {old: new for new, old in enumerate(old_ids)}
    bpe["vocab"] = {
        token: mapping[i] for token, i in bpe["vocab"].items() if token in retained
    }
    bpe["merges"] = [merge for a, b, merge in merges if a + b in retained]
    for token in state["added_tokens"]:
        token["id"] = mapping[token["id"]]
    _remap_processor(state.get("post_processor"), mapping)
    if state.get("padding"):
        state["padding"]["pad_id"] = mapping[state["padding"]["pad_id"]]
    reduced = copy.deepcopy(tokenizer)
    reduced._tokenizer = Tokenizer.from_str(json.dumps(state))
    expected = {inverse[old]: new for old, new in mapping.items()}
    if reduced.get_vocab() != expected:
        raise ValueError("Rebuilt tokenizer vocabulary differs from the ID mapping")
    return (
        reduced,
        old_ids,
        {
            "original_vocabulary_size": len(vocab),
            "selected_vocabulary_size": len(set(selected_ids)),
            "selected_and_required_size": required_count,
            "merge_dependencies_added": len(retained) - required_count,
            "final_vocabulary_size": len(old_ids),
        },
    )


def reduce_model_embeddings(model, old_ids, keep_mlm_head=False):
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
    decoder = model.get_output_embeddings() if keep_mlm_head else None
    if keep_mlm_head and not isinstance(decoder, torch.nn.Linear):
        raise ValueError("Expected a linear masked-language-model decoder")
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
    if keep_mlm_head:
        model.tie_weights()
    return mapping
