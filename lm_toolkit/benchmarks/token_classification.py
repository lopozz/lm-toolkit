"""Evaluation-only token-classification benchmarks (POS, events) using the shared
model/task result cache."""

import json
from copy import copy
from pathlib import Path

from lm_toolkit.cache import ResultCache
from lm_toolkit.tasks.token_classification.base import pretokenized


def predict_words(model, tokenizer, dataset, batch_size, max_length, device):
    import torch

    predictions = []
    for start in range(0, len(dataset), batch_size):
        words = dataset[start : start + batch_size]["tokens"]
        encoded = tokenizer(
            pretokenized(tokenizer, words),
            is_split_into_words=True,
            truncation=True,
            max_length=max_length,
            return_overflowing_tokens=True,
            padding=True,
            return_tensors="pt",
        )
        mapping = encoded.pop("overflow_to_sample_mapping").tolist()
        labels = [[None] * len(sentence) for sentence in words]
        for offset in range(0, len(mapping), batch_size):
            inputs = {
                key: value[offset : offset + batch_size].to(device)
                for key, value in encoded.items()
            }
            with torch.inference_mode():
                ids = model(**inputs).logits.argmax(dim=-1).cpu().tolist()
            for index, predicted in enumerate(ids, start=offset):
                row = labels[mapping[index]]
                for word_id, label_id in zip(
                    encoded.word_ids(batch_index=index), predicted, strict=True
                ):
                    if word_id is not None and row[word_id] is None:
                        row[word_id] = model.config.id2label[label_id]
        if any(label is None for sentence in labels for label in sentence):
            raise ValueError("Tokenizer did not produce a prediction for every word")
        predictions.extend(labels)
    return predictions


def load_model(model_name, revision, max_length, device):
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_name, revision=revision, use_fast=True
    )
    if not tokenizer.is_fast:
        raise ValueError("A fast tokenizer is required for word alignment")
    model, loading = AutoModelForTokenClassification.from_pretrained(
        model_name, revision=revision, output_loading_info=True
    )
    if loading.get("missing_keys") or loading.get("mismatched_keys"):
        raise ValueError(
            "Checkpoint is incomplete; evaluation requires an already trained head"
        )
    limits = [
        value
        for value in (
            tokenizer.model_max_length,
            getattr(model.config, "max_position_embeddings", None),
        )
        if isinstance(value, int) and value > 0
    ]
    if limits and max_length > min(limits):
        raise ValueError(f"max-length exceeds the model/tokenizer limit: {min(limits)}")
    model.to(device).eval()
    return model, tokenizer


def evaluate_token_classification(
    model: str,
    tasks: list,
    results_dir: str | Path = "results",
    overwrite_strategy: str = "only-missing",
    revision: str | None = None,
    batch_size: int = 16,
    max_length: int = 512,
    device: str = "cpu",
    limit: int | None = None,
) -> list[dict]:
    """Cache one successful result per model/task; settings are metadata only.

    Use `always` after changing the checkpoint, split, or inference settings.
    Limited runs bypass cache reads and writes. The model is loaded lazily, once,
    so an entirely cached run loads neither model weights nor task datasets.
    """
    if overwrite_strategy not in ("only-missing", "always"):
        raise ValueError("overwrite_strategy must be 'only-missing' or 'always'")
    if batch_size < 1 or max_length < 3:
        raise ValueError("batch_size must be positive and max_length at least 3")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    names = [task.metadata.name for task in tasks]
    if len(set(names)) != len(names):
        raise ValueError("Each task must appear only once per evaluation")

    cache = ResultCache(results_dir, benchmark="token_classification")
    loaded_model = tokenizer = None
    results = []
    for task in tasks:
        name = task.metadata.name
        if (
            limit is None
            and overwrite_strategy == "only-missing"
            and cache.has_result(model, name)
        ):
            path = cache.result_path(model, name)
            results.append(json.loads(path.read_text(encoding="utf-8")))
            print(f"{name}: cached ({path})")
            continue

        if loaded_model is None:
            loaded_model, tokenizer = load_model(model, revision, max_length, device)
        task.load_data()
        run_task = task
        if limit is not None:
            run_task = copy(task)
            run_task.dataset = task.dataset.select(range(min(limit, len(task.dataset))))
        if not len(run_task.dataset):
            raise ValueError(f"{name}: cannot evaluate an empty dataset")
        observed = {label for row in run_task.dataset["labels"] for label in row}
        observed -= set(task.ignored)
        label_names = set(loaded_model.config.id2label.values())
        if unknown := label_names - set(task.labels):
            raise ValueError(
                f"Checkpoint id2label contains invalid label names: {sorted(unknown)}"
            )
        if missing := observed - label_names:
            raise ValueError(
                f"Checkpoint cannot predict {name} labels: {sorted(missing)}"
            )

        print(f"{name}: running {len(run_task.dataset)} sentences...")
        predictions = predict_words(
            loaded_model, tokenizer, run_task.dataset, batch_size, max_length, device
        )
        task_metadata = task.metadata.model_dump(mode="json")
        result = {
            "metadata": {
                **task_metadata,
                "model": model,
                "task": name,
                "benchmark": "token_classification",
                "model_revision": getattr(loaded_model.config, "_commit_hash", None)
                or revision,
                "requested_revision": revision,
                "split": task.split,
                "max_length": max_length,
                "batch_size": batch_size,
                "device": device,
                "word_aggregation": "first_subtoken",
                "limit": limit,
                "num_sentences": len(run_task.dataset),
            },
            "scores": run_task.score(predictions),
        }
        if limit is None:
            path = cache.save_result(result, model, name)
            print(f"{name}: saved ({path})")
        results.append(result)
    return results
