"""Evaluation-only sequence-classification benchmarks using the shared model/task result cache."""

import json
from pathlib import Path

from lm_toolkit.cache import ResultCache
from lm_toolkit.tasks.sequence_classification.base import SequenceClassificationTask


def predict_labels(
    model, tokenizer, dataset, text_columns, batch_size, max_length, device
):
    import torch

    predictions = []
    for start in range(0, len(dataset), batch_size):
        batch = dataset[start : start + batch_size]
        inputs = tokenizer(
            *[batch[column] for column in text_columns],
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            ids = model(**inputs).logits.argmax(dim=-1).tolist()
        predictions += [model.config.id2label[i] for i in ids]
    return predictions


def load_model(model_name, revision, device):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
    model, loading = AutoModelForSequenceClassification.from_pretrained(
        model_name, revision=revision, output_loading_info=True
    )
    assert not (loading.get("missing_keys") or loading.get("mismatched_keys")), (
        "Checkpoint is incomplete; evaluation requires an already trained classification head"
    )
    return model.to(device).eval(), tokenizer


def evaluate_sequence_classification(
    model: str,
    tasks: list[SequenceClassificationTask],
    results_dir: str | Path = "results",
    overwrite_strategy: str = "only-missing",
    revision: str | None = None,
    batch_size: int = 32,
    max_length: int = 128,
    device: str = "cpu",
    limit: int | None = None,
) -> list[dict]:
    """Cache one successful result per model/task; settings are metadata only.

    Use `always` after changing the checkpoint, split, or inference settings.
    Limited runs bypass cache reads and writes. The model is loaded lazily, once,
    so an entirely cached run loads neither model weights nor task datasets.
    """
    assert overwrite_strategy in ("only-missing", "always")
    assert batch_size >= 1 and max_length >= 3 and (limit is None or limit >= 1)
    names = [task.metadata.name for task in tasks]
    assert len(set(names)) == len(names), "Each task must appear only once"

    cache = ResultCache(results_dir, benchmark="sequence_classification")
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
            loaded_model, tokenizer = load_model(model, revision, device)
        task.load_data()
        dataset = (
            task.dataset
            if limit is None
            else task.dataset.select(range(min(limit, len(task.dataset))))
        )
        head = set(loaded_model.config.id2label.values())
        assert head == set(task.labels), (
            f"{name}: the checkpoint predicts {sorted(head)}, the task has {sorted(task.labels)}"
        )

        print(f"{name}: running {len(dataset)} examples...")
        predictions = predict_labels(
            loaded_model,
            tokenizer,
            dataset,
            task.text_columns,
            batch_size,
            max_length,
            device,
        )
        result = {
            "metadata": {
                **task.metadata.model_dump(mode="json"),
                "model": model,
                "task": name,
                "benchmark": "sequence_classification",
                "model_revision": getattr(loaded_model.config, "_commit_hash", None)
                or revision,
                "requested_revision": revision,
                "split": task.split,
                "max_length": max_length,
                "batch_size": batch_size,
                "device": device,
                "limit": limit,
                "num_examples": len(dataset),
            },
            "scores": task.score_labels(dataset["label"], predictions),
        }
        if limit is None:
            print(f"{name}: saved ({cache.save_result(result, model, name)})")
        results.append(result)
    return results
