"""Shared interface for sequence-classification tasks read from files on the Hub."""

import re
from collections.abc import Sequence
from typing import ClassVar, Literal

from datasets import Dataset, load_dataset
from mteb.abstasks.task_metadata import TaskMetadata
from sklearn.metrics import accuracy_score, f1_score

LOADERS = {"tsv": ("csv", {"delimiter": "\t"}), "jsonl": ("json", {})}
UINAUIL_PATH = "RiTA-nlp/UINAUIL"
UINAUIL_REVISION = "f3addd734606b6810ddcb23146f01fee7ae96f71"


class SequenceClassificationTask:
    """One pinned split of a text (or text-pair) classification dataset.

    A task class sets its `metadata` (the dataset repo and a pinned revision), the `files`
    of its splits, the `text_columns` fed to the tokenizer, the `label_columns` whose values,
    joined, make the label ("1" for irony, "10" for SENTIPOLC: positive 1, negative 0), the
    `labels` and the `metric`. `score_labels` returns the accuracy, the macro F1 and `score`,
    the main metric: the macro F1, or for SENTIPOLC the official Evalita 2016 one, the mean of
    the positive and the negative binary macro F1.
    """

    metadata: ClassVar[TaskMetadata]
    files: ClassVar[dict[str, str]]
    text_columns: ClassVar[tuple[str, ...]]
    label_columns: ClassVar[tuple[str, ...]]
    labels: ClassVar[tuple[str, ...]]
    metric: ClassVar[Literal["macro_f1", "sentipolc"]]

    def __init__(self, split: str = "test"):
        assert split in self.files, f"{self.metadata.name} has no {split!r} split"
        revision = self.metadata.dataset["revision"]
        assert re.fullmatch(r"[0-9a-f]{40}", revision), (
            f"{self.metadata.name}: pin the dataset `revision` to a commit"
        )
        self.split = split
        self.dataset: Dataset | None = None

    @property
    def data_file(self) -> str:
        source = self.metadata.dataset
        return f"hf://datasets/{source['path']}@{source['revision']}/{self.files[self.split]}"

    def load_data(self) -> None:
        if self.dataset is not None:
            return
        loader, options = LOADERS[self.files[self.split].rsplit(".", 1)[1]]
        data = load_dataset(
            loader, data_files={self.split: self.data_file}, split=self.split, **options
        )
        data = data.map(
            lambda row: {"label": "".join(str(row[c]) for c in self.label_columns)}
        )
        unknown = set(data["label"]) - set(self.labels)
        assert not unknown, f"{self.data_file} has unknown labels: {sorted(unknown)}"
        self.dataset = data

    def splits(self) -> tuple[Dataset, Dataset]:
        """The train and the test rows."""
        rows = []
        for split in ("train", "test"):
            task = type(self)(split=split)
            task.load_data()
            rows.append(task.dataset)
        return rows[0], rows[1]

    @classmethod
    def score_labels(cls, gold: Sequence[str], predicted: Sequence[str]) -> dict:
        result = {
            "accuracy": float(accuracy_score(gold, predicted)),
            "macro_f1": float(f1_score(gold, predicted, average="macro")),
        }
        if cls.metric == "sentipolc":
            result["score"] = (
                sum(
                    f1_score(
                        [g[i] for g in gold], [p[i] for p in predicted], average="macro"
                    )
                    for i in (0, 1)
                )
                / 2
            )
        else:
            result["score"] = result["macro_f1"]
        result["total"] = len(gold)
        return result

    def score(self, predictions: Sequence[str]) -> dict:
        assert self.dataset is not None, "Load the task data before scoring"
        assert len(predictions) == len(self.dataset), "Expected one label per example"
        assert not set(predictions) - set(self.labels), (
            "Predictions must be task labels"
        )
        return self.score_labels(self.dataset["label"], predictions)
