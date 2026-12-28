"""Shared, evaluation-only interface for Universal Dependencies POS tasks."""

import json
from collections.abc import Sequence
from functools import cache
from typing import ClassVar, Literal

from datasets import Dataset, load_dataset
from mteb.abstasks.task_metadata import TaskMetadata
from sklearn.metrics import accuracy_score


UPOS_LABELS = (
    "ADJ",
    "ADP",
    "ADV",
    "AUX",
    "CCONJ",
    "DET",
    "INTJ",
    "NOUN",
    "NUM",
    "PART",
    "PRON",
    "PROPN",
    "PUNCT",
    "SCONJ",
    "SYM",
    "VERB",
    "X",
)
UD_PATH = "universal-dependencies/universal_dependencies"
UD_REVISION = "cbd383da6c09e4d79342b531a3abf92ba8f1ca47"


@cache
def marks_spaces(tokenizer) -> bool:
    """Whether the tokenizer is a byte-level BPE that marks the space before a word (the
    `Ġ` of ModernBERT) and does not add it by itself to a word it gets alone."""
    pre = json.dumps(json.loads(tokenizer.backend_tokenizer.to_str())["pre_tokenizer"])
    return '"ByteLevel"' in pre and '"add_prefix_space": false' in pre


def pretokenized(tokenizer, batch: Sequence[Sequence[str]]) -> list[list[str]]:
    """The words of sentences, ready for `tokenizer(..., is_split_into_words=True)`.

    A tokenizer that marks the space (see above) would take every word as the start of a
    text, `president` + `e` instead of `Ġpresidente`: a word it was not trained on. So each
    word gets its space back. Other tokenizers (WordPiece, SentencePiece) are not changed."""
    if not marks_spaces(tokenizer):
        return [list(words) for words in batch]
    return [[f" {word}" for word in words] for words in batch]


class TokenClassificationMetadata(TaskMetadata):
    """Extend MTEB metadata with our locally evaluated token-classification type.

    MTEB does not define this type or its evaluator. All other fields retain
    MTEB's schema and validation; this does not register a task with MTEB.
    """

    type: Literal["TokenClassification"] = "TokenClassification"

    @property
    def simplified_task_type(self) -> Literal["classification"]:
        return "classification"


class UniversalDependenciesPOS:
    """Loads one pinned treebank/split and scores one UPOS prediction per word.

    Parquet stores syntactic words in `tokens` and multiword-token/empty-node
    records separately. Only words and their `upos` labels enter evaluation.
    Accuracy is micro-averaged over all words, including punctuation, on [0, 1].
    """

    metadata: ClassVar[TaskMetadata]
    labels: ClassVar[tuple[str, ...]] = UPOS_LABELS
    ignored: ClassVar[tuple[str, ...]] = ()

    def __init__(self, split: str = "test"):
        # `eval_splits` are the splits that are scored; training also loads `train`.
        if split not in ("train", "dev", "test"):
            raise ValueError(f"Unsupported split {split!r} for {self.metadata.name}")
        self.split = split
        self.dataset: Dataset | None = None
        self.data_loaded = False

    @property
    def data_file(self) -> str:
        source = self.metadata.dataset
        return (
            f"hf://datasets/{source['path']}@{source['revision']}/"
            f"parquet/{source['name']}/{self.split}.parquet"
        )

    def load_data(self) -> None:
        if self.data_loaded:
            return
        # Explicit data_files avoids preparing other configurations or splits.
        dataset = load_dataset(
            "parquet", data_files={self.split: self.data_file}, split=self.split
        )
        self.dataset = self.normalize(dataset)
        self.data_loaded = True

    def splits(self) -> tuple[Dataset, Dataset]:
        """The train and the test rows."""
        rows = []
        for split in ("train", "test"):
            task = type(self)(split=split)
            task.load_data()
            rows.append(task.dataset)
        return rows[0], rows[1]

    def normalize(self, dataset: Dataset) -> Dataset:
        required = {"sent_id", "tokens", "upos"}
        if missing := required - set(dataset.column_names):
            raise ValueError(f"Missing columns: {sorted(missing)}")
        dataset = dataset.select_columns(["sent_id", "tokens", "upos"])
        for row in dataset:
            tokens, labels = row["tokens"], row["upos"]
            if not tokens or len(tokens) != len(labels):
                raise ValueError(f"Unaligned or empty sentence {row['sent_id']}")
            if any(not isinstance(token, str) or not token for token in tokens):
                raise ValueError(f"Invalid tokens in sentence {row['sent_id']}")
            if unknown := set(labels) - set(self.labels):
                raise ValueError(f"Invalid UPOS labels in {row['sent_id']}: {unknown}")
        return dataset.rename_columns({"sent_id": "id", "upos": "labels"})

    def score(self, predictions: Sequence[Sequence[str]]) -> dict[str, float | int]:
        if self.dataset is None:
            raise ValueError("Load the task data before scoring")
        if len(predictions) != len(self.dataset):
            raise ValueError("Expected one prediction sequence per sentence")
        for row, predicted in zip(self.dataset, predictions, strict=True):
            if len(predicted) != len(row["labels"]):
                raise ValueError(f"Expected one label per word in sentence {row['id']}")
            if set(predicted) - set(self.labels):
                raise ValueError(f"Predictions must use UPOS names for {row['id']}")
        return self.score_labels(self.dataset["labels"], predictions)

    @classmethod
    def score_labels(cls, gold, predicted) -> dict[str, float | int]:
        """Word accuracy over sentences of gold and of predicted labels."""
        gold_labels = [label for sentence in gold for label in sentence]
        predicted_labels = [label for sentence in predicted for label in sentence]
        total = len(gold_labels)
        if not total:
            raise ValueError("Cannot score an empty dataset")
        accuracy = float(accuracy_score(gold_labels, predicted_labels))
        return {
            "accuracy": accuracy,
            "correct": int(
                accuracy_score(gold_labels, predicted_labels, normalize=False)
            ),
            "total": total,
            "score": accuracy,
        }


class EventCorpus:
    """One pinned Hub dataset and split; `score` scores one label per word.

    `train_sources` keeps only the training sentences whose `source` column has one of
    these values (the original parts of the corpus); the test split is never filtered.
    """

    metadata: ClassVar[TaskMetadata]
    labels: ClassVar[tuple[str, ...]]
    ignored: ClassVar[tuple[str, ...]] = ()

    def __init__(self, split: str = "test", train_sources: Sequence[str] | None = None):
        assert split in ("train", "test"), f"Unsupported split {split!r}"
        self.split = split
        self.train_sources = list(train_sources) if train_sources else None
        self.dataset: Dataset | None = None
        self.data_loaded = False

    @property
    def data_file(self) -> str:
        source = self.metadata.dataset
        return (
            f"hf://datasets/{source['path']}@{source['revision']}/"
            f"data/{self.split}.parquet"
        )

    def load_data(self) -> None:
        if self.data_loaded:
            return
        dataset = load_dataset(
            "parquet", data_files={self.split: self.data_file}, split=self.split
        )
        if self.split == "train" and self.train_sources:
            assert set(self.train_sources) <= set(dataset["source"]), (
                f"train_sources {self.train_sources} not all in {set(dataset['source'])}"
            )
            dataset = dataset.filter(
                lambda source: source in self.train_sources, input_columns="source"
            )
        self.dataset = self.normalize(dataset)
        self.data_loaded = True

    def splits(self) -> tuple[Dataset, Dataset]:
        """The train and the test rows."""
        rows = []
        for split in ("train", "test"):
            task = type(self)(split=split, train_sources=self.train_sources)
            task.load_data()
            rows.append(task.dataset)
        return rows[0], rows[1]

    def normalize(self, dataset: Dataset) -> Dataset:
        dataset = dataset.select_columns(["id", "tokens", "labels"])
        known = set(self.labels) | set(self.ignored)
        for row in dataset:
            assert row["tokens"], f"Empty sentence {row['id']}"
            assert len(row["tokens"]) == len(row["labels"]), f"Unaligned {row['id']}"
            assert set(row["labels"]) <= known, (
                f"Unknown labels in {row['id']}: {set(row['labels']) - known}"
            )
        return dataset

    def score(self, predictions: Sequence[Sequence[str]]) -> dict[str, float | int]:
        assert self.dataset is not None, "Load the task data before scoring"
        assert len(predictions) == len(self.dataset), "One prediction per sentence"
        gold_sequences, predicted_sequences = [], []
        for row, predicted in zip(self.dataset, predictions, strict=True):
            assert len(predicted) == len(row["labels"]), (
                f"One label per word in {row['id']}"
            )
            assert set(predicted) <= set(self.labels), f"Unknown labels in {row['id']}"
            # Where the gold label is ignored, neither side counts: both become "O".
            ignore = [gold in self.ignored for gold in row["labels"]]
            gold_sequences.append(
                ["O" if skip else gold for gold, skip in zip(row["labels"], ignore)]
            )
            predicted_sequences.append(
                ["O" if skip else label for label, skip in zip(predicted, ignore)]
            )
        return self.score_labels(gold_sequences, predicted_sequences)

    @classmethod
    def score_labels(cls, gold, predicted) -> dict[str, float | int]:
        raise NotImplementedError
