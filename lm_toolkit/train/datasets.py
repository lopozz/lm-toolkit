"""Training datasets for `scripts/train/unsloth_lora_finetune.py`.

A training dataset knows how to load its (train, validation) rows, how to turn a row
into the text the SFT trainer reads, and which extra metrics to compute during the
run (`callbacks`). Which one a run uses is chosen by name (`TRAIN_DATASETS`, in
`lm_toolkit.train`) in the training config or with `--dataset`, like the benchmark's
datasets are chosen with `dataset` in their config.

`HFChatDataset` covers any Hugging Face dataset of chats (a `messages` column) or of
plain text, and reports only the validation loss. A dataset with its own notion of
correct (the tool-calling datasets, whose answers are tool calls) is a benchmark class
(`lm_toolkit.tasks.tool_call`) that also has the training methods and returns metric
callbacks, which the script logs next to the loss and lets a search optimize.
"""

from abc import ABC, abstractmethod
from typing import Any, ClassVar

from datasets import Dataset, load_dataset


class AbsTrainDataset(ABC):
    name: ClassVar[str]

    def __init__(self, validation_size: int = 400):
        self.validation_size = validation_size

    def hold_out(self, rows: Dataset) -> tuple[Dataset, Dataset]:
        """(train, validation): the first `validation_size` rows are the validation ones and
        the rest train. No shuffling, so the split depends only on the row order."""
        n = min(self.validation_size, len(rows))
        return rows.select(range(n, len(rows))), rows.select(range(n))

    @abstractmethod
    def splits(self) -> tuple[Dataset, Dataset]:
        """The (train, validation) rows, as stored (not yet turned into text)."""

    def to_text(self, dataset: Dataset, tokenizer) -> Dataset:
        """Add the `text` column the trainer reads. The other columns stay: the
        metric callbacks need them."""
        return chat_template_text(dataset, tokenizer)

    def describe(self, train: Dataset, val: Dataset) -> dict[str, Any]:
        """What a run trained and evaluated on, for a file in the run folder."""
        return {"train_rows": len(train), "evaluation_rows": len(val)}

    def callbacks(
        self,
        trainer,
        train: Dataset,
        val: Dataset,
        eval_size: int,
        train_eval_size: int,
    ) -> list[Any]:
        """Metric callbacks to add to the trainer. Each one logs `eval_{name}_{metric}`
        through the trainer at every evaluation, and keeps its last values in
        `.scores` as `{name}_{metric}`. Validation logs omit the `val` name; the training
        rows log as `{metric}` (the loggers file it under `train/`).
        `eval_size` and `train_eval_size` bound generation scoring on each split
        (-1: the whole split); zero skips that split without changing the rows used
        for validation loss.
        No callbacks by default: only the validation loss is reported."""
        return []


def chat_template_text(
    dataset: Dataset,
    tokenizer,
    messages_column: str = "messages",
    tools_column: str | None = "tools",
) -> Dataset:
    """`text` = the chat template applied to the messages of each row (with its tools
    when the dataset has a tools column)."""
    has_tools = tools_column in dataset.column_names

    def to_text(row):
        return {
            "text": tokenizer.apply_chat_template(
                row[messages_column],
                tools=row[tools_column] if has_tools else None,
                tokenize=False,
                add_generation_prompt=False,
            )
        }

    return dataset.map(to_text)


class HFChatDataset(AbsTrainDataset):
    """Any Hugging Face dataset of chats or plain text.

    `path`, `config` and `revision` select it on the Hub (or a local path). Rows come
    from `split`; the validation rows are `val_split` if the dataset has one, else
    the first `validation_size` rows of `split` (400 by default). Chats are in `messages_column` (OpenAI
    format, with `tools_column` when present) and get the model's chat template; with
    `text_column` that column is used as the text as it is.
    """

    name = "hf-chat"

    def __init__(
        self,
        path: str,
        config: str | None = None,
        revision: str | None = None,
        split: str = "train",
        val_split: str | None = None,
        messages_column: str = "messages",
        tools_column: str | None = "tools",
        text_column: str | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.path = path
        self.config = config
        self.revision = revision
        self.split = split
        self.val_split = val_split
        self.messages_column = messages_column
        self.tools_column = tools_column
        self.text_column = text_column

    def splits(self) -> tuple[Dataset, Dataset]:
        source = dict(path=self.path, name=self.config, revision=self.revision)
        train = load_dataset(**source, split=self.split)
        if self.val_split:
            return train, load_dataset(**source, split=self.val_split)
        return self.hold_out(train)

    def to_text(self, dataset: Dataset, tokenizer) -> Dataset:
        if self.text_column:
            if self.text_column == "text":
                return dataset
            return dataset.map(lambda row: {"text": row[self.text_column]})
        return chat_template_text(
            dataset, tokenizer, self.messages_column, self.tools_column
        )
