"""Google's Mobile Actions as fine-tuning data (`mobile-actions`).

The dataset file holds two kinds of rows, told apart by `metadata`: `train` (8,693)
and `eval` (961). The `eval` rows are the test set of the benchmark
(`lm_toolkit.tasks.tool_call.MobileActions`), so training must not see them: only the
`train` rows are used, and a fixed validation set is carved out of them for tuning.
Evaluate on the `eval` rows once, at the end, with the benchmark.

The answers are tool calls, so besides the validation loss this dataset reports the
benchmark's judge-free scores (`name_accuracy`, `lenient_accuracy`, `strict_accuracy`)
of calls generated for the validation rows and for a few training rows, with
`ToolCallEvalCallback`. `tool_call_parser` names the parser of the model's call format
(`lm_toolkit.tasks.tool_call.parsers`).
"""

from typing import Any

from datasets import Dataset, load_dataset

from lm_toolkit.tasks.tool_call.mobile_actions import MobileActions
from lm_toolkit.train.datasets import AbsTrainDataset


class MobileActionsTrain(AbsTrainDataset):
    name = "mobile-actions"

    def __init__(self, tool_call_parser: str = "functiongemma", **kwargs):
        super().__init__(**kwargs)
        self.tool_call_parser = tool_call_parser

    def splits(self) -> tuple[Dataset, Dataset]:
        """The `train` rows as (train, validation), at the revision the benchmark
        pins. Rows keep `messages` and `tools`."""
        source = MobileActions.metadata.dataset
        dataset = load_dataset(
            source["path"], revision=source["revision"], split="train"
        )
        pool = dataset.filter(lambda split: split == "train", input_columns="metadata")
        return self.hold_out(pool)

    def callbacks(
        self,
        trainer,
        train: Dataset,
        val: Dataset,
        eval_size: int,
        train_eval_size: int,
    ) -> list[Any]:
        from lm_toolkit.train.tool_call import ToolCallEvalCallback

        datasets = {}
        if eval_size and len(val):
            rows = len(val) if eval_size < 0 else min(eval_size, len(val))
            datasets["val"] = val.select(range(rows))
        if train_eval_size and len(train):
            rows = (
                len(train) if train_eval_size < 0 else min(train_eval_size, len(train))
            )
            datasets["train"] = train.select(range(rows))
        if not datasets:
            return []
        return [
            ToolCallEvalCallback(
                trainer,
                datasets,
                parser=self.tool_call_parser,
            )
        ]
