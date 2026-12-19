"""Salesforce's xLAM function-calling 60k as fine-tuning data (`xlam`).

The training rows of the split defined in `lm_toolkit.tasks.tool_call.xlam` (54,000
requests); the test rows (6,000) are the benchmark's and are never used here. The
validation rows are the first `validation_size` of the training ones, in the order of the
file. `train_size` keeps only that many training rows (chosen by a fixed hash of their
id, the same ones every time), for searches that must be quick.

The tools and the calls are kept as JSON text: every request has its own tools, with
thousands of different parameter names, which a Hugging Face dataset can't store as
nested columns (it would give every row the parameters of all the others, empty). The
text for the trainer is made from them: the system prompt of the model, the request, and
the calls as the model's own call format, with the tools in the developer turn, as the
benchmark presents them at evaluation.

This dataset reports only the validation loss for now.
"""

import json

from datasets import Dataset

from lm_toolkit.tasks.tool_call.xlam import XLam, fingerprint
from lm_toolkit.train.datasets import AbsTrainDataset

# The system prompt of `configs/model/functiongemma-270m-it.yml`, which the benchmark
# gives the model: training uses the same one.
SYSTEM_PROMPT = (
    "You are a model that can do function calling with the following functions"
)
SUBSET_SEED = 0


class XLamTrain(AbsTrainDataset):
    name = "xlam"

    def __init__(
        self,
        system_prompt: str = SYSTEM_PROMPT,
        train_size: int | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.system_prompt = system_prompt
        self.train_size = train_size

    def splits(self) -> tuple[Dataset, Dataset]:
        source = XLam(split="train", size=None)
        source.load_data()
        pool = Dataset.from_list(
            [
                {
                    "id": row["id"],
                    "query": row["messages"][0]["content"],
                    "tools": json.dumps(row["tools"]),
                    "calls": json.dumps(row["expected_calls"]),
                }
                for row in source.rows
            ]
        )
        train, val = self.hold_out(pool)
        if self.train_size is not None and self.train_size < len(train):
            order = sorted(
                range(len(train)),
                key=lambda i: fingerprint(train[i]["id"], SUBSET_SEED),
            )
            train = train.select(sorted(order[: self.train_size]))
        return train, val

    def to_text(self, dataset: Dataset, tokenizer) -> Dataset:
        def render(row):
            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": row["query"]},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"type": "function", "function": call}
                        for call in json.loads(row["calls"])
                    ],
                },
            ]
            return {
                "text": tokenizer.apply_chat_template(
                    messages,
                    tools=json.loads(row["tools"]),
                    tokenize=False,
                    add_generation_prompt=False,
                )
            }

        return dataset.map(render)
