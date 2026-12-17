"""Tool-calling metrics during fine-tuning.

`ToolCallEvalCallback` is a `transformers.TrainerCallback` (it works with `Trainer`,
TRL's `SFTTrainer` and Unsloth). Each time the trainer evaluates (`eval_strategy`
and `eval_steps` of its arguments, so there is one schedule for the loss and for
these metrics), it generates the tool calls of a dataset with the model being
trained and scores them with the same functions the benchmarks use
(`lm_toolkit.tasks.tool_call.scoring`), so the training curves and the benchmark
numbers share one definition. The dataset rows follow Google's Mobile Actions:
`messages` (system/developer, user, then the assistant reference with its
`tool_calls`) and `tools`.

    trainer.add_callback(
        ToolCallEvalCallback(
            trainer, {"test": split["test"], "train": split["train"].select(range(50))}
        )
    )

The metrics are logged with `trainer.log`, so every reporting backend of the trainer
(Trackio, W&B, TensorBoard, ...) gets them next to the loss. The keys follow the
trainer's convention for several eval datasets, `eval_{name}_{metric}`, e.g.
`eval_test_strict_accuracy` (Trackio shows it as `eval/test_strict_accuracy`) for a
dataset named `test`, with
the metrics `name_accuracy`, `lenient_accuracy` and `strict_accuracy` in %, as in
the benchmark summaries.

Generation is slow: keep the datasets small and `eval_steps` large.
"""

import time

from collections.abc import Callable
from typing import Any

from transformers import TrainerCallback

from lm_toolkit.tasks.tool_call.parsers import TOOL_CALL_PARSERS
from lm_toolkit.tasks.tool_call.scoring import (
    expected_calls,
    score_calls,
    summarize_calls,
)


def _set_mode(model, inference: bool) -> None:
    """Unsloth's inference/training switch when available, else eval()/train()."""
    try:
        from unsloth import FastLanguageModel
    except ImportError:
        model.eval() if inference else model.train()
        return
    (FastLanguageModel.for_inference if inference else FastLanguageModel.for_training)(
        model
    )


def evaluate_tool_calls(
    model,
    tokenizer,
    dataset,
    parser: Callable | str = "functiongemma",
    max_new_tokens: int = 256,
    batch_size: int = 8,
) -> dict[str, float | None]:
    """Greedy-generate the calls of every row of `dataset` and return the accuracies
    (`name_accuracy`, `lenient_accuracy`, `strict_accuracy`, in %). Rows are generated
    `batch_size` at a time, with the prompts padded on the left."""
    if isinstance(parser, str):
        parser = TOOL_CALL_PARSERS[parser]

    rows = list(dataset)
    padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    _set_mode(model, inference=True)
    try:
        scores = []
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            prompts = [
                tokenizer.apply_chat_template(
                    row["messages"][:-1],
                    tools=row["tools"],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for row in batch
            ]
            inputs = tokenizer(
                prompts, return_tensors="pt", padding=True, add_special_tokens=False
            ).to(model.device)
            output = model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False
            )
            prompt_length = inputs["input_ids"].shape[1]
            for row, tokens in zip(batch, output):
                # Special tokens stay: the parsers read them (e.g. `<escape>`).
                text = tokenizer.decode(
                    tokens[prompt_length:], skip_special_tokens=False
                ).replace(tokenizer.pad_token or "", "")
                calls, _invalid, _text = parser(text)
                scores.append(score_calls(calls, expected_calls(row["messages"][-1])))
    finally:
        _set_mode(model, inference=False)
        tokenizer.padding_side = padding_side
    return summarize_calls(scores)


class ToolCallEvalCallback(TrainerCallback):
    """Score the tool calls of some datasets at every evaluation of `trainer`.

    `datasets` maps a name to the rows to score (e.g. `{"val": val, "train": subset}`).
    The metrics are logged as `eval_{name}_{metric}`, in one `trainer.log` call, and
    `scores` keeps the last ones as `{name}_{metric}` (name, lenient and strict
    accuracy of every dataset).
    """

    def __init__(
        self,
        trainer,
        datasets: dict[str, Any],
        parser: Callable | str = "functiongemma",
        max_new_tokens: int = 256,
    ):
        self.trainer = trainer
        self.tokenizer = getattr(trainer, "processing_class", None) or trainer.tokenizer
        self.datasets = datasets
        self.parser = parser
        self.max_new_tokens = max_new_tokens
        self.scores: dict[str, float] = {}  # the last evaluation

    def on_evaluate(self, args, state, control, model=None, **kwargs):
        start = time.perf_counter()
        scores = {}
        for name, dataset in self.datasets.items():
            accuracies = evaluate_tool_calls(
                model,
                self.tokenizer,
                dataset,
                self.parser,
                self.max_new_tokens,
                args.per_device_eval_batch_size,
            )
            scores.update(
                {
                    f"{name}_{metric}": round(value, 2)
                    for metric, value in accuracies.items()
                    if value is not None
                }
            )
        self.scores = scores
        rows = sum(len(dataset) for dataset in self.datasets.values())
        print(
            f"Tool-call metrics at step {state.global_step}: {rows} rows generated "
            f"in {time.perf_counter() - start:.0f}s"
        )
        self.trainer.log({f"eval_{key}": value for key, value in scores.items()})
