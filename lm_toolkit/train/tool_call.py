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
dataset named `test`. Two names are special: the validation dataset (`val`) omits its
name, giving `eval_strict_accuracy`, and the training rows (`train`) are logged as
`strict_accuracy` with no `eval_`, which the trainer's loggers file under `train/`
(`train/strict_accuracy`, next to the training loss). We report the metrics
`name_accuracy`, `lenient_accuracy` and `strict_accuracy` in %, as in the benchmark
summaries.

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
    # The model's generation config carries a `max_length` (32768 for Gemma): next to
    # `max_new_tokens` it only makes transformers warn at every `generate` call.
    generation_config = model.generation_config
    max_length = generation_config.max_length
    generation_config.max_length = None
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
        generation_config.max_length = max_length
        _set_mode(model, inference=False)
        tokenizer.padding_side = padding_side
    return summarize_calls(scores)


def logged_name(key: str) -> str:
    """The logged key of a score `{dataset}_{metric}`: `eval_{metric}` for the validation
    rows, `{metric}` for the training rows (no `eval_`: the loggers put it in `train/`),
    `eval_{dataset}_{metric}` for any other."""
    if key.startswith("val_"):
        return "eval_" + key.removeprefix("val_")
    if key.startswith("train_"):
        return key.removeprefix("train_")
    return "eval_" + key


class ToolCallEvalCallback(TrainerCallback):
    """Score the tool calls of some datasets at every evaluation of `trainer`.

    `datasets` maps a name to the rows to score (e.g. `{"val": val, "train": subset}`).
    The metrics are logged as `eval_{metric}` for `val`, `{metric}` for `train` and
    `eval_{name}_{metric}` otherwise (name, lenient and strict accuracy of every
    dataset), in the same `trainer.log` call as the evaluation loss,
    so a tracker shows them at the same step. The trainer logs the loss before it
    runs the `on_evaluate` callbacks, so while the training runs this callback wraps
    `trainer.log`: when the logs hold `eval_loss` it generates and scores first.
    The scores are added to the logged dict itself: `Trainer.evaluate` returns that
    same dict, so they are also in the metrics the trainer reads to choose the best
    checkpoint (`metric_for_best_model="eval_strict_accuracy"`).
    `scores` keeps the last ones as `{name}_{metric}`.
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

    def score(self) -> dict[str, float]:
        start = time.perf_counter()
        scores = {}
        for name, dataset in self.datasets.items():
            accuracies = evaluate_tool_calls(
                self.trainer.model,
                self.tokenizer,
                dataset,
                self.parser,
                self.max_new_tokens,
                self.trainer.args.per_device_eval_batch_size,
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
            f"Tool-call metrics at step {self.trainer.state.global_step}: {rows} rows "
            f"generated in {time.perf_counter() - start:.0f}s"
        )
        return scores

    def on_train_begin(self, args, state, control, **kwargs):
        trainer = self.trainer
        log = trainer.log

        def log_with_scores(logs, *log_args, **log_kwargs):
            if "eval_loss" in logs:
                # In place, on purpose: see the class docstring.
                logs.update(
                    {logged_name(key): value for key, value in self.score().items()}
                )
            return log(logs, *log_args, **log_kwargs)

        trainer.log = log_with_scores
        self._log = log

    def on_train_end(self, args, state, control, **kwargs):
        if hasattr(self, "_log"):
            self.trainer.log = self._log
            del self._log
