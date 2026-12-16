"""Tool-calling metrics during fine-tuning.

`ToolCallEvalCallback` is a `transformers.TrainerCallback` (it works with `Trainer`,
TRL's `SFTTrainer` and Unsloth). Every `every` steps it generates the tool calls of
a dataset with the model being trained and scores them with the same functions the
benchmarks use (`lm_toolkit.tasks.tool_call.scoring`), so the training curves and the
benchmark numbers share one definition. The dataset rows follow Google's Mobile
Actions: `messages` (system/developer, user, then the assistant reference with its
`tool_calls`) and `tools`.

    trainer.add_callback(ToolCallEvalCallback(tokenizer, split["test"], "eval"))
    trainer.add_callback(
        ToolCallEvalCallback(tokenizer, split["train"].select(range(50)), "train")
    )

Each evaluation prints the metrics and appends them to `trainer.state.log_history`:
`{prefix}_name_accuracy`, `{prefix}_lenient_accuracy` and `{prefix}_strict_accuracy`
(in %, as in the benchmark summaries).
"""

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
) -> dict[str, float | None]:
    """Greedy-generate the calls of every row of `dataset` and return the accuracies
    (`name_accuracy`, `lenient_accuracy`, `strict_accuracy`, in %)."""
    if isinstance(parser, str):
        parser = TOOL_CALL_PARSERS[parser]

    _set_mode(model, inference=True)
    try:
        scores = []
        for row in dataset:
            *prompt_messages, reference = row["messages"]
            prompt = tokenizer.apply_chat_template(
                prompt_messages,
                tools=row["tools"],
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = tokenizer(
                prompt, return_tensors="pt", add_special_tokens=False
            ).to(model.device)
            output = model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False
            )
            # Special tokens stay: the parsers read them (e.g. `<escape>`).
            text = tokenizer.decode(
                output[0][inputs["input_ids"].shape[1] :], skip_special_tokens=False
            )
            calls, _invalid, _text = parser(text)
            scores.append(score_calls(calls, expected_calls(reference)))
    finally:
        _set_mode(model, inference=False)
    return summarize_calls(scores)


class ToolCallEvalCallback(TrainerCallback):
    """Score the tool calls of `dataset` every `every` steps, and at the last step.

    Generation is slow: keep `dataset` small and `every` large.
    """

    def __init__(
        self,
        tokenizer,
        dataset,
        prefix: str = "eval",
        every: int = 25,
        parser: Callable | str = "functiongemma",
        max_new_tokens: int = 256,
    ):
        self.tokenizer = tokenizer
        self.dataset = dataset
        self.prefix = prefix
        self.every = every
        self.parser = parser
        self.max_new_tokens = max_new_tokens

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if state.global_step % self.every and state.global_step != state.max_steps:
            return
        metrics = evaluate_tool_calls(
            model, self.tokenizer, self.dataset, self.parser, self.max_new_tokens
        )
        metrics: dict[str, Any] = {
            f"{self.prefix}_{name}": None if value is None else round(value, 2)
            for name, value in metrics.items()
        }
        state.log_history.append({"step": state.global_step, **metrics})
        print(f"step {state.global_step}:", metrics)
