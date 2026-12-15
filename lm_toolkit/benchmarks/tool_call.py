"""
Evaluate tool calling on datasets with an OpenAI-compatible chat model.

A dataset is a class of `lm_toolkit.tasks.tool_call` (e.g. LiquidAI/audio-fc, as
`AudioFCText`). How a dataset is run and scored is its own protocol, implemented by
its class (`AbsToolCallDataset.predict` and `.score`; for AudioFC, Liquid's
`audio_fc` package, including its LLM judge). The functions below only turn the
backend into the `invoke` callable the datasets expect, run the rows concurrently
and cache one result file per dataset task.
"""

import json

from collections.abc import Callable
from itertools import permutations
from typing import Any
from pathlib import Path

from lm_toolkit.backends import LMBackend
from lm_toolkit.tasks.tool_call.base import AbsToolCallDataset, Judge
from lm_toolkit.tool_call_parsers import TOOL_CALL_PARSERS

OVERWRITE_STRATEGIES = ("only-missing", "always")


# Deterministic comparison of predicted tool calls with reference ones, for the
# datasets that score with plain equality (Mobile Actions). Strings are compared
# ignoring case and surrounding whitespace, and calls are paired one to one in any
# order.


def normalize(value: Any) -> Any:
    if isinstance(value, str):
        return value.strip().casefold()
    if isinstance(value, list):
        return [normalize(item) for item in value]
    if isinstance(value, dict):
        return {key: normalize(item) for key, item in value.items()}
    return value


def names_match(actual: list[dict], expected: list[dict]) -> bool:
    """The same functions are called, the same number of times, in any order."""
    return sorted(call["name"] for call in actual) == sorted(
        call["name"] for call in expected
    )


def arguments_match(actual: dict, expected: dict, strict: bool) -> bool:
    """`strict`: the arguments are exactly the expected ones. Otherwise every
    expected argument must have the expected value and extra ones are allowed."""
    actual, expected = normalize(actual), normalize(expected)
    if strict:
        return actual == expected
    return all(
        key in actual and actual[key] == value for key, value in expected.items()
    )


def calls_match(actual: list[dict], expected: list[dict], strict: bool) -> bool:
    """Some one-to-one pairing of the calls matches by name and arguments."""
    if len(actual) != len(expected):
        return False
    return any(
        all(
            call["name"] == reference["name"]
            and arguments_match(call["arguments"], reference["arguments"], strict)
            for call, reference in zip(order, expected)
        )
        for order in permutations(actual)
    )


def prediction_from_response(
    response: Any,
    parser: Callable | None = None,
) -> dict[str, Any]:
    """Convert a chat completion to {calls, response_text, generation_meta}.

    With a `parser` (see lm_toolkit.tool_call_parsers), calls the server left as raw
    text in the content are parsed when it returned no structured `tool_calls`.
    """
    choice = response.choices[0]
    message = choice.message

    calls, invalid = [], []
    for call in message.tool_calls or []:
        arguments = call.function.arguments
        if not isinstance(arguments, dict):
            try:
                arguments = json.loads(arguments or "{}")
            except json.JSONDecodeError:
                arguments = None
        if isinstance(arguments, dict):
            calls.append({"name": call.function.name, "arguments": arguments})
        else:
            invalid.append(call.function.name)

    content = message.content
    if not message.tool_calls and parser and content:
        calls, invalid, content = parser(content)

    meta: dict[str, Any] = {"finish_reason": choice.finish_reason}
    if invalid:
        meta["invalid_tool_calls"] = invalid
    return {
        "calls": calls,
        "response_text": content or None,
        "generation_meta": meta,
    }


def server_messages(
    messages: list[dict[str, Any]],
    system_prompt: str | None,
) -> list[dict[str, Any]]:
    """Adapt a dataset's chat messages for an OpenAI-compatible server.

    Tool-call arguments become JSON strings, tool results get the `name` of the
    function they answer (chat templates such as FunctionGemma's need it), and the
    model config's `system_prompt` is appended to the dataset's own system message.
    """
    names: dict[str, str] = {}
    adapted = []
    for message in messages:
        message = dict(message)
        if message.get("tool_calls"):
            message["tool_calls"] = [
                {
                    **call,
                    "function": {
                        **call["function"],
                        "arguments": json.dumps(call["function"]["arguments"])
                        if isinstance(call["function"]["arguments"], dict)
                        else call["function"]["arguments"],
                    },
                }
                for call in message["tool_calls"]
            ]
            names.update(
                {c["id"]: c["function"]["name"] for c in message["tool_calls"]}
            )
        if message["role"] == "tool":
            message["name"] = names.get(message["tool_call_id"], "")
        adapted.append(message)

    if system_prompt and adapted and adapted[0]["role"] == "system":
        adapted[0]["content"] = f"{adapted[0]['content']}\n{system_prompt}"
    elif system_prompt:
        adapted.insert(0, {"role": "system", "content": system_prompt})
    return adapted


def evaluate_tool_call(
    model: str,
    tasks: list[AbsToolCallDataset],
    backend: LMBackend,
    results_dir: str | Path = "results",
    overwrite_strategy: str = "only-missing",
    system_prompt: str | None = None,
    judge: Judge | None = None,
    tool_call_parser: str | None = None,
    max_tokens: int | None = None,
    stop: list[str] | None = None,
    temperature: float = 0.0,
    concurrency: int = 8,
    limit: int | None = None,
    debug: bool = False,
) -> list[dict[str, Any]]:
    """Evaluate `model` on tool-calling datasets (`tasks`).

    One result file is cached per dataset task, in
    `<results_dir>/tool_call/<model>/<dataset run name>[-<judge>]/<task>.json`.
    With `only-missing`, tasks that already have a result are loaded instead of
    rerun; `always` recomputes them. A run with `limit` is a smoke test and is
    never cached.

    `system_prompt` comes from the model config, since the right one depends on
    the model's chat template; it is appended to the dataset's own system message
    unless the dataset opts out (`uses_model_system_prompt`).
    `tool_call_parser` names a parser of `lm_toolkit.tool_call_parsers` for servers
    that return the model's tool calls as raw text. `max_tokens` and `stop` bound
    and end the generation.

    `judge` enables the semantic checks of datasets that have them; without one,
    only the local checks run.
    """
    if overwrite_strategy not in OVERWRITE_STRATEGIES:
        raise ValueError(
            f"overwrite_strategy must be one of {OVERWRITE_STRATEGIES}, "
            f"got {overwrite_strategy!r}"
        )

    if tool_call_parser and tool_call_parser not in TOOL_CALL_PARSERS:
        raise ValueError(
            f"Unknown tool_call_parser {tool_call_parser!r}; "
            f"available: {sorted(TOOL_CALL_PARSERS)}"
        )
    parser = TOOL_CALL_PARSERS.get(tool_call_parser)

    import asyncio

    from tqdm import tqdm

    from lm_toolkit.cache import ResultCache

    def make_invoke(dataset: AbsToolCallDataset):
        # A dataset whose messages already carry the system prompt opts out of the
        # model config's one.
        prompt = system_prompt if dataset.uses_model_system_prompt else None

        async def invoke(messages, tools):
            response = await asyncio.to_thread(
                backend.chat_completion,
                model=model,
                messages=server_messages(messages, prompt),
                tools=tools,
                tool_choice="auto",
                temperature=temperature,
                max_tokens=max_tokens,
                stop=stop,
            )
            return prediction_from_response(response, parser)

        return invoke

    async def run_rows(
        dataset: AbsToolCallDataset, rows: list[dict[str, Any]], description: str
    ):
        slots = asyncio.Semaphore(max(1, concurrency))
        invoke = make_invoke(dataset)
        progress = tqdm(total=len(rows), desc=description, unit="row")

        async def run_row(row: dict[str, Any]) -> dict[str, Any]:
            record = {"id": row["id"], "task": row["task"], "domain": row["domain"]}
            async with slots:
                try:
                    prediction = await dataset.predict(row, invoke)
                    scores = await dataset.score(row, prediction, judge)
                    return {
                        **record,
                        "prediction": prediction,
                        "scores": scores,
                        "error": None,
                    }
                except Exception as error:  # a server hiccup must not lose the run
                    message = f"{type(error).__name__}: {error}"
                    return {
                        **record,
                        "prediction": None,
                        "scores": dataset.failed_scores(row, message),
                        "error": message,
                    }
                finally:
                    progress.update(1)

        try:
            return await asyncio.gather(*(run_row(row) for row in rows))
        finally:
            progress.close()

    cache = ResultCache(results_dir, benchmark="tool_call")
    all_results: list[dict[str, Any]] = []

    for dataset in tasks:
        dataset.load_data()
        revision = f"{dataset.run_name}-{judge.model if judge else 'local'}"

        by_task: dict[str, list[dict[str, Any]]] = {}
        for row in dataset.rows:
            by_task.setdefault(row["task"], []).append(row)

        for task_name, rows in sorted(by_task.items()):
            if limit is not None:
                rows = rows[:limit]

            if (
                limit is None
                and overwrite_strategy == "only-missing"
                and cache.has_result(model, task_name, revision)
            ):
                path = cache.result_path(model, task_name, revision)
                result = json.loads(path.read_text(encoding="utf-8"))
                print(f"{task_name}: cached ({path})")
            else:
                print(f"{task_name}: running {len(rows)} rows...")
                records = asyncio.run(run_rows(dataset, rows, task_name))

                first_error = next((r["error"] for r in records if r["error"]), None)
                if first_error:
                    print(f"  first error: {first_error}")
                if debug:
                    print(json.dumps(records[0], indent=2, ensure_ascii=False))

                result = {
                    "metadata": {
                        "dataset": dataset.metadata.dataset,
                        "num_tools": dataset.num_tools,
                        "temperature": temperature,
                        "system_prompt": system_prompt,
                        "judge": judge.model if judge else None,
                        "tool_call_parser": tool_call_parser,
                        "max_tokens": max_tokens,
                        "stop": stop,
                    },
                    "summary": dataset.summarize(records),
                    "rows": records,
                }
                if limit is None:
                    path = cache.save_result(result, model, task_name, revision)
                    print(f"  saved to {path}")

            shown = {k: v for k, v in result["summary"].items() if k != "official"}
            print(f"  {task_name}: {json.dumps(shown)}")
            all_results.append(result)

    return all_results
