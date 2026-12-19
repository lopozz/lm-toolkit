"""Deterministic scoring of predicted tool calls against reference ones.

Pure functions with no dependency on a backend, a dataset or a trainer, so the
benchmarks (`lm_toolkit.tasks.tool_call`) and the training callbacks
(`lm_toolkit.train.tool_call`) score with one definition. A call is
`{"name": str, "arguments": dict}`.

Strings are compared ignoring case and surrounding whitespace, and calls are paired
one to one in any order.
"""

import json
from typing import Any

# The judge-free flags of one prediction, and the accuracies they summarize to.
FLAGS = ("names_ok", "lenient_ok", "exact_ok")
ACCURACIES = {
    "name_accuracy": "names_ok",
    "lenient_accuracy": "lenient_ok",
    "strict_accuracy": "exact_ok",
}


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
    """Some one-to-one pairing of the calls matches by name and arguments.

    Each predicted call is paired with an expected one it matches, and when every
    candidate is taken, the call that holds one is moved to another (an augmenting
    path). Trying every order of the calls would find the same answer in n! steps.
    """
    if len(actual) != len(expected):
        return False
    # fits[i]: the expected calls that the predicted call i can stand for
    fits = [
        [
            j
            for j, reference in enumerate(expected)
            if call["name"] == reference["name"]
            and arguments_match(call["arguments"], reference["arguments"], strict)
        ]
        for call in actual
    ]
    owner: dict[int, int] = {}  # expected call -> the predicted call paired with it

    def pair(i: int, tried: set[int]) -> bool:
        for j in fits[i]:
            if j in tried:
                continue
            tried.add(j)
            if j not in owner or pair(owner[j], tried):
                owner[j] = i
                return True
        return False

    return all(pair(i, set()) for i in range(len(actual)))


def expected_calls(message: dict[str, Any]) -> list[dict[str, Any]]:
    """The reference calls of an assistant message (`tool_calls` in the OpenAI
    format, with arguments as a dict or a JSON string)."""
    calls = []
    for call in message["tool_calls"]:
        arguments = call["function"]["arguments"]
        if isinstance(arguments, str):
            arguments = json.loads(arguments)
        calls.append({"name": call["function"]["name"], "arguments": arguments})
    return calls


def score_calls(actual: list[dict], expected: list[dict]) -> dict[str, bool]:
    """The judge-free flags of one prediction: right functions (`names_ok`), also
    the expected arguments (`lenient_ok`), exactly the expected arguments
    (`exact_ok`)."""
    names_ok = names_match(actual, expected)
    return {
        "names_ok": names_ok,
        "lenient_ok": names_ok and calls_match(actual, expected, strict=False),
        "exact_ok": names_ok and calls_match(actual, expected, strict=True),
    }


def summarize_calls(scores: list[dict[str, Any]]) -> dict[str, float | None]:
    """The accuracies (in %) of a list of `score_calls` results, `None` if empty."""
    return {
        name: sum(score[flag] for score in scores) / len(scores) * 100
        if scores
        else None
        for name, flag in ACCURACIES.items()
    }
