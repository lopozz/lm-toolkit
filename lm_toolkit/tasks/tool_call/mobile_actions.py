"""Google's Mobile Actions (google/mobile-actions), the evaluation split.

961 single-turn requests for 7 Android tools (flashlight, contacts, email, calendar,
map, Wi-Fi settings), with one to three expected calls each (parallel calls). The
dataset has no scorer of its own, so the checks here are deterministic comparisons
of the predicted calls with the reference ones:

  names    the called functions are the expected ones (any order);
  lenient  and every expected argument has the expected value (extra arguments
           are allowed);
  exact    and the arguments are exactly the expected ones. This is the verdict.

Strings are compared ignoring case and surrounding whitespace. Free-text arguments
(an email body, an event title) must match the reference wording, so `exact` is
strict for them.
"""

import json
from itertools import permutations
from typing import Any

from lm_toolkit.tasks.tool_call.base import (
    AbsToolCallDataset,
    Judge,
    ToolCallMetadata,
)


def _normalize(value: Any) -> Any:
    if isinstance(value, str):
        return value.strip().casefold()
    if isinstance(value, list):
        return [_normalize(item) for item in value]
    if isinstance(value, dict):
        return {key: _normalize(item) for key, item in value.items()}
    return value


def _lowercase_types(schema: Any) -> Any:
    """The dataset writes JSON-schema types in capitals (`STRING`, `OBJECT`)."""
    if isinstance(schema, list):
        return [_lowercase_types(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    return {
        key: value.lower()
        if key == "type" and isinstance(value, str)
        else _lowercase_types(value)
        for key, value in schema.items()
    }


def _arguments_match(actual: dict, expected: dict, strict: bool) -> bool:
    actual, expected = _normalize(actual), _normalize(expected)
    if strict:
        return actual == expected
    return all(
        key in actual and actual[key] == value for key, value in expected.items()
    )


def _calls_match(actual: list[dict], expected: list[dict], strict: bool) -> bool:
    """Some one-to-one pairing of the calls matches by name and arguments."""
    if len(actual) != len(expected):
        return False
    return any(
        all(
            call["name"] == reference["name"]
            and _arguments_match(call["arguments"], reference["arguments"], strict)
            for call, reference in zip(order, expected)
        )
        for order in permutations(actual)
    )


class MobileActions(AbsToolCallDataset):
    metadata = ToolCallMetadata(
        name="mobile-actions",
        description="On-device function calling for Android system tools: "
        "single and parallel calls from one request.",
        reference="https://huggingface.co/datasets/google/mobile-actions",
        dataset={
            "path": "google/mobile-actions",
            "revision": "e920309bc2acbc2e99a5e3201cf37df2b9fd9151",
            "file": "dataset.jsonl",
        },
        split="eval",
    )
    # The developer message of every row already holds the date and the
    # "You are a model that can do function calling..." phrase.
    uses_model_system_prompt = False

    def _load_rows(self) -> list[dict[str, Any]]:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(
            self.metadata.dataset["path"],
            self.metadata.dataset["file"],
            repo_type="dataset",
            revision=self.metadata.dataset["revision"],
        )

        rows = []
        with open(path, encoding="utf-8") as source:
            samples = [json.loads(line) for line in source]
        samples = [s for s in samples if s["metadata"] == self.metadata.split]

        for index, sample in enumerate(samples):
            developer, user, assistant = sample["messages"]
            expected = []
            for call in assistant["tool_calls"]:
                arguments = call["function"]["arguments"]
                if isinstance(arguments, str):
                    arguments = json.loads(arguments)
                expected.append(
                    {"name": call["function"]["name"], "arguments": arguments}
                )

            rows.append(
                {
                    "id": f"ma-{index}",
                    "task": "single_call" if len(expected) == 1 else "parallel_calls",
                    "domain": "android",
                    "messages": [
                        {"role": "system", "content": developer["content"]},
                        {"role": "user", "content": user["content"]},
                    ],
                    "tools": [
                        {"type": "function", **_lowercase_types(tool)}
                        for tool in sample["tools"]
                    ],
                    "expected_calls": expected,
                }
            )
        return rows

    async def predict(self, row: dict[str, Any], invoke) -> dict[str, Any]:
        return await invoke(row["messages"], row["tools"])

    async def score(
        self,
        row: dict[str, Any],
        prediction: dict[str, Any],
        judge: Judge | None,
    ) -> list[dict[str, Any]]:
        calls = prediction["calls"]
        expected = row["expected_calls"]
        meta = prediction.get("generation_meta", {})

        names_ok = sorted(c["name"] for c in calls) == sorted(
            c["name"] for c in expected
        )
        lenient_ok = names_ok and _calls_match(calls, expected, strict=False)
        exact_ok = names_ok and _calls_match(calls, expected, strict=True)

        if exact_ok:
            reason = ""
        elif meta.get("finish_reason") == "length":
            reason = "Model output was truncated."
        elif meta.get("invalid_tool_calls"):
            reason = "Model output contained invalid tool calls."
        elif not names_ok:
            reason = (
                f"Expected calls {[c['name'] for c in expected]}; "
                f"received {[c['name'] for c in calls]}."
            )
        else:
            reason = "Same functions, different arguments."

        return [
            {
                "id": row["id"],
                "mode": "exact",
                "score": {
                    "status": "pass" if exact_ok else "fail",
                    "reason": reason,
                    "names_ok": names_ok,
                    "lenient_ok": lenient_ok,
                    "task": row["task"],
                    "domain": row["domain"],
                },
            }
        ]

    def failed_scores(self, row: dict[str, Any], error: str) -> list[dict[str, Any]]:
        return [
            {
                "id": row["id"],
                "mode": "exact",
                "score": {
                    "status": "fail",
                    "reason": error,
                    "names_ok": False,
                    "lenient_ok": False,
                    "task": row["task"],
                    "domain": row["domain"],
                },
            }
        ]

    def summarize(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        scores = [record["scores"][0]["score"] for record in records]

        def rate(count: int) -> float | None:
            return count / len(scores) * 100 if scores else None

        return {
            "rows": len(records),
            "errors": sum(record["error"] is not None for record in records),
            "pass": sum(s["status"] == "pass" for s in scores),
            "fail": sum(s["status"] == "fail" for s in scores),
            "accuracy": rate(sum(s["status"] == "pass" for s in scores)),
            "lenient_accuracy": rate(sum(s["lenient_ok"] for s in scores)),
            "name_accuracy": rate(sum(s["names_ok"] for s in scores)),
        }
