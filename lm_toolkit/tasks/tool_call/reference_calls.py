"""Tool-calling datasets whose rows carry the calls expected as an answer.

A row has `expected_calls` (`[{"name", "arguments"}]`) and the model is scored by
comparing its calls with them, with the same three statuses as AudioFC:

  pass     the calls are the reference ones: the same functions and exactly the
           same arguments (strings compared ignoring case and surrounding
           whitespace);
  fail     the functions differ, the output was truncated or a call was invalid;
  pending  the functions are right but the arguments differ. A judge decides
           whether the difference matters (a reworded email body is not an error).

Without a judge, `accuracy` is undefined while rows are pending. Whatever the judge
says, the summary also keeps the judge-free numbers: `strict_accuracy` (exact match),
`lenient_accuracy` (expected arguments present, extras allowed) and `name_accuracy`.

A dataset only loads its rows (`_load_rows`: `id`, `task`, `domain`, `messages`,
`tools`, `expected_calls`) and writes its own `judge_prompt`.
"""

import hashlib
import json
from abc import ABC
from collections import Counter
from typing import Any, ClassVar

from lm_toolkit.tasks.tool_call.base import AbsToolCallDataset, Judge
from lm_toolkit.tasks.tool_call.scoring import FLAGS, score_calls, summarize_calls

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["correct", "incorrect", "uncertain"]},
        "reason": {"type": "string"},
    },
    "required": ["verdict", "reason"],
    "additionalProperties": False,
}


class ReferenceCallsDataset(AbsToolCallDataset, ABC):
    # What the judge is told: about the domain of the dataset, and what a wrong
    # argument is there.
    judge_prompt: ClassVar[str]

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

        flags = score_calls(calls, expected)
        names_ok, lenient_ok, exact_ok = (flags[flag] for flag in FLAGS)

        extra: dict[str, Any] = {}
        if exact_ok:
            status, reason = "pass", ""
        elif meta.get("finish_reason") == "length":
            status, reason = "fail", "Model output was truncated."
        elif meta.get("invalid_tool_calls"):
            status, reason = "fail", "Model output contained invalid tool calls."
        elif not names_ok:
            status = "fail"
            reason = (
                f"Expected calls {[c['name'] for c in expected]}; "
                f"received {[c['name'] for c in calls]}."
            )
        else:
            # Right functions, different arguments: only a judge can say if it matters.
            status, reason = "pending", "Same functions, different arguments."
            if judge is not None:
                status, reason, extra = await self._judge(row, calls, judge)

        return [
            {
                "id": row["id"],
                "mode": "exact",
                "score": {
                    "status": status,
                    "reason": reason,
                    "names_ok": names_ok,
                    "lenient_ok": lenient_ok,
                    "exact_ok": exact_ok,
                    "task": row["task"],
                    "domain": row["domain"],
                    **extra,
                },
            }
        ]

    async def _judge(
        self, row: dict[str, Any], calls: list[dict], judge: Judge
    ) -> tuple[str, str, dict[str, Any]]:
        """Ask the judge about a prediction with the right functions and different
        arguments. An unusable answer, or a failed request, stays `pending`."""
        provenance = {
            "judge_requested_model": judge.model,
            "judge_prompt_sha256": hashlib.sha256(
                self.judge_prompt.encode()
            ).hexdigest(),
        }
        case = {
            "conversation": row["messages"],
            "tools": [
                {
                    "name": tool["function"]["name"],
                    "description": tool["function"].get("description"),
                    "parameters": tool["function"].get("parameters"),
                }
                for tool in row["tools"]
            ],
            "reference_calls": row["expected_calls"],
            "candidate_calls": [
                {"name": call["name"], "arguments": call["arguments"]} for call in calls
            ],
        }
        try:
            response = await judge.client.chat.completions.create(
                model=judge.model,
                messages=[
                    {"role": "system", "content": self.judge_prompt},
                    {
                        "role": "user",
                        "content": json.dumps(case, ensure_ascii=False),
                    },
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "judgment",
                        "strict": True,
                        "schema": JUDGE_SCHEMA,
                    },
                },
            )
            provenance["judge_model"] = response.model
            judgment = json.loads(response.choices[0].message.content or "")
            verdict, reason = judgment["verdict"], str(judgment["reason"]).strip()
            status = {"correct": "pass", "incorrect": "fail", "uncertain": "pending"}[
                verdict
            ]
        except Exception as error:  # a judge hiccup must not turn into a verdict
            return (
                "pending",
                f"Judge failed: {type(error).__name__}.",
                provenance,
            )
        return status, reason or "Empty judge reason.", provenance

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
                    "exact_ok": False,
                    "task": row["task"],
                    "domain": row["domain"],
                },
            }
        ]

    def summarize(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        """`pass`, `fail` and `pending` count the verdicts. `pending` means the
        functions were right and the arguments differed, and a judge is needed.
        `accuracy` is only defined once nothing is pending, so it is `None` in a run
        without a judge. The three judge-free rates (`strict`, `lenient`, `name`)
        never depend on a judge, and stand in for it."""
        scores = [record["scores"][0]["score"] for record in records]
        count = Counter(s["status"] for s in scores)

        def rate(number: int) -> float | None:
            return number / len(scores) * 100 if scores else None

        return {
            "rows": len(records),
            "errors": sum(record["error"] is not None for record in records),
            "pass": count["pass"],
            "fail": count["fail"],
            "pending": count["pending"],
            "accuracy": None if count["pending"] else rate(count["pass"]),
            **summarize_calls(scores),
        }
