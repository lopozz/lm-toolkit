"""AudioFC (LiquidAI/audio-fc), predicted and scored with Liquid's own `audio_fc`
package (https://github.com/Liquid4All/audio-fc), installed with the `tool-call`
dependency group. It is imported lazily so the rest of lm_toolkit works without it.
"""

from collections import Counter
from typing import Any

from lm_toolkit.tasks.tool_call.base import (
    AbsToolCallDataset,
    Invoke,
    Judge,
    ToolCallMetadata,
)

CANDIDATE_TOOL_COUNTS = (5, 10, 15, 20)
MODES = ("limited", "continued")
_COLUMNS = [
    "id",
    "task",
    "domain",
    "context",
    "turns",
    "tools",
    "tool_sets",
    "expected_outputs",
    "mock_world",
    "user_audio_turn_ids",
]


class AudioFCText(AbsToolCallDataset):
    """AudioFC with the user turns sent as their written transcripts.

    The audio is not loaded: `audio_fc.predict` builds each user message from
    the row's `user_audio_N` columns, so these are filled with the transcripts
    and turned back into plain text before the model is called. Both scoring
    modes of the package are reported: `limited` scores the first response (the
    whole interaction for sequential dependent calls), `continued` the whole
    interaction.
    """

    metadata = ToolCallMetadata(
        name="audio-fc-text",
        description="Function calling from spoken requests, evaluated on the "
        "transcripts: single, parallel, multi-turn and dependent calls, plus "
        "clarification, confirmation and no-applicable-tool cases.",
        reference="https://huggingface.co/datasets/LiquidAI/audio-fc",
        dataset={
            "path": "LiquidAI/audio-fc",
            "revision": "960a9181620488a1770e61376643aef218ee9f41",
            "name": "v1.0",
        },
    )

    def __init__(self, num_tools: int | None = None, tasks: list[str] | None = None):
        num_tools = num_tools or CANDIDATE_TOOL_COUNTS[-1]
        if num_tools not in CANDIDATE_TOOL_COUNTS:
            raise ValueError(
                f"num_tools must be one of {CANDIDATE_TOOL_COUNTS}, got {num_tools}"
            )
        super().__init__(num_tools=num_tools, tasks=tasks)

    def _load_rows(self) -> list[dict[str, Any]]:
        from datasets import load_dataset

        # Streaming with a column list reads no audio bytes.
        stream = load_dataset(
            self.metadata.dataset["path"],
            name=self.metadata.dataset["name"],
            revision=self.metadata.dataset["revision"],
            split=self.metadata.split,
            streaming=True,
            batch_size=32,
            columns=_COLUMNS,
        )

        rows = []
        for row in stream:
            row = dict(row)
            transcripts = {turn["id"]: turn["content"] for turn in row["turns"]}
            for index, turn_id in enumerate(row["user_audio_turn_ids"], start=1):
                row[f"user_audio_{index}"] = transcripts[turn_id]
            rows.append(row)
        return rows

    @staticmethod
    def _as_text(invoke: Invoke) -> Invoke:
        """Replace the audio parts, which hold transcripts, by plain text."""

        async def text_invoke(messages, tools):
            messages = [
                {
                    **message,
                    "content": "".join(
                        part["audio"] if part.get("type") == "audio" else part["text"]
                        for part in message["content"]
                    ),
                }
                if isinstance(message["content"], list)
                else message
                for message in messages
            ]
            return await invoke(messages, tools)

        return text_invoke

    async def predict(self, row: dict[str, Any], invoke: Invoke) -> dict[str, Any]:
        from audio_fc import predict

        return await predict(
            row,
            self._as_text(invoke),
            revision=self.metadata.dataset["revision"],
            version=self.metadata.dataset["name"],
            candidate_count=self.num_tools,
        )

    async def score(
        self,
        row: dict[str, Any],
        prediction: dict[str, Any],
        judge: Judge | None,
    ) -> list[dict[str, Any]]:
        options = {
            "revision": self.metadata.dataset["revision"],
            "version": self.metadata.dataset["name"],
            "candidate_count": self.num_tools,
        }

        if judge is not None:
            from audio_fc import score

            return await score(
                row, prediction, client=judge.client, model=judge.model, **options
            )

        # No judge: the local checks only (schemas, call set, IDs, numeric bounds,
        # grounding). A prediction that passes them stays `pending` for the judge.
        from audio_fc.scoring import score_local

        prediction = {key: value for key, value in prediction.items() if key != "id"}
        return [
            {
                "id": row["id"],
                "mode": mode,
                "score": score_local(row, prediction, mode=mode, **options)[0],
            }
            for mode in MODES
        ]

    def failed_scores(self, row: dict[str, Any], error: str) -> list[dict[str, Any]]:
        return [
            {
                "id": row["id"],
                "mode": mode,
                "score": {
                    "status": "fail",
                    "reason": error,
                    "task": row["task"],
                    "domain": row["domain"],
                },
            }
            for mode in MODES
        ]

    def summarize(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        """Counts by status per mode. `pending` means the local checks passed and
        a judge is still needed. `accuracy` (pass / samples, in %) is only defined
        once nothing is pending, so it is `None` in a run without a judge;
        `upper_bound` is then the best it could be, counting every pending as a
        pass. `official` is the package's own aggregate, present when every score
        is final."""
        scores = {mode: [] for mode in MODES}
        for record in records:
            for item in record["scores"]:
                scores[item["mode"]].append(item)

        summary: dict[str, Any] = {
            "rows": len(records),
            "errors": sum(record["error"] is not None for record in records),
        }
        for mode, items in scores.items():
            counts = Counter(item["score"]["status"] for item in items)
            summary[mode] = {
                "num_samples": len(items),
                "pass": counts["pass"],
                "fail": counts["fail"],
                "pending": counts["pending"],
                "accuracy": counts["pass"] / len(items) * 100
                if items and not counts["pending"]
                else None,
                "upper_bound": (counts["pass"] + counts["pending"]) / len(items) * 100
                if items
                else None,
            }

        if not summary["errors"] and not any(
            summary[mode]["pending"] for mode in MODES
        ):
            from audio_fc import aggregate

            summary["official"] = aggregate(
                [item for items in scores.values() for item in items]
            )
        return summary
