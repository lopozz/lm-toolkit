"""Common interface of the tool-calling datasets.

Like the custom retrieval tasks in `lm_toolkit.tasks.retrieval`, each dataset is a
class with a `metadata` (name, Hub path and pinned revision) that knows how to
load itself. Unlike retrieval, how a model is run and scored is part of the
dataset's own protocol (AudioFC ships its own predictor and scorer), so the class
also exposes `predict` and `score`. The benchmark in
`lm_toolkit/benchmarks/tool_call.py` only handles the model call, concurrency and
the results cache, whatever the dataset. Datasets are registered in
`lm_toolkit.tasks.tool_call` and selected by name from the configs in configs/ds/.
"""

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict

# Calls the model: (chat messages, tools) -> {"calls": [{"name", "arguments"}],
# "response_text": str | None, "generation_meta": {...}}.
Invoke = Callable[
    [list[dict[str, Any]], list[dict[str, Any]]], Awaitable[dict[str, Any]]
]


class ToolCallMetadata(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    description: str
    reference: str
    # Hub location: {"path": ..., "revision": ..., "name": <config, optional>}.
    dataset: dict[str, str]
    split: str = "test"


class Judge(BaseModel):
    """An LLM judge for semantic checks: an `openai.AsyncOpenAI` client and model."""

    model_config = ConfigDict(frozen=True)

    client: Any
    model: str


class AbsToolCallDataset(ABC):
    metadata: ClassVar[ToolCallMetadata]
    # Whether the model config's `system_prompt` is appended to the dataset's own
    # system message. A dataset whose messages already carry the full prompt
    # (e.g. the trigger phrase and the date) sets this to False.
    uses_model_system_prompt: ClassVar[bool] = True

    def __init__(self, num_tools: int | None = None, tasks: list[str] | None = None):
        """`num_tools`: size of the candidate tool set, for datasets that define
        several. `tasks`: keep only these values of the rows' `task`."""
        self.num_tools = num_tools
        self.task_filter = tasks
        self.rows: list[dict[str, Any]] = []
        self.data_loaded = False

    @property
    def run_name(self) -> str:
        """Identifies the dataset and its parameters in the results cache."""
        return f"{self.metadata.name}-{self.num_tools or 'all'}tools"

    def load_data(self) -> None:
        if self.data_loaded:
            return

        rows = self._load_rows()

        if self.task_filter:
            available = {row["task"] for row in rows}
            unknown = set(self.task_filter) - available
            if unknown:
                raise ValueError(
                    f"Unknown tasks {sorted(unknown)} for {self.metadata.name}; "
                    f"available: {sorted(available)}"
                )
            rows = [row for row in rows if row["task"] in self.task_filter]

        self.rows = rows
        self.data_loaded = True

    @abstractmethod
    def _load_rows(self) -> list[dict[str, Any]]:
        """Read the dataset. Every row needs at least `id`, `task` and `domain`."""

    @abstractmethod
    async def predict(self, row: dict[str, Any], invoke: Invoke) -> dict[str, Any]:
        """Run the model on one row and return its prediction (JSON-serializable)."""

    @abstractmethod
    async def score(
        self,
        row: dict[str, Any],
        prediction: dict[str, Any],
        judge: Judge | None,
    ) -> list[dict[str, Any]]:
        """Score a prediction; without a `judge`, only the checks that need none."""

    @abstractmethod
    def failed_scores(self, row: dict[str, Any], error: str) -> list[dict[str, Any]]:
        """Scores of a row whose requests failed: it counts as failed."""

    @abstractmethod
    def summarize(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        """Aggregate result records ({id, task, domain, prediction, scores, error})."""
