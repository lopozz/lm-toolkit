"""Common interface of the tool-calling datasets.

Like the custom retrieval tasks in `lm_toolkit.tasks.retrieval`, each dataset is a
class with a `metadata` (name, Hub path and pinned revision) that knows how to
load itself. Unlike retrieval, how a model is run and scored is part of the
dataset's own protocol (AudioFC ships its own predictor and scorer), so the class
also exposes `predict` and `score`. The benchmark in
`lm_toolkit/benchmarks/tool_call.py` only handles the model call, concurrency and
the results cache, whatever the dataset. Datasets are registered in
`lm_toolkit.tasks.tool_call` and selected by name from the configs in configs/ds/text/.

A dataset can also be the data of a fine-tuning (`splits`, `to_text`, `callbacks`): the
rows it trains and evaluates on are then defined in the same place as the rows it is
benchmarked on. The training methods have defaults that say the dataset has no training
data, so a benchmark-only dataset (AudioFC) does not need them.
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
    # Evaluation rows to take from the training rows (`hold_out`).
    validation_size: int = 0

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

    def split_info(self) -> dict[str, Any] | None:
        """How the rows were chosen and which ones were run, for the metadata of the
        results; None for a dataset that has no split of its own."""
        return None

    # Training: only a dataset that is used to fine-tune overrides these. --------------

    def hold_out(self, rows: Any) -> tuple[Any, Any]:
        """(train, validation): the first `validation_size` rows are the validation ones
        and the rest train. No shuffling, so the split depends only on the row order."""
        n = min(self.validation_size, len(rows))
        return rows.select(range(n, len(rows))), rows.select(range(n))

    def splits(self) -> tuple[Any, Any]:
        """The (train, evaluation) rows as `datasets.Dataset`s, not yet turned into text."""
        raise NotImplementedError(f"{self.metadata.name} has no training data")

    def to_text(self, dataset: Any, tokenizer) -> Any:
        """Add the `text` column the SFT trainer reads. The other columns stay: the
        metric callbacks need them."""
        raise NotImplementedError(f"{self.metadata.name} has no training data")

    def describe(self, train: Any, val: Any) -> dict[str, Any]:
        """What a run trained and evaluated on, for a file in the run folder."""
        return {"train_rows": len(train), "evaluation_rows": len(val)}

    def callbacks(
        self,
        trainer,
        train: Any,
        val: Any,
        eval_size: int,
        train_eval_size: int,
    ) -> list[Any]:
        """Metric callbacks to add to the trainer, which log the generation metrics next
        to the evaluation loss. `eval_size` and `train_eval_size` bound the rows scored
        in each split (-1: all of it; 0: none). No callbacks by default."""
        return []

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
