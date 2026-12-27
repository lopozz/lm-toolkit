"""Named sequence-classification benchmarks, selected by name."""

from .haspeede2 import HaSpeeDe2
from .ironita import IronITA
from .sentipolc import SENTIPOLC
from .textual_entailment import TextualEntailment

TASKS = {
    task.metadata.name: task
    for task in (IronITA, HaSpeeDe2, SENTIPOLC, TextualEntailment)
}


def build_tasks(config: dict) -> list:
    """`config`: `tasks` (a list of unique names) and optionally `split` (default test)."""
    names = config["tasks"]
    assert isinstance(names, list) and names, "tasks must be a nonempty list"
    assert len(set(names)) == len(names), "tasks must be unique"
    unknown = set(names) - TASKS.keys()
    assert not unknown, f"Unknown tasks: {sorted(unknown)}; available: {sorted(TASKS)}"
    return [TASKS[name](split=config.get("split", "test")) for name in names]


__all__ = [
    "TASKS",
    "build_tasks",
    "IronITA",
    "HaSpeeDe2",
    "SENTIPOLC",
    "TextualEntailment",
]
