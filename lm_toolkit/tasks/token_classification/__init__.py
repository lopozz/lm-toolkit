"""Named token-classification benchmarks, selected through dataset configs."""

from .eventi import EVENTI
from .facta import FACTA
from .isdt import ISDT
from .postwita import PoSTWITA

TASKS = {task.metadata.name: task for task in (ISDT, PoSTWITA, EVENTI, FACTA)}


def build_tasks(config: dict) -> list:
    names = config["tasks"]
    languages = config["languages"]
    if not isinstance(names, list) or not names or len(set(names)) != len(names):
        raise ValueError("tasks must be a nonempty list of unique task names")
    if not isinstance(languages, list) or not languages:
        raise ValueError("languages must be a nonempty list")
    if unknown := set(names) - TASKS.keys():
        raise ValueError(
            f"Unknown tasks: {sorted(unknown)}; available: {sorted(TASKS)}"
        )
    selected = []
    for name in names:
        task = TASKS[name]
        if not set(task.metadata.languages) & set(languages):
            raise ValueError(f"{name} does not support requested languages {languages}")
        selected.append(task(split=config.get("split", "test")))
    supported = {lang for task in selected for lang in task.metadata.languages}
    if unknown := set(languages) - supported:
        raise ValueError(f"Selected tasks do not cover languages: {sorted(unknown)}")
    return selected


__all__ = ["EVENTI", "FACTA", "ISDT", "PoSTWITA", "TASKS", "build_tasks"]
