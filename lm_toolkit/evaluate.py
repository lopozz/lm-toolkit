from typing import Any


def evaluate(
    model: str,
    tasks: list[dict],
    backend: Any,
    benchmark: str,
    kwargs: dict | None = None,
):
    kwargs = kwargs or {}
    # Each benchmark is imported only when it runs: they depend on different heavy
    # libraries (torch, sentence-transformers, ...), which a run should not load for
    # the others.

    if benchmark == "token_classification":
        from lm_toolkit.benchmarks.token_classification import (
            evaluate_token_classification,
        )

        return evaluate_token_classification(model=model, tasks=tasks, **kwargs)

    if benchmark == "sequence_classification":
        from lm_toolkit.benchmarks.sequence_classification import (
            evaluate_sequence_classification,
        )

        return evaluate_sequence_classification(model=model, tasks=tasks, **kwargs)

    if benchmark == "tool_call":
        from lm_toolkit.benchmarks.tool_call import evaluate_tool_call

        return evaluate_tool_call(
            model=model,
            tasks=tasks,
            backend=backend,
            **kwargs,
        )

    if benchmark == "sparse_retrieval":
        from lm_toolkit.benchmarks.sparse_analysis import evaluate_sparse_retrieval

        return evaluate_sparse_retrieval(
            model=model,
            tasks=tasks,
            backend=backend,
            **kwargs,
        )

    if benchmark == "multiturn":
        from lm_toolkit.benchmarks.multiturn import evaluate_multiturn

        return evaluate_multiturn(
            model=model,
            tasks=tasks,
            backend=backend,
            **kwargs,
        )

    raise ValueError(f"Unsupported benchmark: {benchmark}")
