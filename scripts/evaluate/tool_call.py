r"""
Evaluate function calling on a tool-calling dataset (e.g. AudioFC), with any
OpenAI-compatible chat server.

The dataset config (`--config-path`, configs/ds/text/ or configs/ds/audio/) selects dataset classes of
`lm_toolkit/tasks/tool_call` by name, plus their parameters. A dataset class owns
its protocol: for AudioFC (text transcripts of the spoken requests) the model is
run and scored by Liquid's own `audio_fc` package, which needs the `tool-call`
dependency group (`uv run --group tool-call ...`). Each scenario offers
5-20 candidate tools; sequential tasks run a live loop with simulated lookup
results. Two scores are reported, `limited` (first response; the whole
interaction for sequential dependent calls) and `continued` (whole interaction).

Scoring has two stages in every dataset: local checks that always run, then an
optional LLM judge, enabled with `--judge-model` (AudioFC's leaderboard uses
gpt-5.4; it is billed). A prediction that passes the local checks but needs the
judge stays `pending`, and `accuracy` is `null` until nothing is pending, so a run
without a judge has no accuracy. For AudioFC the local checks are schemas, call
set, IDs, numeric bounds and grounding, and only a judged run is comparable with the
leaderboard. For Mobile Actions they compare the calls with the reference: an exact
match passes, other functions fail, and the right functions with different
arguments are `pending` (judged with our own prompt, so not comparable with any
published number). Its summary also keeps the judge-free `strict_accuracy`,
`lenient_accuracy` and `name_accuracy`.

Results are cached under
`--results-dir/tool_call/<model>/<dataset>-<N>tools-<judge or local>/<task>.json`,
one file per dataset task, with every row's prediction and scores. Tasks that
already have a result are skipped (`--overwrite-strategy only-missing`, the
default); use `--overwrite-strategy always` to recompute them. `--limit` runs a
few rows per task as a smoke test and never writes to the cache.

The model config (configs/model/) sets what depends on the model: its
`system_prompt` (appended to the dataset's own system message), `max_tokens` and
`stop` for the generation, and a `tool_call_parser` for servers that return the
model's tool calls as raw text instead of `tool_calls` (llama-server does for
FunctionGemma). All are optional. Use
`--model` when the server exposes the model under another name (e.g. a
llama-server `--alias`).

The server must support tool calling (for vLLM `--enable-auto-tool-choice` and
the tool-call parser of the model; for llama-server `--jinja`), see
scripts/evaluate/tool_call.md.

Examples
--------
Smoke test, 5 rows per task:
    uv run --group tool-call python scripts/evaluate/tool_call.py \
        --base-url http://localhost:8000/v1 \
        --model-config configs/model/functiongemma-270m-it.yml --limit 5

Only the tasks FunctionGemma was trained for (single turn):
    uv run --group tool-call python scripts/evaluate/tool_call.py \
        --model-config configs/model/functiongemma-270m-it.yml \
        --tasks single_turn_single_call single_turn_parallel_calls

Full run with 10 candidate tools per scenario:
    uv run --group tool-call python scripts/evaluate/tool_call.py \
        --base-url http://localhost:8000/v1 \
        --model-config configs/model/functiongemma-270m-it.yml --num-tools 10
"""

import argparse
import yaml

from pathlib import Path

import lm_toolkit

from lm_toolkit.backends import OpenAIBackend
from lm_toolkit.tasks.tool_call import TOOL_CALL_DATASETS, AbsToolCallDataset, Judge


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate an OpenAI-compatible model on a tool-calling dataset."
    )
    parser.add_argument(
        "--base-url",
        default="http://localhost:8000/v1",
        help="OpenAI-compatible endpoint.",
    )
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument(
        "--model-config",
        type=Path,
        required=True,
        help="Model configuration YAML (`model`, optional `system_prompt`), "
        "e.g. configs/model/functiongemma-270m-it.yml.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model name served by the backend, also the results folder name. "
        "Default: `model` of the model config.",
    )
    parser.add_argument(
        "--config-path",
        type=Path,
        default=Path("./configs/ds/text/audio-fc-text.yml"),
        help="Dataset configuration YAML (configs/ds/text/ or configs/ds/audio/).",
    )
    parser.add_argument(
        "--num-tools",
        type=int,
        default=None,
        help="Candidate tools per scenario (a size the dataset defines, e.g. 5, 10, "
        "15 or 20 for AudioFC). Default: `num_tools` of the config.",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=None,
        help="Dataset tasks to run, e.g. single_turn_single_call "
        "single_turn_parallel_calls. Default: `tasks` of the config, else all.",
    )
    parser.add_argument(
        "--judge-model",
        default=None,
        help="LLM judge for the predictions the local checks cannot decide "
        "(AudioFC's leaderboard uses gpt-5.4). Needs OPENAI_API_KEY, or "
        "--judge-base-url for another OpenAI-compatible server, and is billed. "
        "Default: no judge, only the local checks run.",
    )
    parser.add_argument(
        "--judge-base-url",
        default=None,
        help="OpenAI-compatible endpoint of the judge (default: api.openai.com).",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--concurrency",
        type=int,
        default=8,
        help="Number of concurrent requests.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Rows per dataset task, for a smoke test. Results are not cached.",
    )
    parser.add_argument("--overwrite-strategy", default="only-missing")
    parser.add_argument("--results-dir", type=Path, default=Path("./results"))
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print the first row result of each task as it is computed.",
    )
    return parser.parse_args()


def build_datasets(
    config_path: Path,
    num_tools: int | None,
    tasks: list[str] | None,
) -> list[AbsToolCallDataset]:
    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # `dataset` is the name of the class; the other keys are its parameters.
    name = config["dataset"]
    if name not in TOOL_CALL_DATASETS:
        raise ValueError(
            f"Unknown dataset {name!r}; available: {sorted(TOOL_CALL_DATASETS)}"
        )
    parameters = {
        key: value
        for key, value in config.items()
        if key not in ("dataset", "num_tools", "tasks")
    }

    return [
        TOOL_CALL_DATASETS[name](
            num_tools=num_tools or config.get("num_tools"),
            tasks=tasks or config.get("tasks"),
            **parameters,
        )
    ]


def main() -> None:
    args = parse_args()
    datasets = build_datasets(args.config_path, args.num_tools, args.tasks)

    with args.model_config.open("r", encoding="utf-8") as f:
        model_config = yaml.safe_load(f)

    backend = OpenAIBackend(base_url=args.base_url, api_key=args.api_key)

    judge = None
    if args.judge_model:
        from openai import AsyncOpenAI

        judge = Judge(
            client=AsyncOpenAI(base_url=args.judge_base_url, timeout=120),
            model=args.judge_model,
        )

    lm_toolkit.evaluate(
        model=args.model or model_config["model"],
        tasks=datasets,
        backend=backend,
        benchmark="tool_call",
        kwargs={
            "system_prompt": model_config.get("system_prompt"),
            "judge": judge,
            "tool_call_parser": model_config.get("tool_call_parser"),
            "max_tokens": model_config.get("max_tokens"),
            "stop": model_config.get("stop"),
            "results_dir": args.results_dir,
            "overwrite_strategy": args.overwrite_strategy,
            "temperature": args.temperature,
            "concurrency": args.concurrency,
            "limit": args.limit,
            "debug": args.debug,
        },
    )


if __name__ == "__main__":
    main()
