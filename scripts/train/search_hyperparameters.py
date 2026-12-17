r"""
Hyperparameter search for scripts/train/finetune.py, with Optuna.

Every trial is one run of `finetune.py` in its own process (so GPU memory and
Unsloth's state never leak from one trial to the next), logged to Trackio as a run of
`project`. Optuna only chooses the settings of the next trial and keeps the score of
each. The script knows nothing about the model or the dataset: those are in the
training config (`train_config`), and the search config says which of its settings to
vary, as dotted paths (`training.learning_rate`, `lora.r`):

    study: my-study                  # Optuna study, also the prefix of the run names
    project: my-project              # Trackio project of the runs (default: the study)
    train_config: configs/train/functiongemma-mobile-actions.yml
    sampler: tpe                     # tpe | random | grid
    n_trials: 20                     # grid: default is the whole grid
    objective: val_strict_accuracy   # a metric of finetune.py's result (below)
    direction: maximize
    fixed:                           # settings of every trial
      training.max_steps: 300
    space:                           # settings to search
      training.learning_rate: {low: 5.0e-5, high: 5.0e-4, log: true}   # a range
      lora.r: {values: [8, 16, 32, 64]}                                # or a choice

A range is `low`/`high` (`log: true` to sample the exponent; `type: int` for
integers). `grid` needs `values` for every parameter, and tries every combination
once. Every trial gets its own training config, written to
`<output-dir>/<study>/trial-NNN.yml`: the base config with `fixed` and the sampled
values applied (a wrong path or value fails at the start, before any trial runs). The
metrics a trial can be scored on are the keys of `metrics` in the result of
`finetune.py`: `eval_loss`, plus those of the dataset (`val_strict_accuracy`,
`val_lenient_accuracy`, `val_name_accuracy`, and `train_*` for the training rows of
the `mobile-actions` dataset).

The study lives in a SQLite file, so a stopped search resumes with the same command
(trials already done count) and several workers can share it. The runs are in Trackio:
`uv run trackio show --project <project>`.

Examples
--------
Search the learning rate and the LoRA rank with TPE (a smarter sampler than a grid):
    uv run python scripts/train/search_hyperparameters.py \
        --config-path configs/train/search-mobile-actions-tpe.yml

The first coarse grid, all 9 combinations:
    uv run python scripts/train/search_hyperparameters.py \
        --config-path configs/train/search-mobile-actions-grid.yml

More trials for a study that already ran:
    ... --n-trials 40
"""

import argparse
import json
import subprocess
import sys
import yaml

import optuna

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, model_validator

from lm_toolkit.train.config import TrainConfig

FINETUNE = Path(__file__).with_name("finetune.py")
MINIMIZED = ("eval_loss",)


class ParamSpace(BaseModel):
    """One searched setting: a choice (`values`) or a range (`low`, `high`)."""

    model_config = ConfigDict(extra="forbid")

    values: list[Any] | None = None
    low: float | None = None
    high: float | None = None
    log: bool = False
    type: Literal["float", "int"] = "float"

    @model_validator(mode="after")
    def choice_or_range(self) -> "ParamSpace":
        is_range = self.low is not None and self.high is not None
        if (self.values is None) == (not is_range):
            raise ValueError("give either `values` or both `low` and `high`")
        return self

    def first(self) -> Any:
        return self.values[0] if self.values is not None else self.low


class SearchConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    study: str
    train_config: Path
    objective: str
    space: dict[str, ParamSpace]
    project: str | None = None
    sampler: Literal["tpe", "random", "grid"] = "tpe"
    n_trials: int | None = None
    direction: Literal["minimize", "maximize"] | None = None
    fixed: dict[str, Any] = {}

    @model_validator(mode="after")
    def defaults_and_grid(self) -> "SearchConfig":
        self.project = self.project or self.study
        if self.direction is None:
            self.direction = "minimize" if self.objective in MINIMIZED else "maximize"
        if self.sampler == "grid":
            missing = [k for k, space in self.space.items() if space.values is None]
            if missing:
                raise ValueError(f"the grid sampler needs `values` for {missing}")
        return self


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Hyperparameter search for scripts/train/finetune.py with Optuna."
    )
    parser.add_argument(
        "--config-path",
        type=Path,
        required=True,
        help="Search config YAML (configs/train/search-*.yml).",
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=None,
        help="Trials to run in this call. Default: `n_trials` of the config.",
    )
    parser.add_argument("--sampler", choices=("tpe", "random", "grid"), default=None)
    parser.add_argument(
        "--timeout",
        type=int,
        default=None,
        help="Stop starting trials after this many seconds.",
    )
    parser.add_argument("--seed", type=int, default=3407, help="Seed of the sampler.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/optuna"),
        help="The study database, the result of every trial and the trials table "
        "go to <output-dir>/<study>/.",
    )
    return parser.parse_args()


def suggest(trial: optuna.Trial, name: str, spec: ParamSpace) -> Any:
    if spec.values is not None:
        return trial.suggest_categorical(name, spec.values)
    if spec.type == "int":
        return trial.suggest_int(name, int(spec.low), int(spec.high), log=spec.log)
    return trial.suggest_float(name, spec.low, spec.high, log=spec.log)


def make_sampler(name: str, space: dict[str, ParamSpace], seed: int):
    if name == "grid":
        return optuna.samplers.GridSampler(
            {key: spec.values for key, spec in space.items()}, seed=seed
        )
    if name == "random":
        return optuna.samplers.RandomSampler(seed=seed)
    return optuna.samplers.TPESampler(seed=seed)


def main() -> None:
    args = parse_args()
    with args.config_path.open("r", encoding="utf-8") as f:
        search = SearchConfig.model_validate(yaml.safe_load(f))
    base = TrainConfig.from_yaml(search.train_config)
    sampler_name = args.sampler or search.sampler
    if sampler_name == "grid" and search.sampler != "grid":
        SearchConfig.model_validate({**search.model_dump(), "sampler": "grid"})

    # A wrong path or value in `fixed` or `space` fails here, before any trial runs.
    base.with_overrides(
        {**search.fixed, **{key: spec.first() for key, spec in search.space.items()}}
    )

    # Our own lines report the trials; Optuna's would repeat them (and print a
    # traceback for a crashed run).
    optuna.logging.set_verbosity(optuna.logging.ERROR)

    out_dir = args.output_dir / search.study
    out_dir.mkdir(parents=True, exist_ok=True)
    storage = f"sqlite:///{(out_dir / 'study.db').resolve()}"
    study = optuna.create_study(
        study_name=search.study,
        storage=storage,
        direction=search.direction,
        load_if_exists=True,
    )
    # The same seed on every call would replay the same random trials after a
    # resume: move it along with the trials already done.
    study.sampler = make_sampler(
        sampler_name, search.space, args.seed + len(study.trials)
    )

    def objective(trial: optuna.Trial) -> float:
        params = {key: suggest(trial, key, spec) for key, spec in search.space.items()}
        short = "-".join(
            f"{key.split('.')[-1]}{value:g}"
            if isinstance(value, float)
            else f"{key.split('.')[-1]}{value}"
            for key, value in params.items()
        )
        run_name = f"{search.study}-t{trial.number:03d}-{short}"
        runs_dir = out_dir / "runs"
        result_path = runs_dir / run_name / "result.json"
        result_path.unlink(missing_ok=True)

        config_path = out_dir / f"trial-{trial.number:03d}.yml"
        base.with_overrides(
            {
                **search.fixed,
                **params,
                "tracking.project": search.project,
                "tracking.run_name": run_name,
                "tracking.output_dir": str(runs_dir),
            }
        ).to_yaml(config_path)

        command = [sys.executable, str(FINETUNE), "--config-path", str(config_path)]
        print(f"\n[trial {trial.number}] {run_name}", flush=True)
        try:
            subprocess.run(command, check=True)
        except subprocess.CalledProcessError as error:
            print(
                f"[trial {trial.number}] crashed (exit code {error.returncode}), "
                "see the output above. The search goes on.",
                flush=True,
            )
            raise

        result = json.loads(result_path.read_text())
        trial.set_user_attr("run_name", run_name)
        for key, value in result["metrics"].items():
            trial.set_user_attr(key, value)
        if result["metrics"].get(search.objective) is None:
            raise ValueError(
                f"`{search.objective}` is not in the result of the run: "
                f"{sorted(result['metrics'])}"
            )
        print(
            f"[trial {trial.number}] {search.objective} = "
            f"{result['metrics'][search.objective]:.4g}",
            flush=True,
        )
        return result["metrics"][search.objective]

    n_trials = args.n_trials or search.n_trials
    study.optimize(
        objective,
        n_trials=n_trials,
        timeout=args.timeout,
        # A trial whose run crashes (e.g. out of memory) fails, the search goes on.
        catch=(subprocess.CalledProcessError,),
    )

    table = study.trials_dataframe()
    table.to_csv(out_dir / "trials.csv", index=False)
    done = table[table["state"] == "COMPLETE"].sort_values(
        "value", ascending=search.direction == "minimize"
    )
    columns = ["number", "value"] + [
        c for c in table.columns if c.startswith("params_")
    ]
    print(
        f"\n{search.study}: {len(done)} complete trials, best first ({search.objective})"
    )
    print(done[columns].to_string(index=False))
    if len(done):
        print(f"\nbest: {study.best_trial.user_attrs['run_name']} {study.best_params}")
    print(
        f"\ntrials table: {out_dir / 'trials.csv'}\n"
        f"runs: uv run trackio show --project {search.project}"
        f"   (or: uv run trackio list runs --project {search.project})"
    )


if __name__ == "__main__":
    main()
