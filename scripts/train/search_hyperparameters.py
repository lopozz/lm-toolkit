r"""
Hyperparameter search over the settings of a training config, with Optuna.

Every trial is one run of a training script (`script`) in its own process, logged 
to Trackio as a run of `project`.
Optuna only chooses the settings of the next trial and keeps the score of each. 
The training script takes `--config-path`, and at the end writes `trainer_state.json`
(the transformers trainer's, with the metrics of every evaluation) to `<training.output_dir>/`:

    study: my-study                  # Optuna study, also the prefix of the run names (<study>-t000, ...)
    project: my-project              # Trackio project of the runs (default: the study)
    script: scripts/train/unsloth_lora_finetune.py   # the training script of a trial
    train_config: configs/train/functiongemma_mobile_actions.yaml
    sampler: tpe                     # tpe | random | grid
    n_trials: 20                     # trials of each call; grid: default is the whole grid
    timeout: 3600                    # seconds after which no new trial starts (optional)
    seed: 3407                       # of the sampler
    output_dir: outputs/optuna       # study database, trials and runs: <output_dir>/<study>/
    objective: eval_strict_accuracy   # a metric of the last evaluation (below)
    direction: maximize
    fixed:                           # settings of every trial
      training.max_steps: 300
    space:                           # settings to search
      training.learning_rate: {low: 5.0e-5, high: 5.0e-4, log: true}   # a range
      lora.r: {values: [8, 16, 32, 64]}                                # or a choice

A range is `low`/`high` (`log: true` to sample the exponent; `type: int` for
integers). `grid` needs `values` for every parameter, and tries every combination
once. Every trial gets its own training config, written to
`<output-dir>/<study>/trial-NNN.yaml`: the base config with `fixed` and the sampled
values applied (a wrong path or value fails at the start, before any trial runs). The
metrics a trial can be scored on are the keys of its last evaluation in `log_history`:
`eval_loss`, plus those of the dataset (`eval_strict_accuracy`,
`eval_lenient_accuracy`, `eval_name_accuracy`; the scores of the training rows are
`strict_accuracy` and so on, without `eval_`, for the `mobile-actions` dataset).

The study lives in a SQLite file, so a stopped search resumes with the same command
(trials already done count) and several workers can share it. The runs are in Trackio:
`uv run trackio show --project <project>`.

Examples
--------
Search the learning rate and the LoRA rank with TPE (a smarter sampler than a grid):
    uv run python scripts/train/search_hyperparameters.py \
        --config-path configs/train/search_mobile_actions_tpe.yaml

The first coarse grid, all 9 combinations:
    uv run python scripts/train/search_hyperparameters.py \
        --config-path configs/train/search_mobile_actions_grid.yaml

More trials for a study that already ran: run the same command again, it adds
`n_trials` more (a grid stops by itself when every combination is done).
"""

import argparse
import copy
import json
import subprocess
import sys

import optuna

from omegaconf import DictConfig, OmegaConf

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, model_validator

from lm_toolkit.train.config import TrainConfig, compose_config

MINIMIZED = ("eval_loss",)


class TrialFailed(Exception):
    """A trial whose run left no usable score: it fails, the search goes on."""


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
    script: Path
    train_config: Path
    objective: str
    space: dict[str, ParamSpace]
    project: str | None = None
    sampler: Literal["tpe", "random", "grid"] = "tpe"
    n_trials: int | None = None
    timeout: int | None = None
    seed: int = 3407
    output_dir: Path = Path("outputs/optuna")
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
        description="Hyperparameter search over a training config, with Optuna."
    )
    parser.add_argument(
        "--config-path",
        type=Path,
        required=True,
        help="Search config YAML (configs/train/search_*.yaml).",
    )
    parser.add_argument("overrides", nargs="*", help="Hydra overrides: key=value")
    return parser.parse_args()


def trial_config(base: DictConfig, settings: dict[str, Any]) -> DictConfig:
    """A copy of the training config `base` with `settings` (dotted paths) applied.
    It must be a valid `TrainConfig`: a wrong key or value fails here."""
    config = copy.deepcopy(base)
    for key, value in settings.items():
        OmegaConf.update(config, key, value)
    TrainConfig.model_validate(OmegaConf.to_container(config, resolve=True))
    return config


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
    search = SearchConfig.model_validate(
        compose_config(args.config_path, args.overrides)
    )
    base = OmegaConf.create(compose_config(search.train_config))

    # A wrong path or value in `fixed` or `space` fails here, before any trial runs.
    trial_config(
        base,
        {**search.fixed, **{key: spec.first() for key, spec in search.space.items()}},
    )

    # Our own lines report the trials; Optuna's would repeat them (and print a
    # traceback for a crashed run).
    optuna.logging.set_verbosity(optuna.logging.ERROR)

    out_dir = search.output_dir / search.study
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
        search.sampler, search.space, search.seed + len(study.trials)
    )

    def objective(trial: optuna.Trial) -> float:
        params = {key: suggest(trial, key, spec) for key, spec in search.space.items()}
        # The settings of the trial are in the run's config (Trackio) and in trial-NNN.yaml.
        run_name = f"{search.study}-t{trial.number:03d}"
        runs_dir = out_dir / "runs"
        result_path = runs_dir / run_name / "trainer_state.json"
        result_path.unlink(missing_ok=True)

        config_path = out_dir / f"trial-{trial.number:03d}.yaml"
        settings = {
            **search.fixed,
            **params,
            "training.project": search.project,
            "training.run_name": run_name,
            "training.output_dir": str(runs_dir / run_name),
        }
        OmegaConf.save(trial_config(base, settings), config_path)

        command = [
            sys.executable,
            str(search.script),
            "--config-path",
            str(config_path),
        ]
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

        try:
            history = json.loads(result_path.read_text())["log_history"]
            metrics = [entry for entry in history if "eval_loss" in entry][-1]
            score = metrics[search.objective]
            if not isinstance(score, (int, float)):
                raise TypeError(f"{search.objective} = {score!r}")
        except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
            message = (
                f"no usable `{search.objective}` in {result_path} "
                f"({type(error).__name__}: {error})"
            )
            print(f"[trial {trial.number}] {message}. The search goes on.", flush=True)
            raise TrialFailed(message) from error

        trial.set_user_attr("run_name", run_name)
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                trial.set_user_attr(key, value)
        print(f"[trial {trial.number}] {search.objective} = {score:.4g}", flush=True)
        return score

    study.optimize(
        objective,
        n_trials=search.n_trials,
        timeout=search.timeout,
        catch=(subprocess.CalledProcessError, TrialFailed),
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
