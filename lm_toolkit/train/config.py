"""The config of a fine-tuning run (configs/train/*.yml), read by scripts/train/unsloth_lora_finetune.py.

One YAML file describes a whole run: the model, the dataset and the settings of LoRA,
the training, the evaluation and the tracking. The defaults live here, on the fields,
so a config only lists what it changes. An unknown key, a wrong type or an out-of-range
value is an error that names the key, before anything is loaded. The `training` fields
have the names of trl.SFTConfig.

    config = TrainConfig.from_yaml("configs/train/functiongemma-mobile-actions.yml")
    config.training.learning_rate

    # A variation of it (what the hyperparameter search does for every trial):
    trial = config.with_overrides({"training.learning_rate": 1e-4, "lora.r": 32})
    trial.to_yaml("outputs/trial.yml")
"""

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

LINEAR_LAYERS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


class Section(BaseModel):
    # A misspelled key in the YAML is an error, not a setting that is ignored.
    model_config = ConfigDict(extra="forbid")


class LoraConfig(Section):
    r: int = Field(16, ge=1, description="LoRA rank.")
    lora_alpha_ratio: float = Field(
        1.0, gt=0, description="lora_alpha = r x ratio (Unsloth's guide: 1 or 2)."
    )
    lora_dropout: float = Field(0.0, ge=0, lt=1)
    target_modules: list[str] = Field(
        default_factory=lambda: list(LINEAR_LAYERS),
        description="Layers that get LoRA: all the linear layers by default.",
    )


class TrainingConfig(Section):
    """Fields named like the arguments of trl.SFTConfig that the script fills from them
    (`optim`, `save_strategy` and the evaluation schedule are set by the script)."""

    learning_rate: float = Field(2e-4, gt=0)
    num_train_epochs: float = Field(
        1.0, gt=0, description="Passes over the train rows (ignored with max_steps)."
    )
    max_steps: int | None = Field(
        None,
        ge=1,
        description="Optimizer steps. Rounded up to a multiple of the evaluation interval.",
    )
    per_device_train_batch_size: int = Field(4, ge=1)
    gradient_accumulation_steps: int = Field(4, ge=1)
    warmup_steps: float = Field(
        0.05,
        ge=0,
        description="Below 1: a ratio of the steps of the run; from 1: a number of steps.",
    )
    weight_decay: float = Field(0.01, ge=0)
    lr_scheduler_type: str = "linear"
    seed: int = 3407
    logging_steps: int = Field(5, ge=1)


class EvaluationConfig(Section):
    eval_size: int = Field(
        400,
        ge=0,
        description="Validation rows: the first ones of the train rows, when the "
        "dataset has no validation split of its own.",
    )
    num_evals: int = Field(
        3,
        ge=1,
        description="Evaluations per run, evenly spaced, the last at the last step. "
        "A dataset with generation metrics generates the validation rows each time.",
    )
    train_eval_size: int = Field(
        50,
        ge=0,
        description="Train rows scored with the dataset's metrics, to see overfitting. "
        "0 skips them.",
    )
    generate_metrics: bool = Field(
        True,
        description="Score the dataset's own metrics (for Mobile Actions: generate the "
        "calls and score them) at every evaluation. False: only the evaluation loss, "
        "which is much faster; a search on `eval_loss` doesn't need the rest.",
    )


class TrackingConfig(Section):
    report_to: str = Field("trackio", description="`none` to disable.")
    project: str = "finetune"
    run_name: str | None = Field(
        None, description="Name of the run; unset, the tracker picks one."
    )
    trackio_space_id: str | None = Field(
        None,
        description="Hugging Face Space (user/name) shared by every machine that logs "
        "to the same project. Needs a Hugging Face login. The Space is private.",
    )
    output_dir: Path = Path("outputs/finetune")


class DatasetConfig(BaseModel):
    """`name` is a key of lm_toolkit.train.TRAIN_DATASETS; the other keys are the
    parameters of that dataset class."""

    model_config = ConfigDict(extra="allow")

    name: str

    @field_validator("name")
    @classmethod
    def known_dataset(cls, name: str) -> str:
        from lm_toolkit.train import TRAIN_DATASETS

        if name not in TRAIN_DATASETS:
            raise ValueError(
                f"unknown dataset {name!r}; one of {sorted(TRAIN_DATASETS)}"
            )
        return name

    @property
    def params(self) -> dict[str, Any]:
        return dict(self.model_extra or {})


class TrainConfig(Section):
    model: str = Field(description="Hugging Face id or local path of the model.")
    dataset: DatasetConfig
    max_seq_length: int = Field(4096, ge=1)
    load_in_4bit: bool = Field(
        False, description="QLoRA: 4-bit weights, about a quarter of the memory."
    )
    chat_template: str | None = Field(
        None, description="Chat template to set on the tokenizer (Unsloth's names)."
    )
    # Train on the answers only: Unsloth finds the markers of the chat template by
    # itself; set the two parts for a template it doesn't know.
    train_on_responses_only: bool = True
    instruction_part: str | None = None
    response_part: str | None = None

    lora: LoraConfig = Field(default_factory=LoraConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TrainConfig":
        with Path(path).open("r", encoding="utf-8") as f:
            return cls.model_validate(yaml.safe_load(f) or {})

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    def to_yaml(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            yaml.safe_dump(self.to_dict(), sort_keys=False), encoding="utf-8"
        )

    def with_overrides(self, overrides: dict[str, Any]) -> "TrainConfig":
        """A validated copy with `overrides` applied: keys are paths separated by dots
        (`{"training.learning_rate": 1e-4, "dataset.val_split": "test"}`)."""
        data = self.to_dict()
        for path, value in overrides.items():
            *parents, key = path.split(".")
            node = data
            for part in parents:
                node = node.setdefault(part, {})
                if not isinstance(node, dict):
                    raise ValueError(f"cannot set {path!r}: {part!r} is not a section")
            node[key] = value
        return type(self).model_validate(data)
