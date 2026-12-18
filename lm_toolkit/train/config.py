"""The config of a fine-tuning run (configs/train/*.yaml), read by scripts/train/unsloth_lora_finetune.py.

One YAML file describes a whole run: the model, the dataset and the settings of LoRA,
the training and the evaluation. The defaults live here, on the fields,
so a config only lists what it changes. An unknown key, a wrong type or an out-of-range
value is an error that names the key, before anything is loaded. `training` is a
trl.SFTConfig: its keys are the arguments of that class (so `eval_steps: 0.1` is an
evaluation every 10% of the run); that includes the tracking (`report_to`,
`project`, `run_name`, `output_dir`, ...).

    config = TrainConfig.from_yaml("configs/train/functiongemma-mobile-actions.yaml")
    config.training.learning_rate

    # A variation of it (what the hyperparameter search does for every trial):
    trial = config.with_overrides({"training.learning_rate": 1e-4, "lora.r": 32})
    trial.to_yaml("outputs/trial.yaml")
"""

from pathlib import Path
from typing import Any

import yaml
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator
from trl import SFTConfig

LINEAR_LAYERS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def compose_config(
    path: str | Path, overrides: list[str] | None = None
) -> dict[str, Any]:
    """Compose a training/search YAML, resolving defaults and interpolations.

    Use a local Hydra context so searches can load several configs without
    changing the working directory or taking over logging and run directories.
    """
    path = Path(path).resolve()
    with initialize_config_dir(version_base="1.3", config_dir=str(path.parent)):
        config = compose(config_name=path.name, overrides=overrides or [])
        data = OmegaConf.to_container(config, resolve=True, throw_on_missing=True)
    if not isinstance(data, dict):
        raise ValueError(f"expected a configuration mapping in {path}")
    return data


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


class EvaluationConfig(Section):
    eval_size: int = Field(
        400,
        ge=0,
        description="Validation rows scored with the dataset's generation metrics. "
        "0 skips them; validation loss still uses the dataset's validation split.",
    )
    train_eval_size: int = Field(
        50,
        ge=0,
        description="Train rows scored with the dataset's metrics, to see overfitting. "
        "0 skips them.",
    )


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
    training: SFTConfig = Field(default_factory=SFTConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)

    @field_validator("training", mode="before")
    @classmethod
    def sft_config(cls, value: Any) -> Any:
        # Built by SFTConfig's own constructor, which is the one Unsloth patches
        # (its defaults for bf16, packing, ...). pydantic would build it from the
        # dataclass fields, with other defaults, and ignore a misspelled key.
        if not isinstance(value, dict):
            return value
        try:
            return SFTConfig(**value)
        except TypeError as error:  # an unknown key
            raise ValueError(f"not an argument of trl.SFTConfig: {error}") from error

    @classmethod
    def from_yaml(
        cls, path: str | Path, overrides: list[str] | None = None
    ) -> "TrainConfig":
        return cls.model_validate(compose_config(path, overrides))

    def to_dict(self) -> dict[str, Any]:
        """Everything, except `training`: only its arguments that differ from a default
        SFTConfig (it has over a hundred, several set by the machine, e.g. `bf16`)."""
        data = self.model_dump(mode="json", exclude={"training"})
        dump = TypeAdapter(SFTConfig).dump_python
        options = dict(mode="json", warnings=False)
        default = dump(SFTConfig(), **options)
        data["training"] = {
            key: value
            for key, value in dump(self.training, **options).items()
            if value != default[key]
        }
        return data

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
