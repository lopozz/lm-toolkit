"""The config of a fine-tuning run (configs/train/*.yaml), read by scripts/train/causal_lm.py.

One YAML file describes a whole run: the model, the dataset and the settings of LoRA,
the training and the evaluation. The defaults live here, on the fields,
so a config only lists what it changes. An unknown key, a wrong type or an out-of-range
value is an error that names the key, before anything is loaded. `training` is a
trl.SFTConfig: its keys are the arguments of that class (so `eval_steps: 0.1` is an
evaluation every 10% of the run); that includes the tracking (`report_to`,
`project`, `run_name`, `output_dir`, ...).

    config = CausalLMTrainConfig.from_yaml("configs/train/functiongemma_mobile_actions.yaml")
    config.training.learning_rate

    # A variation of it, with Hydra overrides:
    config = CausalLMTrainConfig.from_yaml(
        "configs/train/functiongemma_mobile_actions.yaml",
        ["training.learning_rate=1e-4", "lora.r=32"],
    )
"""

from pathlib import Path
from typing import Any, ClassVar

import yaml
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from transformers import TrainingArguments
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
    return resolve_model(resolve_dataset(data))


def resolve_model(data: dict[str, Any]) -> dict[str, Any]:
    """`model_config: configs/model/x.yml`: the model, its `system_prompt` and its
    `tool_call_parser` are the ones the benchmark uses (that file, read by
    `tool_call.py`), so that training and benchmarking use the same model and
    format. A key set in the training config itself wins over the file."""
    path = data.pop("model_config", None)
    if path is None:
        return data
    file = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    shared = {
        key: file[key]
        for key in ("model", "system_prompt", "tool_call_parser")
        if key in file
    }
    return {**shared, **data}


def resolve_dataset(data: dict[str, Any]) -> dict[str, Any]:
    """`dataset: {config: configs/ds/text/x.yml, ...}`: the dataset, and how its rows are split,
    come from that benchmark config (the one `tool_call.py` reads), so that
    training and benchmarking use the same rows. The settings of the training config
    (`train_size`, ...) are added to those of the file, and the result replaces the
    section: a run's saved `config.yaml` says everything about the rows."""
    section = data.get("dataset")
    if not isinstance(section, dict) or "config" not in section:
        return data
    file = yaml.safe_load(Path(section["config"]).read_text(encoding="utf-8"))
    entry = {
        key: value for key, value in file.items() if key not in ("num_tools", "tasks")
    }
    entry["name"] = entry.pop("dataset")
    own = {key: value for key, value in section.items() if key != "config"}
    both = sorted(set(entry) & set(own))
    if both:
        raise ValueError(
            f"{both} are set in {section['config']} and in the train config"
        )
    return {**data, "dataset": {**entry, **own}}


class Section(BaseModel):
    # A misspelled key in the YAML is an error, not a setting that is ignored.
    model_config = ConfigDict(extra="forbid")


class DatasetConfig(BaseModel):
    """`name` is a key of the dataset registry of the training script (it says which);
    the other keys are the parameters of that dataset class."""

    model_config = ConfigDict(extra="allow")

    name: str

    @property
    def params(self) -> dict[str, Any]:
        return dict(self.model_extra or {})


class BaseTrainConfig(Section):
    """What every training config has: the model and `training`, the arguments of the
    Hugging Face trainer. The hyperparameter search sets `training.output_dir`, `run_name`,
    `project` and `report_to` and reads the `trainer_state.json` the run leaves there, so a
    training script takes a config of this class (or of a subclass)."""

    # The class `training` is built with; a subclass sets its own (trl.SFTConfig, ...).
    training_class: ClassVar[type] = TrainingArguments

    model: str = Field(description="Hugging Face id or local path of the model.")
    dataset: DatasetConfig
    training: TrainingArguments = Field(default_factory=TrainingArguments)

    @classmethod
    def datasets(cls) -> dict[str, type]:
        """The dataset registry of the training script: a name -> class dictionary."""
        raise NotImplementedError

    @model_validator(mode="after")
    def known_dataset(self) -> "BaseTrainConfig":
        names = self.datasets()
        if self.dataset.name not in names:
            raise ValueError(
                f"unknown dataset {self.dataset.name!r}; one of {sorted(names)}"
            )
        return self

    @field_validator("training", mode="before")
    @classmethod
    def build_training(cls, value: Any) -> Any:
        # Built by the class's own constructor (SFTConfig's is the one Unsloth patches,
        # with its defaults for bf16, packing, ...). pydantic would build it from the
        # dataclass fields, with other defaults, and ignore a misspelled key.
        if not isinstance(value, dict):
            return value
        try:
            return cls.training_class(**value)
        except TypeError as error:  # an unknown key
            name = cls.training_class.__name__
            raise ValueError(f"not an argument of {name}: {error}") from error

    @classmethod
    def from_yaml(
        cls, path: str | Path, overrides: list[str] | None = None
    ) -> "BaseTrainConfig":
        return cls.model_validate(compose_config(path, overrides))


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
        ge=-1,
        description="Validation rows scored with the dataset's generation metrics. "
        "-1: all of them; 0 skips them (validation loss still uses the dataset's "
        "whole validation split).",
    )
    train_eval_size: int = Field(
        50,
        ge=-1,
        description="Train rows scored with the dataset's metrics, to see overfitting. "
        "-1: all of them; 0 skips them.",
    )
    early_stopping_patience: int | None = Field(
        None,
        ge=1,
        description="Stop training when `training.metric_for_best_model` has not "
        "improved for this many evaluations in a row. Unset: train to the end.",
    )


class CausalLMTrainConfig(BaseTrainConfig):
    model: str = Field(
        description="Hugging Face id or local path of the model. From `model_config` "
        "unless set here."
    )
    system_prompt: str | None = Field(
        None,
        description="The system message of a dataset that uses the model's (the "
        "benchmark's `uses_model_system_prompt`). From `model_config` unless set here.",
    )
    tool_call_parser: str | None = Field(
        None,
        description="Parser of the calls the model writes, for the generation metrics "
        "(lm_toolkit/tasks/tool_call/parsers.py). From `model_config` unless set here.",
    )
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
    training_class: ClassVar[type] = SFTConfig
    training: SFTConfig = Field(default_factory=SFTConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)

    @classmethod
    def datasets(cls) -> dict[str, type]:
        from lm_toolkit.train import TRAIN_DATASETS

        return TRAIN_DATASETS

    def dataset_parameters(self, dataset_class) -> dict[str, Any]:
        """The parameters of the dataset class: those of the `dataset` section, and the
        model's prompt and parser when it is a tool-calling dataset that takes them."""
        from lm_toolkit.tasks.tool_call import AbsToolCallDataset

        parameters = dict(self.dataset.params)
        if issubclass(dataset_class, AbsToolCallDataset):
            if self.tool_call_parser:
                parameters.setdefault("tool_call_parser", self.tool_call_parser)
            if self.system_prompt and dataset_class.uses_model_system_prompt:
                parameters.setdefault("system_prompt", self.system_prompt)
        return parameters


class ClassificationTrainConfig(BaseTrainConfig):
    """A sequence- or token-classification run (scripts/train/*_classification.py)."""

    revision: str | None = Field(
        None, description="Hub revision of the model and the tokenizer."
    )
    max_length: int = Field(
        128, ge=3, description="Texts are cut after this many sub-tokens."
    )
    freeze_embeddings: bool = Field(
        False, description="True: the embedding matrix stays as it is."
    )


class SequenceClassificationTrainConfig(ClassificationTrainConfig):
    @classmethod
    def datasets(cls) -> dict[str, type]:
        from lm_toolkit.tasks.sequence_classification import TASKS

        return TASKS


class TokenClassificationTrainConfig(ClassificationTrainConfig):
    @classmethod
    def datasets(cls) -> dict[str, type]:
        from lm_toolkit.tasks.token_classification import TASKS

        return TASKS
