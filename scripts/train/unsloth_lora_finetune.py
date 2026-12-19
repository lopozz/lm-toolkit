r"""
Fine-tune a causal LM with LoRA (Unsloth) on a dataset of the repo: one run.

This is the unit the hyperparameter search (scripts/train/search_hyperparameters.py)
launches once per trial.

A run is described by its config only (see lm_toolkit/train/config.py for every
setting and its default). `training` is a trl.SFTConfig: its keys are the arguments of
that class. The values to start from are in Unsloth's LoRA guide (effective batch size
16, weight decay 0.01, warmup 5% of the steps).
`lora_alpha` = `r` x `lora_alpha_ratio`, LoRA on all linear layers. To try a variation
use a Hydra defaults list or pass overrides such as `training.learning_rate=1e-4`.

The run writes to `training.output_dir`: `config.yaml` (this run's config, written before
the training starts) and the checkpoints the trainer saves (`training.save_strategy`):
the adapter and `trainer_state.json` (the evaluations up to it, and its metric) are in
the best one. Without checkpoints, `trainer_state.json` is written to the output folder.

Examples
--------
    uv run python scripts/train/unsloth_lora_finetune.py \
        --config-path configs/train/functiongemma_mobile_actions.yaml

Another model and dataset: a config with
    model: unsloth/Qwen3-0.6B
    dataset: {name: hf-chat, path: HuggingFaceH4/no_robots, split: train_sft, val_split: test_sft}

Local and Colab runs in the same dashboard (a private Hugging Face Space): set
`training.trackio_space_id: your-user/your-trackio-space` (and `training.hub_private_repo: true`).
"""

# Unsloth first: it patches transformers and trl when imported.
from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template, train_on_responses_only

import argparse
import dataclasses
import json
import math
import time

from pathlib import Path

import yaml

from transformers import EarlyStoppingCallback
from trl import SFTTrainer

from lm_toolkit.train import TRAIN_DATASETS
from lm_toolkit.train.config import TrainConfig, compose_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune a causal LM with LoRA on a dataset of the repo (one run)."
    )
    parser.add_argument(
        "--config-path",
        type=Path,
        required=True,
        help="Training config YAML (configs/train/): everything about the run.",
    )
    parser.add_argument("overrides", nargs="*", help="Hydra overrides: key=value")
    return parser.parse_args()


def main() -> None:
    started = time.perf_counter()
    args = parse_args()
    composed = compose_config(args.config_path, args.overrides)
    config = TrainConfig.model_validate(composed)
    run_name = config.training.run_name  # None: the tracker names the run
    dataset_class = TRAIN_DATASETS[config.dataset.name]
    dataset = dataset_class(**config.dataset_parameters(dataset_class))

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=config.model,
        max_seq_length=config.max_seq_length,
        load_in_4bit=config.load_in_4bit,
        load_in_8bit=False,
        load_in_16bit=not config.load_in_4bit,
        full_finetuning=False,
    )
    if config.chat_template:
        tokenizer = get_chat_template(tokenizer, chat_template=config.chat_template)
    lora = config.lora
    model = FastLanguageModel.get_peft_model(
        model,
        r=lora.r,
        target_modules=lora.target_modules,
        lora_alpha=round(lora.r * lora.lora_alpha_ratio),
        lora_dropout=lora.lora_dropout,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=config.training.seed,
    )

    print(f"Model loaded in {time.perf_counter() - started:.0f}s")

    train, val = dataset.splits()
    rows = dataset.describe(train, val)
    print(f"Rows loaded after {time.perf_counter() - started:.0f}s")
    train_text, val_text = (
        dataset.to_text(train, tokenizer),
        dataset.to_text(val, tokenizer),
    )

    print(f"Text built after {time.perf_counter() - started:.0f}s")
    training = config.training
    effective_batch = (
        training.per_device_train_batch_size * training.gradient_accumulation_steps
    )
    print(
        f"{run_name or config.model}: {len(train_text)} train / {len(val_text)} validation rows\n"
        f"  {math.ceil(len(train_text) / effective_batch)} steps per epoch "
        f"(effective batch {effective_batch})"
    )

    # `training` as the config says; the script only names the column of the text.
    sft_config = dataclasses.replace(training, dataset_text_field="text")

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_text,
        eval_dataset=val_text,
        args=sft_config,
    )
    print(f"Trainer built after {time.perf_counter() - started:.0f}s")
    if config.train_on_responses_only:
        parts = {
            key: getattr(config, key)
            for key in ("instruction_part", "response_part")
            if getattr(config, key)
        }
        trainer = train_on_responses_only(trainer, **parts)

    print(f"Ready to train after {time.perf_counter() - started:.0f}s")

    callbacks = dataset.callbacks(
        trainer,
        train,
        val,
        eval_size=config.evaluation.eval_size,
        train_eval_size=config.evaluation.train_eval_size,
    )
    if config.evaluation.early_stopping_patience:
        callbacks.append(
            EarlyStoppingCallback(config.evaluation.early_stopping_patience)
        )
    for callback in callbacks:
        trainer.add_callback(callback)

    Path(training.output_dir).mkdir(parents=True, exist_ok=True)
    (Path(training.output_dir) / "config.yaml").write_text(
        yaml.safe_dump(composed, sort_keys=False)
    )
    # Which rows the model was trained and evaluated on (counts, digests of the ids).
    (Path(training.output_dir) / "rows.json").write_text(
        json.dumps(rows, indent=2) + "\n"
    )

    trainer.train()

    # With checkpoints, the adapter and `trainer_state.json` are in the best one. Without
    # them (the searches) the history of the evaluations goes to the output folder.
    if training.save_strategy.value == "no":
        trainer.save_state()


if __name__ == "__main__":
    main()
