r"""
Fine-tune a causal LM with LoRA (Unsloth) on a dataset of the repo: one run.

This is the unit the hyperparameter search (scripts/train/search_hyperparameters.py)
launches once per trial.

A run is described by its config only (see lm_toolkit/train/config.py for every
setting and its default). The `training` fields have the names of trl.SFTConfig; the
defaults follow Unsloth's LoRA guide (effective batch size 16 = 4 x 4, weight decay
0.01, warmup 5% of the steps).
`lora_alpha` = `r` x `lora_alpha_ratio`, LoRA on all linear layers. To try a variation
copy the config and change it.

At the end the metrics and the config of the run are written to
`<tracking.output_dir>/<run name>/result.json` (without a run name, in `tracking.output_dir`).

Examples
--------
    uv run python scripts/train/unsloth_lora_finetune.py \
        --config-path configs/train/functiongemma-mobile-actions.yml

Another model and dataset: a config with
    model: unsloth/Qwen3-0.6B
    dataset: {name: hf-chat, path: HuggingFaceH4/no_robots, split: train_sft, val_split: test_sft}

Local and Colab runs in the same dashboard (a private Hugging Face Space): set
`tracking.trackio_space_id: your-user/your-trackio-space`.
"""

# Unsloth first: it patches transformers and trl when imported.
from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template, train_on_responses_only

import argparse
import json
import math
import time

from pathlib import Path

from trl import SFTConfig, SFTTrainer

from lm_toolkit.train import TRAIN_DATASETS
from lm_toolkit.train.config import TrainConfig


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
    return parser.parse_args()


def plan_steps(config: TrainConfig, rows: int) -> tuple[int, int]:
    """(max_steps, eval_steps): the steps of the run, rounded up so that the last
    step is an evaluation too."""
    training = config.training
    per_step = (
        training.per_device_train_batch_size * training.gradient_accumulation_steps
    )
    steps = training.max_steps or math.ceil(
        training.num_train_epochs * math.ceil(rows / per_step)
    )
    eval_steps = max(1, math.ceil(steps / config.evaluation.num_evals))
    return math.ceil(steps / eval_steps) * eval_steps, eval_steps


def main() -> None:
    started = time.perf_counter()
    config = TrainConfig.from_yaml(parse_args().config_path)
    run_name = config.tracking.run_name  # None: the tracker names the run
    dataset = TRAIN_DATASETS[config.dataset.name](
        eval_size=config.evaluation.eval_size, **config.dataset.params
    )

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
    print(f"Rows loaded after {time.perf_counter() - started:.0f}s")
    train_text, val_text = (
        dataset.to_text(train, tokenizer),
        dataset.to_text(val, tokenizer),
    )

    print(f"Text built after {time.perf_counter() - started:.0f}s")
    max_steps, eval_steps = plan_steps(config, len(train_text))
    print(
        f"{run_name or config.model}: {len(train_text)} train / {len(val_text)} validation rows, "
        f"{max_steps} steps, evaluating every {eval_steps}"
    )

    training, tracking = config.training, config.tracking
    output_dir = tracking.output_dir / run_name if run_name else tracking.output_dir
    sft_args = dict(
        dataset_text_field="text",
        per_device_train_batch_size=training.per_device_train_batch_size,
        gradient_accumulation_steps=training.gradient_accumulation_steps,
        warmup_steps=training.warmup_steps,
        max_steps=max_steps,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="no",
        learning_rate=training.learning_rate,
        logging_steps=training.logging_steps,
        optim="adamw_8bit",
        weight_decay=training.weight_decay,
        lr_scheduler_type=training.lr_scheduler_type,
        seed=training.seed,
        output_dir=str(output_dir),
        report_to=tracking.report_to,
        project=tracking.project,
    )
    if run_name:
        sft_args["run_name"] = run_name
    if tracking.trackio_space_id:
        sft_args.update(
            trackio_space_id=tracking.trackio_space_id, hub_private_repo=True
        )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_text,
        eval_dataset=val_text,
        args=SFTConfig(**sft_args),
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

    callbacks = (
        dataset.callbacks(trainer, train, val, config.evaluation.train_eval_size)
        if config.evaluation.generate_metrics
        else []
    )
    for callback in callbacks:
        trainer.add_callback(callback)

    stats = trainer.train()

    eval_loss = next(
        entry["eval_loss"]
        for entry in reversed(trainer.state.log_history)
        if "eval_loss" in entry
    )
    metrics = {"eval_loss": eval_loss}
    for callback in callbacks:
        metrics.update(callback.scores)
    print(f"{run_name or config.model}: {json.dumps(metrics)}")

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "result.json").write_text(
        json.dumps(
            {
                "run_name": run_name,
                "max_steps": max_steps,
                "train_runtime": stats.metrics.get("train_runtime"),
                "metrics": metrics,
                "config": config.to_dict(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
