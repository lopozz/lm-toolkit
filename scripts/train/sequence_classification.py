"""Fine-tune an encoder for an Italian sequence-classification task (full fine-tuning).

    uv run python scripts/train/sequence_classification.py \
      --config-path configs/train/sequence_classification.yaml \
      dataset.name=IronITA model=jhu-clsp/mmBERT-base training.seed=0

`dataset.name` is a name of lm_toolkit/tasks/sequence_classification: the class gives the data
(a pinned revision), its columns and its labels. The config says everything else about the
run; the key=value arguments are Hydra overrides of it. The model is trained on the `train`
split and scored on the `test` split after every epoch. Every parameter is trained,
embeddings included, unless `freeze_embeddings` is set.

The output is what the trainer saves (`training.save_strategy`), as in causal_lm.py: the
`checkpoint-*` folders of `training.output_dir` (the best epoch and the last one; the
`trainer_state.json` of a checkpoint names the best, `best_model_checkpoint`), next to this
run's `config.yaml`. With `training.save_strategy: "no"` (the hyperparameter search sets it)
there are no checkpoints, only `trainer_state.json` and `config.yaml`, and the score is the
last epoch's: the trainer cannot load the best epoch then (`training.load_best_model_at_end`
is false).
"""

import argparse
from pathlib import Path

import numpy as np
import yaml
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    set_seed,
)

from lm_toolkit.train.config import SequenceClassificationTrainConfig, compose_config


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config-path",
        type=Path,
        default=Path("configs/train/sequence_classification.yaml"),
    )
    parser.add_argument("overrides", nargs="*", help="Hydra overrides: key=value")
    return parser.parse_args()


def main():
    args = parse_args()
    composed = compose_config(args.config_path, args.overrides)
    config = SequenceClassificationTrainConfig.model_validate(composed)
    dataset = config.datasets()[config.dataset.name](**config.dataset.params)
    training = config.training
    output = Path(training.output_dir)
    assert not output.exists(), f"{output} already exists"
    set_seed(training.seed)
    labels = list(dataset.labels)
    label2id = {label: i for i, label in enumerate(labels)}

    tokenizer = AutoTokenizer.from_pretrained(config.model, revision=config.revision)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.model,
        revision=config.revision,
        num_labels=len(labels),
        id2label=dict(enumerate(labels)),
        label2id=label2id,
    )
    if config.freeze_embeddings:
        model.get_input_embeddings().weight.requires_grad_(False)

    def encode(batch):
        encoded = tokenizer(
            *[batch[column] for column in dataset.text_columns],
            truncation=True,
            max_length=config.max_length,
        )
        encoded["labels"] = [label2id[label] for label in batch["label"]]
        return encoded

    train, test = (
        rows.map(encode, batched=True, remove_columns=rows.column_names)
        for rows in dataset.splits()
    )

    def compute_metrics(prediction):
        logits, gold = prediction
        return dataset.score_labels(
            [labels[i] for i in gold], [labels[i] for i in np.argmax(logits, axis=-1)]
        )

    trainer = Trainer(
        model=model,
        args=training,
        train_dataset=train,
        eval_dataset=test,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
        processing_class=tokenizer,
    )
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.yaml").write_text(yaml.safe_dump(composed, sort_keys=False))
    trainer.train()
    print(f"Test score: {trainer.evaluate()['eval_score']:.4f}")
    # With checkpoints, the trainer_state.json of each is in it. Without them (the
    # searches) the history of the evaluations goes to the output folder.
    if training.save_strategy.value == "no":
        trainer.save_state()
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
