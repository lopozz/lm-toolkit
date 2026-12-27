"""Fine-tune an encoder for an Italian sequence-classification task (full fine-tuning).

    uv run python scripts/train/sequence_classification.py \
      --config-path configs/train/sequence_classification.yaml \
      dataset.name=IronITA model=jhu-clsp/mmBERT-base training.seed=0

`dataset.name` is a name of lm_toolkit/tasks/sequence_classification: the class gives the data
(a pinned revision), its columns and its labels. The config says everything else about the
run; the key=value arguments are Hydra overrides of it. The model is trained on the `train`
split and scored on the `test` split after every epoch (`trainer_state.json`, which the
search reads). The epoch with the best score is saved to `training.output_dir`, with this
run's `config.yaml`; the checkpoints of the epochs are deleted. Every parameter is trained, embeddings included, unless `freeze_embeddings` is set.
"""

import argparse
import shutil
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
    parser.add_argument("--config-path", type=Path, required=True)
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
    trainer.train()
    print(f"Best test score: {trainer.evaluate()['eval_score']:.4f}")
    trainer.save_state()  # trainer_state.json: the search reads the last evaluation
    trainer.save_model(output)
    tokenizer.save_pretrained(output)
    (output / "config.yaml").write_text(yaml.safe_dump(composed, sort_keys=False))
    for checkpoint in output.glob("checkpoint-*"):
        shutil.rmtree(checkpoint)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
