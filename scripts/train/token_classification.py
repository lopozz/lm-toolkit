"""Fine-tune an encoder for Italian token classification on one task: UPOS tagging
(Universal Dependencies treebanks ISDT and PoSTWITA) or events (EVENTI, FACTA).

    uv run python scripts/train/token_classification.py --config-path configs/train/token_classification.yaml \
      model=jhu-clsp/mmBERT-base dataset.name=ISDT training.seed=0

The config (configs/train/token_classification.yaml) says everything about the run; the key=value
arguments are Hydra overrides of it. The model is trained on the `train` split and scored
on the `test` split after every epoch (`trainer_state.json`, which the search reads). The
epoch with the best `score` of the task (accuracy, or span F1 for EVENTI) is saved to `training.output_dir`, together with this run's
`config.yaml`; the checkpoints of the epochs are deleted. Every parameter is trained, embeddings included, unless `freeze_embeddings`
is set.
"""

import argparse
import shutil
from pathlib import Path

import numpy as np
import yaml
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    set_seed,
)

from lm_toolkit.train.config import TokenClassificationTrainConfig, compose_config


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config-path",
        type=Path,
        default=Path("configs/train/token_classification.yaml"),
    )
    parser.add_argument("overrides", nargs="*", help="Hydra overrides: key=value")
    return parser.parse_args()


def main():
    args = parse_args()
    composed = compose_config(args.config_path, args.overrides)
    config = TokenClassificationTrainConfig.model_validate(composed)
    dataset = config.datasets()[config.dataset.name](**config.dataset.params)
    training = config.training
    output = Path(training.output_dir)
    assert not output.exists(), f"{output} already exists"
    set_seed(training.seed)
    labels = list(dataset.labels)
    label2id = {label: i for i, label in enumerate(labels)}

    tokenizer = AutoTokenizer.from_pretrained(
        config.model, revision=config.revision, use_fast=True
    )
    model = AutoModelForTokenClassification.from_pretrained(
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
            batch["tokens"],
            is_split_into_words=True,
            truncation=True,
            max_length=config.max_length,
        )
        label_ids = []
        for i, tags in enumerate(batch["labels"]):
            previous = None
            row = []
            for word_id in encoded.word_ids(batch_index=i):
                # Only the first sub-token of a word is labelled, as in evaluation.
                first = word_id is not None and word_id != previous
                keep = first and tags[word_id] not in dataset.ignored
                row.append(label2id[tags[word_id]] if keep else -100)
                previous = word_id
            label_ids.append(row)
        encoded["labels"] = label_ids
        return encoded

    train, test = (
        rows.map(encode, batched=True, remove_columns=rows.column_names)
        for rows in dataset.splits()
    )

    def compute_metrics(prediction):
        logits, label_ids = prediction
        predicted = np.argmax(logits, axis=-1)
        gold_sequences, predicted_sequences = [], []
        for gold_row, predicted_row in zip(label_ids, predicted, strict=True):
            keep = gold_row != -100
            gold_sequences.append([labels[i] for i in gold_row[keep]])
            predicted_sequences.append([labels[i] for i in predicted_row[keep]])
        return dataset.score_labels(gold_sequences, predicted_sequences)

    trainer = Trainer(
        model=model,
        args=training,
        train_dataset=train,
        eval_dataset=test,
        data_collator=DataCollatorForTokenClassification(tokenizer),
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
