from mteb.abstasks.task_metadata import TaskMetadata

from .base import SequenceClassificationTask


class TextualEntailment(SequenceClassificationTask):
    metadata = TaskMetadata(
        name="TextualEntailment",
        description="Textual entailment between Italian Wikipedia sentences (Evalita 2009).",
        reference="https://huggingface.co/datasets/evalitahf/textual_entailment",
        dataset={
            "path": "evalitahf/textual_entailment",
            "revision": "0a8682cc9db5e906374d79cc218b92dac04d7567",
        },
        type="PairClassification",
        category="t2c",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["ita-Latn"],
        main_score="score",
        license="cc-by-nc-sa-4.0",
    )
    # 400 labelled pairs ("valid.jsonl") to train on, 400 to test.
    files = {"train": "valid.jsonl", "test": "test.jsonl"}
    text_columns = ("text1", "text2")
    label_columns = ("entailment",)  # SI the second sentence follows from the first
    labels = ("NO", "SI")
    metric = "macro_f1"
