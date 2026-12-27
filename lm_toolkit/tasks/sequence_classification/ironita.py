from mteb.abstasks.task_metadata import TaskMetadata

from .base import UINAUIL_PATH, UINAUIL_REVISION, SequenceClassificationTask


class IronITA(SequenceClassificationTask):
    metadata = TaskMetadata(
        name="IronITA",
        description="Irony detection in Italian tweets (Evalita 2018).",
        reference="https://huggingface.co/datasets/RiTA-nlp/UINAUIL",
        dataset={"path": UINAUIL_PATH, "revision": UINAUIL_REVISION},
        type="Classification",
        category="t2c",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["ita-Latn"],
        main_score="score",
        license="cc-by-nc-sa-4.0",
    )
    files = {"train": "ironita/train.tsv", "test": "ironita/test.tsv"}
    text_columns = ("text",)
    label_columns = ("irony",)  # 0 not ironic, 1 ironic
    labels = ("0", "1")
    metric = "macro_f1"
