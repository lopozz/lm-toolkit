from mteb.abstasks.task_metadata import TaskMetadata

from .base import UINAUIL_PATH, UINAUIL_REVISION, SequenceClassificationTask


class SENTIPOLC(SequenceClassificationTask):
    metadata = TaskMetadata(
        name="SENTIPOLC",
        description="Sentiment polarity of Italian tweets (Evalita 2016).",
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
    files = {"train": "sentipolc/train.tsv", "test": "sentipolc/test.tsv"}
    text_columns = ("text",)
    label_columns = ("opos", "oneg")  # 00 neutral, 01 negative, 10 positive, 11 mixed
    labels = ("00", "01", "10", "11")
    metric = "sentipolc"
