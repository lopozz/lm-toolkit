from mteb.abstasks.task_metadata import TaskMetadata

from .base import UINAUIL_PATH, UINAUIL_REVISION, SequenceClassificationTask


class HaSpeeDe2(SequenceClassificationTask):
    metadata = TaskMetadata(
        name="HaSpeeDe2",
        description="Hate speech detection in Italian tweets and news headlines (Evalita 2020).",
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
    # The "development" file is the labelled training set of the task.
    files = {
        "train": "haspeede2/taskAB_development.tsv",
        "test": "haspeede2/taskAB_reference_test.tsv",
    }
    text_columns = ("full_text",)
    label_columns = ("hs",)  # 0 not hateful, 1 hateful
    labels = ("0", "1")
    metric = "macro_f1"
