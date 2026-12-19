from .base import (
    UD_PATH,
    UD_REVISION,
    TokenClassificationMetadata,
    UniversalDependenciesPOS,
)


class PoSTWITA(UniversalDependenciesPOS):
    metadata = TokenClassificationMetadata(
        name="PoSTWITA",
        description="Universal POS tagging on Italian tweets.",
        reference="https://huggingface.co/datasets/universal-dependencies/universal_dependencies/viewer/it_postwita",
        dataset={"path": UD_PATH, "revision": UD_REVISION, "name": "it_postwita"},
        type="TokenClassification",
        category="t2c",
        modalities=["text"],
        eval_splits=["test", "dev"],
        eval_langs=["ita-Latn"],
        main_score="accuracy",
    )
