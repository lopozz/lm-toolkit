from .base import (
    UD_PATH,
    UD_REVISION,
    TokenClassificationMetadata,
    UniversalDependenciesPOS,
)


class ISDT(UniversalDependenciesPOS):
    metadata = TokenClassificationMetadata(
        name="ISDT",
        description="Universal POS tagging on the Italian Stanford Dependency Treebank.",
        reference="https://huggingface.co/datasets/universal-dependencies/universal_dependencies/viewer/it_isdt",
        dataset={"path": UD_PATH, "revision": UD_REVISION, "name": "it_isdt"},
        type="TokenClassification",
        category="t2c",
        modalities=["text"],
        eval_splits=["test", "dev"],
        eval_langs=["ita-Latn"],
        main_score="accuracy",
    )
