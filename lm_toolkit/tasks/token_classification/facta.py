"""FACTA (EVALITA 2016): event factuality on Italian news, read from the private Hub
dataset made by scripts/data/convert_event_corpora.py. Licences differ per part of the
data: see the dataset card."""

from itertools import product

from .base import EventCorpus, TokenClassificationMetadata

CERTAINTY = ("CERTAIN", "NON_CERTAIN", "UNDERSPECIFIED")
POLARITY = ("POS", "NEG", "UNDERSPECIFIED")
TIME = ("PAST/PRESENT", "FUTURE", "UNDERSPECIFIED")


class FACTA(EventCorpus):
    """Event factuality (EVALITA 2016): each event token carries
    `certainty|polarity|time`, the others `O`. The score is the accuracy on the gold
    event tokens: the exact label is needed, so missing an event counts as wrong."""

    metadata = TokenClassificationMetadata(
        name="FACTA",
        description="Event factuality on Italian news.",
        reference="https://facta-evalita2016.fbk.eu/data",
        dataset={
            "path": "lopozz/facta-evalita2016",
            "revision": "61cf32e87ad3079e2c7a238cf26adc40a2dc5d84",
        },
        type="TokenClassification",
        category="t2c",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["ita-Latn"],
        main_score="score",
        license="multiple",
    )
    labels = ("O", *("|".join(parts) for parts in product(CERTAINTY, POLARITY, TIME)))
    ignored = ("MISSING",)

    @classmethod
    def score_labels(cls, gold, predicted):
        pairs = [
            (g, p)
            for gold_tags, predicted_tags in zip(gold, predicted, strict=True)
            for g, p in zip(gold_tags, predicted_tags, strict=True)
            if g != "O"
        ]
        assert pairs, "Cannot score without events"
        correct = sum(g == p for g, p in pairs)
        accuracy = correct / len(pairs)
        return {
            "accuracy": accuracy,
            "correct": correct,
            "total": len(pairs),
            "score": accuracy,
        }
