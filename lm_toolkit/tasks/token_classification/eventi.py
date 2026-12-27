"""EVENTI (EVALITA 2014): event detection and classification on Italian news, read from
the private Hub dataset made by scripts/data/convert_event_corpora.py. Licences differ
per part of the data: see the dataset card."""

from collections.abc import Sequence

from .base import EventCorpus, TokenClassificationMetadata

EVENT_CLASSES = (
    "OCCURRENCE",
    "STATE",
    "I_ACTION",
    "I_STATE",
    "REPORTING",
    "ASPECTUAL",
    "PERCEPTION",
)


def spans(tags: Sequence[str]) -> set[tuple[str, int, int]]:
    """(class, start, end) of each BIO span; a stray I- tag starts a span."""
    found, start, name = set(), None, None
    for i, tag in enumerate([*tags, "O"]):
        inside = start is not None and tag == f"I-{name}"
        if start is not None and not inside:
            found.add((name, start, i))
            start = None
        if tag != "O" and not inside:
            start, name = i, tag[2:]
    return found


class EVENTI(EventCorpus):
    """Event detection and classification (EVALITA 2014): BIO tags over the TimeML
    event class. The score is the strict span F1: an event counts when its extent and
    its class both match."""

    metadata = TokenClassificationMetadata(
        name="EVENTI",
        description="Event detection and classification on Italian news.",
        reference="https://sites.google.com/site/ittimeml/documents",
        dataset={
            "path": "lopozz/eventi-evalita2014",
            "revision": "a6b2ff8947307a82a6267bfb1113e3e232425748",
        },
        type="TokenClassification",
        category="t2c",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["ita-Latn"],
        main_score="score",
        license="multiple",
    )
    labels = ("O", *(f"{p}-{c}" for c in EVENT_CLASSES for p in "BI"))
    ignored = ("B-UNKNOWN", "I-UNKNOWN")

    @classmethod
    def score_labels(cls, gold, predicted):
        hits = n_gold = n_predicted = 0
        for gold_tags, predicted_tags in zip(gold, predicted, strict=True):
            gold_spans, predicted_spans = spans(gold_tags), spans(predicted_tags)
            hits += len(gold_spans & predicted_spans)
            n_gold += len(gold_spans)
            n_predicted += len(predicted_spans)
        assert n_gold, "Cannot score without events"
        precision = hits / n_predicted if n_predicted else 0.0
        recall = hits / n_gold
        f1 = 2 * precision * recall / (precision + recall) if hits else 0.0
        return {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "total": n_gold,
            "score": f1,
        }
