"""Training data for retrieval models: combine local MTEB-style retrieval datasets.

Combines one or more local retrieval datasets (corpus/queries/qrels parquet files
under `data/<name>/`, e.g. produced by translator.py) into a single split, with an
optional per-dataset document token-length filter.

`_id` values are namespaced with the dataset name before concatenation, since
different datasets commonly reuse generic ids (e.g. "c0", "q0").

    from lm_toolkit.train.retrieval import DatasetSpec, combine_datasets

    combined = combine_datasets(
        [
            DatasetSpec(name="mmarco_it_75k", max_tokens=400),
            DatasetSpec(name="sberquad_mteb_itquad"),
        ],
        split="train",
    )
    combined["corpus"], combined["queries"], combined["qrels"]
"""

from pathlib import Path

from datasets import Dataset, Value, concatenate_datasets
from pydantic import BaseModel
from transformers import AutoTokenizer

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
DEFAULT_TOKENIZER = "nickprock/splade-bert-base-italian-xxl-uncased-cv"


class DatasetSpec(BaseModel):
    name: str
    min_tokens: int | None = None
    max_tokens: int | None = None


def _load_split(
    data_dir: Path, dataset_name: str, split: str
) -> tuple[Dataset, Dataset, Dataset]:
    dataset_dir = data_dir / dataset_name
    corpus = Dataset.from_parquet(str(dataset_dir / f"{split}_corpus.parquet"))
    queries = Dataset.from_parquet(str(dataset_dir / f"{split}_queries.parquet"))

    # Different source datasets can emit "score" as int32 vs int64, which
    # blocks concatenate_datasets(); normalize to a single type here.
    qrels = Dataset.from_parquet(str(dataset_dir / f"{split}_qrels.parquet"))
    qrels = qrels.cast_column("score", Value("int64"))

    return corpus, queries, qrels


def _prefix_ids(
    corpus: Dataset, queries: Dataset, qrels: Dataset, dataset_name: str
) -> tuple[Dataset, Dataset, Dataset]:
    prefix = f"{dataset_name}::"

    corpus = corpus.map(
        lambda batch: {"_id": [prefix + id_ for id_ in batch["_id"]]},
        batched=True,
    )
    queries = queries.map(
        lambda batch: {"_id": [prefix + id_ for id_ in batch["_id"]]},
        batched=True,
    )
    qrels = qrels.map(
        lambda batch: {
            "query-id": [prefix + id_ for id_ in batch["query-id"]],
            "corpus-id": [prefix + id_ for id_ in batch["corpus-id"]],
        },
        batched=True,
    )

    return corpus, queries, qrels


def _filter_by_token_length(
    corpus: Dataset,
    queries: Dataset,
    qrels: Dataset,
    tokenizer: AutoTokenizer,
    min_tokens: int | None,
    max_tokens: int | None,
) -> tuple[Dataset, Dataset, Dataset]:
    doc_token_lengths = [
        len(ids)
        for ids in tokenizer(list(corpus["text"]), add_special_tokens=True)["input_ids"]
    ]

    def out_of_range(length: int) -> bool:
        if min_tokens is not None and length < min_tokens:
            return True
        if max_tokens is not None and length > max_tokens:
            return True
        return False

    dropped_doc_ids = {
        doc_id
        for doc_id, length in zip(corpus["_id"], doc_token_lengths)
        if out_of_range(length)
    }

    if not dropped_doc_ids:
        return corpus, queries, qrels

    corpus = corpus.filter(lambda row: row["_id"] not in dropped_doc_ids)
    qrels = qrels.filter(lambda row: row["corpus-id"] not in dropped_doc_ids)

    remaining_query_ids = set(qrels["query-id"])
    queries = queries.filter(lambda row: row["_id"] in remaining_query_ids)

    return corpus, queries, qrels


def combine_datasets(
    specs: list[DatasetSpec],
    split: str,
    data_dir: Path = DATA_DIR,
    tokenizer_name: str = DEFAULT_TOKENIZER,
) -> dict[str, Dataset]:
    tokenizer = None
    if any(
        spec.min_tokens is not None or spec.max_tokens is not None for spec in specs
    ):
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    corpora: list[Dataset] = []
    all_queries: list[Dataset] = []
    all_qrels: list[Dataset] = []

    for spec in specs:
        corpus, queries, qrels = _load_split(data_dir, spec.name, split)
        corpus, queries, qrels = _prefix_ids(corpus, queries, qrels, spec.name)

        if spec.min_tokens is not None or spec.max_tokens is not None:
            corpus, queries, qrels = _filter_by_token_length(
                corpus, queries, qrels, tokenizer, spec.min_tokens, spec.max_tokens
            )

        print(
            f"[{spec.name}] {split}: {len(corpus)} documents, "
            f"{len(queries)} queries, {len(qrels)} qrels"
        )

        corpora.append(corpus)
        all_queries.append(queries)
        all_qrels.append(qrels)

    return {
        "corpus": concatenate_datasets(corpora),
        "queries": concatenate_datasets(all_queries),
        "qrels": concatenate_datasets(all_qrels),
    }
