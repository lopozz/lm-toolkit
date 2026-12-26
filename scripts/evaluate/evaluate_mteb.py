r"""
Evaluate dense, BM25 and sparse (SPLADE-style) retrieval models with native MTEB.

Model loading (first match wins):
    - `--model A+B[+C...]` fuses the saved predictions of previously evaluated
      models A, B, ... with reciprocal rank fusion (`RRFSearch`, `--rrf-k`,
      default 60). Nothing is loaded or encoded;
    - `--llama-server-url` encodes with a dense model served by `llama-server`
      (e.g. a GGUF) through `LlamaServerEncoder`; `--model` is then only the name
      the results are stored under;
    - a local audio-encoder directory (`models/Voxtral-Mini-3B-2507-encoder`,
      `models/parakeet-ctc-0.6b`) is loaded by `lm_toolkit.audio_encoders`, which
      mean-pools the encoder's frames; results are stored under the directory's name;
    - a local plain Hugging Face directory (a `config.json`, no `modules.json`, e.g. the
      output of `scripts/export/load_what_you_need.py`, with or without `--keep-head`)
      is mean-pooled as a dense model, like the same model loaded by its Hub name; its
      results are stored under the directory's path;
    - `--inference-free` (or a local sentence-transformers checkpoint, such as a
      trained SPLADE model, which has a `modules.json`) builds a custom
      `SparseEncoder` (static query route) and wraps it in MTEB's
      `SparseEncoderWrapper`;
    - everything else uses `mteb.get_model(model_name)`, which auto-detects
      dense, BM25 and sparse models.

`--max-active-dims` is forwarded to `SparseEncoder.encode` through MTEB's
`encode_kwargs`, so it prunes both queries and documents.

Each task retries recoverable CUDA OOMs independently: SparseEncoder models
first enable `save_to_cpu`, then all models halve the encoding batch size down
to 1. Exhausted tasks are reported and skipped. Other errors still propagate.
Retries start from the requested settings for each task. MTEB caches successful
results and their encoding settings; OOM histories are appended to
`--results-dir/<model>/oom_retries.jsonl`. Model-loading OOMs are not retried.

Results are cached under `--results-dir/<model>/<revision>`, and each run's
rankings are saved in `--results-dir/<model>/prediction_folder`, which is what
RRF reads. A fused run is stored as `<A>+<B>` with revision `<revA>+<revB>`, so
`--rrf-k` is not part of the cache key (use `--overwrite-strategy always` to
recompute with another k).

Examples
--------
BM25 baseline:
    uv run python scripts/evaluate/evaluate_mteb.py \
        --model mteb/baseline-bm25s

SPLADE model:
    uv run python scripts/evaluate/evaluate_mteb.py \
        --model lopozz/splade-bert-base-italian-xxl-uncased

SPLADE model, inference-free queries and top-64 pruning:
    uv run python scripts/evaluate/evaluate_mteb.py \
        --model nickprock/splade-bert-base-italian-xxl-uncased-cv \
        --inference-free

Dense model:
    uv run python scripts/evaluate/evaluate_mteb.py \
        --model google/embeddinggemma-300m --batch-size 32

Audio encoder (a local directory, speech tasks), from its model config:
    uv run python scripts/evaluate/evaluate_mteb.py \
        --model-config configs/model/parakeet-ctc-0.6b.yml \
        --config-path configs/ds/audio/mteb-speech-eng.yml

GGUF dense model served by llama-server. Start the server first, e.g. with
Docker (--host 0.0.0.0 is needed to reach it from outside the container;
-c / -np = 8192 / 4 gives 2048 tokens per request):
    docker run --rm --gpus all -p 8080:8080 \
        -v ~/.cache/llama.cpp:/root/.cache/llama.cpp \
        ghcr.io/ggml-org/llama.cpp:server-cuda \
        -hf ggml-org/embeddinggemma-300M-GGUF --embedding --pooling mean \
        -np 8 -c 16384 -b 2048 -ub 2048 -ngl 99 --host 0.0.0.0 --port 8080
Then run (use a distinct --model name, it is only the results label):
    uv run python scripts/evaluate/evaluate_mteb.py \
        --model google/embeddinggemma-300m-Q8_0 \
        --llama-server-url http://localhost:8080

Reciprocal rank fusion of previous runs, joined with '+' (each run must have
been evaluated before, so its prediction_folder exists under --results-dir):
    uv run python scripts/evaluate/evaluate_mteb.py \
        --model mteb/baseline-bm25s+google/embeddinggemma-300m --rrf-k 60
"""

import json
import yaml
import mteb
import torch
import requests
import argparse
import gc

import numpy as np
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from datetime import datetime, timezone
from mteb.models import ModelMeta
from mteb.models.model_meta import ScoringFunction
from collections import defaultdict
from huggingface_hub import file_exists
from mteb.models.abs_encoder import AbsEncoder
from mteb.models.sentence_transformer_wrapper import (
    SentenceTransformerEncoderWrapper,
    SparseEncoderWrapper,
)
from mteb.types import PromptType
from mteb.results.model_result import ModelResult
from mteb.results.task_result import TaskError
from sentence_transformers import SparseEncoder
from sentence_transformers.sentence_transformer.modules import Router, Transformer
from sentence_transformers.sparse_encoder.modules import (
    SparseStaticEmbedding,
    SpladePooling,
)

from lm_toolkit.audio_encoders import load_audio_encoder
from lm_toolkit.tasks.retrieval import CUSTOM_TASKS


class LlamaCppServerEncoder(AbsEncoder):
    """MTEB dense encoder backed by a running `llama-server` (e.g. a GGUF model).

    The server must run with `--embedding --pooling mean` (see the module
    docstring for a Docker command). Its per-request context is `-c / -np`, e.g.
    8192 / 4 = 2048 tokens, matching `max_tokens`. Texts are sent
    to `<url>/v1/embeddings` with EmbeddingGemma's retrieval prompts, then
    L2-normalised. A text that exceeds the server's limit is truncated to
    `max_tokens` with the server's own tokenizer and retried.
    """

    QUERY_PREFIX = "task: search result | query: "
    DOCUMENT_PREFIX = "title: none | text: "

    def __init__(
        self,
        name: str,
        base_url: str,
        max_tokens: int = 2048,
        timeout: float = 600.0,
        concurrency: int = 8,
    ):
        self.base_url = base_url.rstrip("/")
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.concurrency = max(1, concurrency)
        # One pooled session shared by all worker threads (the default pool of 10
        # connections would otherwise cap the concurrency).
        self.session = requests.Session()
        adapter = requests.adapters.HTTPAdapter(
            pool_connections=self.concurrency, pool_maxsize=self.concurrency
        )
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)
        self.mteb_model_meta = ModelMeta.create_empty(
            {
                "name": name,
                "revision": self._server_model_id(),
                "similarity_fn_name": ScoringFunction.COSINE,
            }
        )

    def _server_model_id(self) -> str:
        """Identifier of the model the server loaded (its GGUF file), as revision."""
        try:
            r = self.session.get(f"{self.base_url}/v1/models", timeout=30)
            r.raise_for_status()
            return Path(str(r.json()["data"][0]["id"])).name
        except Exception as e:
            raise ConnectionError(
                f"Cannot reach llama-server at {self.base_url} ({e}). Is it running "
                "with --embedding?"
            ) from e

    def _post(self, route: str, payload: dict) -> dict:
        r = self.session.post(
            f"{self.base_url}{route}", json=payload, timeout=self.timeout
        )
        r.raise_for_status()
        return r.json()

    def _embed(self, texts: list[str]) -> np.ndarray:
        data = self._post("/v1/embeddings", {"input": texts})["data"]
        data = sorted(data, key=lambda d: d["index"])
        return np.array([d["embedding"] for d in data], dtype=np.float32)

    def _truncate(self, text: str) -> str:
        # Leave room for the prompt prefix and special tokens.
        budget = self.max_tokens - 32
        tokens = self._post("/tokenize", {"content": text, "add_special": False})[
            "tokens"
        ]
        if len(tokens) <= budget:
            return text
        return self._post("/detokenize", {"tokens": tokens[:budget]})["content"]

    def _embed_with_fallback(self, texts: list[str]) -> np.ndarray:
        try:
            return self._embed(texts)
        except requests.HTTPError:
            # Usually "input is too large": retry one by one, truncating if needed.
            rows = []
            for text in texts:
                try:
                    rows.append(self._embed([text])[0])
                except requests.HTTPError:
                    rows.append(self._embed([self._truncate(text)])[0])
            return np.stack(rows)

    def encode(
        self,
        inputs,
        *,
        task_metadata,
        hf_split,
        hf_subset,
        prompt_type: PromptType | None = None,
        **kwargs,
    ) -> np.ndarray:
        prefix = (
            self.QUERY_PREFIX
            if prompt_type == PromptType.query
            else self.DOCUMENT_PREFIX
        )
        texts = [prefix + (t or "") for batch in inputs for t in batch["text"]]
        batch_size = kwargs.get("batch_size", 16)
        batches = [texts[i : i + batch_size] for i in range(0, len(texts), batch_size)]
        # `map` yields results in submission order, so row order is preserved.
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            chunks = list(pool.map(self._embed_with_fallback, batches))
        emb = np.concatenate(chunks) if chunks else np.zeros((0, 0), np.float32)
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        return emb / np.clip(norms, 1e-12, None)


class RRFSearch:
    """MTEB `SearchProtocol` model fusing saved predictions with reciprocal rank fusion.

    score(d) = sum_over_runs 1 / (k + rank_run(d)), with 1-based ranks. Documents
    missing from a run's top-k list contribute nothing for that run. No corpus
    encoding happens: it only reads `<task>_predictions.json` from each run's
    prediction folder.
    """

    def __init__(self, run_names: list[str], results_dir: Path, k: int = 60):
        self.run_names = run_names
        self.results_dir = results_dir
        self.k = k
        name = "+".join(r.replace("/", "__") for r in run_names)
        revision = "+".join(str(self._run_revision(r)) for r in run_names)
        self.mteb_model_meta = ModelMeta.create_empty(
            {"name": name, "revision": revision}
        )

    def _run_revision(self, run: str) -> str | None:
        """Revision the run was evaluated with, from its saved prediction files."""
        folder = self.results_dir / run.replace("/", "__") / "prediction_folder"
        for path in sorted(folder.glob("*_predictions.json")):
            with path.open("r", encoding="utf-8") as f:
                return json.load(f)["mteb_model_meta"]["revision"]
        raise FileNotFoundError(
            f"No prediction files for run '{run}' in {folder}. Evaluate it first."
        )

    def _load_run(self, run: str, task_name: str) -> dict:
        path = (
            self.results_dir
            / run.replace("/", "__")
            / "prediction_folder"
            / f"{task_name}_predictions.json"
        )
        if not path.exists():
            raise FileNotFoundError(
                f"Missing predictions for run '{run}' on task '{task_name}': {path}. "
                "Evaluate that model on this task first."
            )
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def index(self, corpus, **kwargs) -> None:
        pass

    def search(self, queries, *, task_metadata, hf_split, hf_subset, top_k, **kwargs):
        runs = [
            self._load_run(r, task_metadata.name)[hf_subset][hf_split]
            for r in self.run_names
        ]
        fused: dict[str, dict[str, float]] = {}
        for qid in runs[0]:
            scores: dict[str, float] = defaultdict(float)
            for run in runs:
                ranked = sorted(run.get(qid, {}).items(), key=lambda x: -x[1])
                for rank, (doc_id, _) in enumerate(ranked, start=1):
                    scores[doc_id] += 1.0 / (self.k + rank)
            top = sorted(scores.items(), key=lambda x: -x[1])[:top_k]
            fused[qid] = dict(top)
        return fused


def has_router(model_name: str) -> bool:
    """True if the checkpoint (local dir or Hub repo) was saved with a Router."""
    if Path(model_name).is_dir():
        return (Path(model_name) / "router_config.json").exists()
    try:
        return file_exists(model_name, "router_config.json")
    except Exception:
        return False


def is_plain_checkpoint(model_name: str) -> bool:
    """True for a local plain Hugging Face folder (a `config.json`, no
    sentence-transformers `modules.json`). Like a Hub name, it is mean-pooled; a
    language-model head, if it has one, is ignored."""
    path = Path(model_name)
    return (
        path.is_dir()
        and (path / "config.json").exists()
        and not (path / "modules.json").exists()
    )


def load_sparse_model(model_name: str, inference_free: bool) -> SparseEncoder:
    if not inference_free:
        return SparseEncoder(model_name)

    if has_router(model_name):
        raise ValueError(
            f"{model_name} already has a query/document Router (it was saved with "
            "its own query route, e.g. trained inference-free), so --inference-free "
            "cannot be applied. Run without --inference-free to use it as saved."
        )

    # Query side: SparseStaticEmbedding (lexical reweighting only, no MLM
    # expansion). Document side: full Transformer + SpladePooling.
    mlm_transformer = Transformer(model_name, transformer_task="fill-mask")
    splade_pooling = SpladePooling(
        pooling_strategy="max",
        embedding_dimension=mlm_transformer.get_embedding_dimension(),
    )
    # MLM head width is config.vocab_size, which can exceed len(tokenizer vocab)
    # (e.g. dbmdz/bert-base-italian-xxl-uncased); match it so query and document
    # vectors share the same dimensionality.
    vocab_size = mlm_transformer.model.config.vocab_size
    router = Router.for_query_document(
        query_modules=[
            SparseStaticEmbedding(
                tokenizer=mlm_transformer.tokenizer,
                weight=torch.ones(vocab_size),
                frozen=True,
            )
        ],
        document_modules=[mlm_transformer, splade_pooling],
    )
    return SparseEncoder(modules=[router])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate retrieval models with native MTEB (dense, BM25, sparse)."
    )
    parser.add_argument(
        "--model",
        help="Model name or HF repo. Required unless --model-config sets it. Join two or more previously evaluated models "
        "with '+' (e.g. mteb/baseline-bm25s+google/embeddinggemma-300m) to fuse "
        "their saved predictions with reciprocal rank fusion.",
    )
    parser.add_argument(
        "--model-config",
        type=Path,
        help="Model YAML (configs/model/): `model`, optional `encode_kwargs.batch_size` "
        "and `audio_encoder` options (max_audio_length_seconds) for the "
        "local audio encoders. --model and --batch-size override it.",
    )
    parser.add_argument(
        "--rrf-k", type=int, default=60, help="RRF constant k (default: 60)."
    )
    parser.add_argument(
        "--config-path",
        type=Path,
        default=Path("./configs/ds/text/mteb-retrieval-ita.yml"),
        help="Dataset task configuration YAML.",
    )
    parser.add_argument(
        "--llama-server-url",
        default=None,
        help="Base URL of a running llama-server (e.g. http://localhost:8080) "
        "serving a dense embedding GGUF. --model is then only the name results "
        "are stored under: use a distinct one (e.g. google/embeddinggemma-300m-Q8_0) "
        "so it doesn't mix with the original model's results.",
    )
    parser.add_argument(
        "--llama-concurrency",
        type=int,
        default=8,
        help="With --llama-server-url: number of concurrent requests. Match the "
        "server's -np (parallel slots). --batch-size is then the texts per request.",
    )
    parser.add_argument(
        "--batch-size", type=int, help="Encoding batch size (default: 16)."
    )
    parser.add_argument("--overwrite-strategy", default="only-missing")
    parser.add_argument("--results-dir", type=Path, default=Path("./results"))
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("."),
        help="Where MTEB caches the task results (in <cache-dir>/results). Point it, "
        "and --results-dir, at a temporary folder to see the scores without keeping them.",
    )
    parser.add_argument(
        "--inference-free",
        action="store_true",
        dest="inference_free",
        help="Sparse models only: replace the query route with a SparseStaticEmbedding.",
    )
    parser.add_argument(
        "--max-active-dims",
        type=int,
        default=None,
        help="Sparse models only: keep only the k highest-weighted dimensions of "
        "each query/document embedding. Default: unpruned.",
    )
    parser.add_argument(
        "--save-to-cpu",
        action="store_true",
        help="Sparse models only: keep query/document embeddings on the CPU so the "
        "sparse score product runs in system RAM instead of GPU memory (fixes CUDA "
        "OOM in similarity; encoding itself still uses the GPU).",
    )
    return parser.parse_args()


def build_tasks(config_path: Path) -> list:
    with config_path.open("r") as f:
        config = yaml.safe_load(f)

    excluded = set(config.get("excluded_tasks") or [])

    # No `eval_splits` here: depending on the MTEB version, get_tasks either keeps a
    # task without a `test` split (and pretends it has one) or drops it. The split of
    # each task is chosen below, the same way on every version.
    tasks = mteb.get_tasks(
        languages=config["languages"],
        modalities=config["modalities"],
        task_types=config.get("task_types"),  # optional; `tasks` names them directly
        # Optional: keep only these tasks by name (on top of the filters above).
        tasks=config.get("tasks"),
        exclusive_language_filter=True,
        # True keeps only tasks whose inputs are all in `modalities` (audio only, not
        # audio + text or video); the default keeps any task that uses one of them.
        exclusive_modality_filter=config.get("exclusive_modality_filter", False),
    )
    tasks = [t for t in tasks if t.metadata.name not in excluded]

    # Each task is evaluated on `test`, or on the split `split_overrides` gives for it.
    # A task that does not have that split is left out, with a message.
    overrides = config.get("split_overrides") or {}
    selected = []
    for t in tasks:
        splits = overrides.get(t.metadata.name, ["test"])
        missing = [split for split in splits if split not in t.metadata.eval_splits]
        if missing:
            print(
                f"Skipping task '{t.metadata.name}': no {missing} split "
                f"(it has {t.metadata.eval_splits}); add it to `split_overrides`."
            )
            continue
        selected.append(t.filter_eval_splits(splits))
    tasks = selected

    # Custom tasks, selected by name in the config (`custom_tasks`). They are not in
    # MTEB's task registry, so get_tasks() never returns them.
    custom_names = config.get("custom_tasks") or []
    unknown = set(custom_names) - CUSTOM_TASKS.keys()
    if unknown:
        raise ValueError(
            f"Unknown custom_tasks {sorted(unknown)}; available: {sorted(CUSTOM_TASKS)}"
        )
    tasks += [
        CUSTOM_TASKS[name]().filter_languages(
            config["languages"],
            exclusive_language_filter=True,
        )
        for name in custom_names
    ]
    return tasks


def _evaluate_attempt(model, task, *, encode_kwargs, **kwargs):
    """Return an OOM message without retaining the traceback's GPU tensors."""
    try:
        return mteb.evaluate(
            model=model,
            tasks=[task],
            encode_kwargs=dict(encode_kwargs),
            raise_error=True,
            **kwargs,
        ), None
    except RuntimeError as error:
        message = str(error)
        if not (
            isinstance(error, torch.cuda.OutOfMemoryError)
            or ("cuda" in message.lower() and "out of memory" in message.lower())
        ):
            raise
        return None, f"{type(error).__name__}: {message}"


def evaluate_with_oom_retries(
    model,
    tasks,
    *,
    encode_kwargs,
    cache,
    prediction_folder,
    overwrite_strategy,
    retry_log_path: Path,
):
    """Keep native MTEB cache semantics while retrying one failed task at a time."""
    batch_size = encode_kwargs.get("batch_size", 16)
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    supports_cpu_storage = isinstance(model, (SparseEncoderWrapper, SparseEncoder))
    meta = model.mteb_model_meta
    combined = ModelResult(
        model_name=meta.name,
        model_revision=meta.revision,
        model_meta=meta,
        task_results=[],
        exceptions=[],
    )
    for task in tasks:
        settings = {**encode_kwargs, "batch_size": batch_size}
        attempts = []
        while True:
            result, error = _evaluate_attempt(
                model,
                task,
                encode_kwargs=settings,
                cache=cache,
                prediction_folder=prediction_folder,
                overwrite_strategy=overwrite_strategy,
            )
            if error is None:
                combined.task_results.extend(result.task_results)
                combined.exceptions.extend(result.exceptions or [])
                if attempts:
                    attempts.append(
                        {
                            "encode_kwargs": dict(settings),
                            "status": "completed" if not result.exceptions else "error",
                        }
                    )
                break

            attempts.append(
                {
                    "encode_kwargs": dict(settings),
                    "status": "cuda_oom",
                    "error": error,
                }
            )
            # The attempt has returned and released its exception traceback.
            # Collect cycles before returning unused allocator blocks to CUDA.
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            if supports_cpu_storage and not settings.get("save_to_cpu", False):
                settings["save_to_cpu"] = True
            elif settings["batch_size"] > 1:
                settings["batch_size"] = max(1, settings["batch_size"] // 2)
            else:
                combined.exceptions.append(
                    TaskError(
                        task_name=task.metadata.name,
                        exception=f"CUDA OOM retries exhausted: {error}",
                    )
                )
                print(
                    f"{task.metadata.name}: CUDA OOM retries exhausted; skipping task."
                )
                break
            print(f"{task.metadata.name}: CUDA OOM; retrying with {settings}")

        if attempts:
            retry_log_path.parent.mkdir(parents=True, exist_ok=True)
            with retry_log_path.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {
                            "created_at": datetime.now(timezone.utc).isoformat(),
                            "model": meta.name,
                            "revision": meta.revision,
                            "task": task.metadata.name,
                            "attempts": attempts,
                        }
                    )
                    + "\n"
                )
    return combined


def main():
    args = parse_args()
    model_config = (
        yaml.safe_load(args.model_config.read_text()) if args.model_config else {}
    )
    model_name = args.model or model_config.get("model")
    if not model_name:
        raise ValueError("Give --model or a --model-config with a `model` key.")
    batch_size = args.batch_size or model_config.get("encode_kwargs", {}).get(
        "batch_size", 16
    )
    if batch_size < 1:
        raise ValueError("The batch size must be a positive integer.")
    use_rrf = "+" in model_name
    tasks = build_tasks(args.config_path)

    # tasks = [
    #     t
    #     for t in build_tasks(args.config_path)
    #     if t.metadata.name == "MuPLeR-retrieval"
    # ][-2:]
    print(tasks)

    if use_rrf:
        rrf_runs = [r for r in model_name.split("+") if r]
        if use_rrf and len(rrf_runs) < 2:
            raise ValueError("RRF needs at least two models joined with '+'.")
        print(
            f"RRF enabled: fusing saved predictions of {rrf_runs} "
            f"(k={args.rrf_k}); no model is loaded or run."
        )
        model = RRFSearch(rrf_runs, args.results_dir, args.rrf_k)
        model_name = model.mteb_model_meta.name
    elif args.llama_server_url:
        print(f"Using llama-server at {args.llama_server_url} as dense encoder.")
        model = LlamaCppServerEncoder(
            model_name, args.llama_server_url, concurrency=args.llama_concurrency
        )
    elif (
        model := load_audio_encoder(
            model_name, **(model_config.get("audio_encoder") or {})
        )
    ) is not None:
        model_name = model.mteb_model_meta.name
    elif is_plain_checkpoint(model_name) and not args.inference_free:
        # A plain Hugging Face folder, with or without a language-model head: mean
        # pooling over its tokens, as for a model loaded by its Hub name.
        model = SentenceTransformerEncoderWrapper(model_name)
        model.mteb_model_meta = model.mteb_model_meta.model_copy(
            update={"name": model_name}
        )
    elif args.inference_free or Path(model_name).is_dir():
        # MTEB can't resolve these from the Hub: local checkpoints have no Hub
        # metadata (no loader), and the inference-free ablation needs a custom
        # query route. Load the SparseEncoder ourselves and wrap it.
        model = SparseEncoderWrapper(load_sparse_model(model_name, args.inference_free))
        # Keep the original name so results are stored under the right folder.
        model.mteb_model_meta = model.mteb_model_meta.model_copy(
            update={"name": model_name}
        )
    else:
        model = mteb.get_model(model_name)

    encode_kwargs = {"batch_size": batch_size}
    if args.max_active_dims is not None:
        encode_kwargs["max_active_dims"] = args.max_active_dims

    if args.save_to_cpu:
        # Forwarded by MTEB to SparseEncoder.encode(save_to_cpu=...).
        encode_kwargs["save_to_cpu"] = True

    safe_model_name = model_name.replace("/", "__")
    prediction_folder = args.results_dir / safe_model_name / "prediction_folder"
    prediction_folder.mkdir(parents=True, exist_ok=True)

    results = evaluate_with_oom_retries(
        model=model,
        tasks=tasks,
        cache=mteb.ResultCache(args.cache_dir),
        encode_kwargs=encode_kwargs,
        prediction_folder=str(prediction_folder),
        overwrite_strategy=args.overwrite_strategy,
        retry_log_path=prediction_folder.parent / "oom_retries.jsonl",
    )
    print(results)
    print(f"\nScores of {model_name}:")
    for task_result in results.task_results:
        print(f"  {task_result.task_name:45} {task_result.get_score():.3f}")
    for error in results.exceptions or []:
        print(f"Failed task {error.task_name}: {error.exception}")


if __name__ == "__main__":
    main()
