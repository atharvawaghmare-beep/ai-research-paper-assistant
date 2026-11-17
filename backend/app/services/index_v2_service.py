"""Phase 26: embeddings and FAISS indexes for v2 chunks, one index file per
(chunker version, embedder, contextual-header setting) under
RETRIEVAL_V2_INDEX_DIR. The v1 index (FAISS_INDEX_PATH) is never touched.

Embedders are loaded through sentence-transformers. Query/passage prefixes
follow each model's card: e5 uses "query: " / "passage: ", bge-*-v1.5 an
instruction on queries only; MiniLM and SPECTER2 use plain text.
"""

from __future__ import annotations

import re
import threading
from functools import lru_cache
from pathlib import Path

import faiss
import numpy as np

from app.config.settings import get_settings
from app.services import embedding_service

_model_lock = threading.Lock()
_index_lock = threading.Lock()
_indexes: dict[str, faiss.Index] = {}

_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def index_key(embedder: str | None = None, context_headers: bool | None = None, chunker_version: str = "v2") -> str:
    settings = get_settings()
    embedder = embedder or settings.retrieval_v2_embedder
    headers = settings.retrieval_v2_context_headers if context_headers is None else context_headers
    return f"{chunker_version}|{embedder}|{'h' if headers else 'n'}"


def _parse_key(key: str) -> tuple[str, str, bool]:
    chunker, embedder, headers = key.split("|")
    return chunker, embedder, headers == "h"


@lru_cache
def _load(name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name)


def _model(name: str):
    if name == embedding_service.model_name():
        return embedding_service.get_embedding_model()  # the app's shared copy
    with _model_lock:
        return _load(name)


def _prefixes(name: str) -> tuple[str, str]:
    lowered = name.lower()
    if "e5-" in lowered:
        return "query: ", "passage: "
    if "bge-" in lowered:
        return _BGE_QUERY_PREFIX, ""
    return "", ""


def embed_passages(texts: list[str], embedder: str) -> np.ndarray:
    _, passage_prefix = _prefixes(embedder)
    vectors = _model(embedder).encode([passage_prefix + t for t in texts], normalize_embeddings=True, show_progress_bar=False, batch_size=32)
    return np.asarray(vectors, dtype="float32")


def embed_query(text: str, embedder: str) -> np.ndarray:
    query_prefix, _ = _prefixes(embedder)
    return np.asarray(_model(embedder).encode([query_prefix + text], normalize_embeddings=True, show_progress_bar=False), dtype="float32")


def _path(key: str) -> Path:
    directory = Path(get_settings().retrieval_v2_index_dir)
    directory.mkdir(parents=True, exist_ok=True)
    return directory / (re.sub(r"[^A-Za-z0-9._-]+", "_", key) + ".faiss")


def _get(key: str, dimensions: int | None = None) -> faiss.Index | None:
    if key not in _indexes:
        path = _path(key)
        if path.exists():
            _indexes[key] = faiss.read_index(str(path))
        elif dimensions is not None:
            _indexes[key] = faiss.IndexIDMap2(faiss.IndexFlatIP(dimensions))
        else:
            return None
    return _indexes[key]


def add(key: str, ids: list[int], vectors: np.ndarray) -> None:
    if not ids:
        return
    with _index_lock:
        index = _get(key, vectors.shape[1])
        array = np.array(ids, dtype="int64")
        index.remove_ids(array)
        index.add_with_ids(vectors, array)
        faiss.write_index(index, str(_path(key)))


def remove_everywhere(ids: list[int]) -> None:
    """Drop these chunk ids from every v2 index file (a paper was re-chunked)."""
    if not ids:
        return
    directory = Path(get_settings().retrieval_v2_index_dir)
    if not directory.exists():
        return
    array = np.array(ids, dtype="int64")
    with _index_lock:
        for path in directory.glob("*.faiss"):
            key = next((k for k, idx in _indexes.items() if _path(k) == path), None)
            index = _indexes[key] if key else faiss.read_index(str(path))
            index.remove_ids(array)
            faiss.write_index(index, str(path))


def search(key: str, query: str, k: int) -> dict[int, float]:
    """Cosine similarity of the query to up to k chunks of this index."""
    _, embedder, _ = _parse_key(key)
    with _index_lock:
        index = _get(key)
    if index is None or index.ntotal == 0:
        return {}
    vector = embed_query(query, embedder)
    scores, ids = index.search(vector, min(k, index.ntotal))
    return {int(i): float(s) for i, s in zip(ids[0], scores[0]) if i != -1}


def size(key: str) -> int:
    with _index_lock:
        index = _get(key)
    return 0 if index is None else index.ntotal
