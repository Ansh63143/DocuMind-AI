"""User-scoped semantic embedding cache and batch generation helper."""

from collections import OrderedDict
import hashlib
import logging

import numpy as np

from database.models import DocumentChunkRecord
from services.gemini_service import GeminiError, GeminiService

logger = logging.getLogger("documind.embeddings")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    logger.addHandler(handler)
logger.setLevel(logging.INFO)

_MAX_CACHED_DOCS = 40


def compute_chunks_fingerprint(chunks: list[DocumentChunkRecord]) -> str:
    """Compute a deterministic SHA-256 fingerprint for a document's ordered chunks."""
    hasher = hashlib.sha256()
    for ch in chunks:
        hasher.update(ch.id.encode("utf-8", errors="ignore"))
        hasher.update(b":")
        hasher.update(ch.content.encode("utf-8", errors="ignore"))
        hasher.update(b"\n")
    return hasher.hexdigest()


class ChunkEmbeddingCache:
    """
    Bounded LRU cache storing document chunk embeddings strictly scoped by user_id.

    Prevents cross-user leakage and avoids regenerating Gemini embeddings for
    unchanged documents across chat turns.
    """

    def __init__(self, max_entries: int = _MAX_CACHED_DOCS) -> None:
        self.max_entries = max(1, int(max_entries))
        self._store: OrderedDict[tuple[str, str, str, str], np.ndarray] = OrderedDict()

    def get(
        self,
        user_id: str,
        document_id: str,
        embedding_model: str,
        fingerprint: str,
    ) -> np.ndarray | None:
        key = (user_id or "local", document_id, embedding_model, fingerprint)
        vec_matrix = self._store.get(key)
        if vec_matrix is not None:
            self._store.move_to_end(key)
        return vec_matrix

    def put(
        self,
        user_id: str,
        document_id: str,
        embedding_model: str,
        fingerprint: str,
        matrix: np.ndarray,
    ) -> None:
        key = (user_id or "local", document_id, embedding_model, fingerprint)
        self._store[key] = matrix
        self._store.move_to_end(key)
        while len(self._store) > self.max_entries:
            self._store.popitem(last=False)

    def clear_user(self, user_id: str) -> None:
        """Evict all cached embeddings belonging to a user (e.g., on logout)."""
        target = user_id or "local"
        keys = [k for k in self._store if k[0] == target]
        for k in keys:
            del self._store[k]


_PROCESS_EMBEDDING_CACHE = ChunkEmbeddingCache()


def get_process_embedding_cache() -> ChunkEmbeddingCache:
    """Return the shared bounded per-user embedding cache."""
    return _PROCESS_EMBEDDING_CACHE


def get_embeddings_for_chunks(
    chunks: list[DocumentChunkRecord],
    gemini_service: GeminiService,
    user_id: str = "",
    cache: ChunkEmbeddingCache | None = None,
) -> tuple[np.ndarray | None, bool]:
    """
    Return a (N, D) float32 embedding matrix aligned with `chunks`.

    Groups chunks by document_id so unchanged documents reuse cached embeddings.
    Falls back gracefully to (None, False) if Gemini is unconfigured or fails.
    """
    if not chunks or not gemini_service.is_configured():
        return None, False

    active_cache = cache or _PROCESS_EMBEDDING_CACHE
    model_name = gemini_service.embedding_model

    chunks_by_doc: dict[str, list[DocumentChunkRecord]] = {}
    for ch in chunks:
        chunks_by_doc.setdefault(ch.document_id, []).append(ch)

    doc_matrices: dict[str, np.ndarray] = {}
    for doc_id, doc_chunks in chunks_by_doc.items():
        fingerprint = compute_chunks_fingerprint(doc_chunks)
        cached = active_cache.get(user_id, doc_id, model_name, fingerprint)
        if cached is not None and cached.shape[0] == len(doc_chunks):
            doc_matrices[doc_id] = cached
            continue

        try:
            vectors = gemini_service.embed_texts(
                [c.content for c in doc_chunks],
                task_type="RETRIEVAL_DOCUMENT",
            )
            matrix = np.asarray(vectors, dtype=np.float32)
            if matrix.ndim != 2 or matrix.shape[0] != len(doc_chunks):
                return None, False
            active_cache.put(user_id, doc_id, model_name, fingerprint, matrix)
            doc_matrices[doc_id] = matrix
        except GeminiError as exc:
            logger.info("[embeddings] Skipping Gemini chunk embeddings (%s); using local fallback.", exc)
            return None, False
        except Exception as exc:
            logger.info("[embeddings] Unexpected embedding fallback (%s).", type(exc).__name__)
            return None, False

    # Reassemble matrix in exact input `chunks` order
    doc_positions: dict[str, int] = {doc_id: 0 for doc_id in chunks_by_doc}
    ordered_rows: list[np.ndarray] = []
    for ch in chunks:
        pos = doc_positions[ch.document_id]
        ordered_rows.append(doc_matrices[ch.document_id][pos])
        doc_positions[ch.document_id] = pos + 1

    return np.vstack(ordered_rows), True


def get_query_embedding(query: str, gemini_service: GeminiService) -> np.ndarray | None:
    """Embed a search query for semantic retrieval; returns None gracefully on failure."""
    cleaned = (query or "").strip()
    if not cleaned or not gemini_service.is_configured():
        return None
    try:
        vectors = gemini_service.embed_texts([cleaned], task_type="RETRIEVAL_QUERY")
        if not vectors or not vectors[0]:
            return None
        return np.asarray(vectors[0], dtype=np.float32)
    except Exception:
        return None
