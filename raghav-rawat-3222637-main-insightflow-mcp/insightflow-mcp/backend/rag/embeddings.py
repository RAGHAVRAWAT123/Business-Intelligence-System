"""Lazy, normalized SentenceTransformer embeddings for the RAG pipeline."""

from functools import lru_cache
from threading import Lock
from typing import Any

from backend.config import get_rag_settings
from backend.services.timing import measure_stage


EMBEDDING_DIMENSION = 384
_model_lock = Lock()


class EmbeddingError(RuntimeError):
    """Raised when the configured embedding model cannot produce valid vectors."""


def _load_model(model_name: str) -> Any:
    # lru_cache alone can construct duplicate models on concurrent cache misses.
    with _model_lock:
        return _cached_model(model_name)


@lru_cache(maxsize=2)
@measure_stage("embedding_model_initialization")
def _cached_model(model_name: str) -> Any:
    try:
        with measure_stage("embedding_native_import"):
            from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise EmbeddingError(
            "sentence-transformers is not installed. Install Phase 2 requirements."
        ) from exc
    try:
        return SentenceTransformer(model_name)
    except Exception as exc:
        raise EmbeddingError(
            f"Could not initialize embedding model {model_name!r}. "
            "Check the model name, network access and available disk space."
        ) from exc


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Encode a batch into normalized 384-dimensional vectors."""
    if not texts:
        return []
    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("Embedding input must contain only non-empty strings.")

    settings = get_rag_settings()
    model = _load_model(settings.embedding_model)
    try:
        encoded = model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        vectors = encoded.tolist() if hasattr(encoded, "tolist") else encoded
    except Exception as exc:
        raise EmbeddingError("The embedding model failed to encode the text batch.") from exc

    if len(vectors) != len(texts):
        raise EmbeddingError(
            f"Embedding model returned {len(vectors)} vectors for {len(texts)} inputs."
        )
    validated: list[list[float]] = []
    for position, vector in enumerate(vectors):
        if len(vector) != EMBEDDING_DIMENSION:
            raise EmbeddingError(
                f"Embedding {position} has dimension {len(vector)}; "
                f"expected {EMBEDDING_DIMENSION}."
            )
        validated.append([float(value) for value in vector])
    return validated


def embed_documents(texts: list[str]) -> list[list[float]]:
    return embed_texts(texts)


@measure_stage("embedding_startup")
def initialize_embeddings() -> None:
    """Load and validate on the startup thread before accepting API requests."""
    embed_query("Embedding initialization check.")


@measure_stage("query_embedding")
def embed_query(text: str) -> list[float]:
    """Encode one query with the same normalization and model as documents."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Query text must not be empty.")
    return embed_texts([text])[0]
