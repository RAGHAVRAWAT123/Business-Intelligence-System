"""Pinecone serverless index setup and batched vector operations."""

from functools import lru_cache
import time
from typing import Any, Mapping, Sequence

from backend.config import get_pinecone_settings
from backend.rag.embeddings import EMBEDDING_DIMENSION


UPSERT_BATCH_SIZE = 100
DELETE_FILTER_BATCH_SIZE = 100


class PineconeStoreError(RuntimeError):
    """Raised when Pinecone cannot initialize or complete a vector operation."""


@lru_cache(maxsize=2)
def _get_client(api_key: str) -> Any:
    try:
        from pinecone import Pinecone
    except ImportError as exc:
        raise PineconeStoreError(
            "The pinecone SDK is not installed. Install Phase 2 requirements."
        ) from exc
    try:
        return Pinecone(api_key=api_key)
    except Exception as exc:
        raise PineconeStoreError("Could not initialize the Pinecone client.") from exc


def get_index() -> Any:
    """Create the configured cosine index only when absent, then return it ready."""
    settings = get_pinecone_settings()
    return _get_index(
        settings.api_key,
        settings.index_name,
        settings.cloud,
        settings.region,
        settings.ready_timeout_seconds,
    )


@lru_cache(maxsize=4)
def _get_index(
    api_key: str,
    index_name: str,
    cloud: str,
    region: str,
    ready_timeout_seconds: int,
) -> Any:
    client = _get_client(api_key)
    try:
        indexes = client.list_indexes()
        names = set(indexes.names())
        if index_name not in names:
            from pinecone import ServerlessSpec

            client.create_index(
                name=index_name,
                dimension=EMBEDDING_DIMENSION,
                metric="cosine",
                spec=ServerlessSpec(cloud=cloud, region=region),
            )
            deadline = time.monotonic() + ready_timeout_seconds
            while time.monotonic() < deadline:
                description = client.describe_index(index_name)
                status = getattr(description, "status", {})
                ready = (
                    status.get("ready", False)
                    if isinstance(status, Mapping)
                    else getattr(status, "ready", False)
                )
                if ready:
                    break
                time.sleep(1)
            else:
                raise PineconeStoreError(
                    f"Pinecone index {index_name!r} did not become ready "
                    f"within {ready_timeout_seconds} seconds."
                )
        else:
            description = client.describe_index(index_name)
            dimension = getattr(description, "dimension", None)
            metric = getattr(description, "metric", None)
            if dimension != EMBEDDING_DIMENSION or metric != "cosine":
                raise PineconeStoreError(
                    f"Existing Pinecone index {index_name!r} uses "
                    f"dimension={dimension}, metric={metric}; expected "
                    f"dimension={EMBEDDING_DIMENSION}, metric='cosine'."
                )
        return client.Index(index_name)
    except PineconeStoreError:
        raise
    except Exception as exc:
        raise PineconeStoreError(
            f"Could not initialize Pinecone index {index_name!r}. "
            "Check API access, index limits and serverless cloud/region support."
        ) from exc


def upsert_records(
    records: Sequence[Mapping[str, Any]],
    vectors: Sequence[Sequence[float]],
    batch_size: int = UPSERT_BATCH_SIZE,
) -> int:
    """Upsert chunks and their citation metadata in bounded API batches."""
    if len(records) != len(vectors):
        raise ValueError("Each record must have exactly one embedding vector.")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    if not records:
        return 0

    index = get_index()
    uploaded = 0
    try:
        for offset in range(0, len(records), batch_size):
            batch = []
            for record, vector in zip(
                records[offset : offset + batch_size],
                vectors[offset : offset + batch_size],
            ):
                if len(vector) != EMBEDDING_DIMENSION:
                    raise ValueError(
                        f"Vector {record.get('id')!r} has dimension {len(vector)}; "
                        f"expected {EMBEDDING_DIMENSION}."
                    )
                metadata = dict(record.get("metadata", {}))
                metadata["text"] = str(record["text"])
                batch.append(
                    {
                        "id": str(record["id"]),
                        "values": [float(value) for value in vector],
                        "metadata": metadata,
                    }
                )
            index.upsert(vectors=batch)
            uploaded += len(batch)
    except PineconeStoreError:
        raise
    except Exception as exc:
        raise PineconeStoreError("Pinecone batch upsert failed.") from exc
    return uploaded


def query_vectors(
    vector: Sequence[float],
    top_k: int,
    metadata_filter: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Search the configured index and return normalized text/citation records."""
    if len(vector) != EMBEDDING_DIMENSION:
        raise ValueError(
            f"Query vector has dimension {len(vector)}; expected {EMBEDDING_DIMENSION}."
        )
    if top_k <= 0:
        raise ValueError("top_k must be positive.")
    try:
        response = get_index().query(
            vector=[float(value) for value in vector],
            top_k=top_k,
            include_metadata=True,
            filter=dict(metadata_filter) if metadata_filter is not None else None,
        )
    except Exception as exc:
        raise PineconeStoreError("Pinecone similarity search failed.") from exc

    matches = getattr(response, "matches", None)
    if matches is None and isinstance(response, Mapping):
        matches = response.get("matches", [])
    results = []
    for match in matches or []:
        metadata = getattr(match, "metadata", None)
        score = getattr(match, "score", None)
        identifier = getattr(match, "id", None)
        if isinstance(match, Mapping):
            metadata = match.get("metadata", metadata)
            score = match.get("score", score)
            identifier = match.get("id", identifier)
        metadata = dict(metadata or {})
        text = metadata.pop("text", "")
        results.append(
            {
                "id": identifier,
                "text": text,
                "metadata": metadata,
                "score": float(score) if score is not None else None,
            }
        )
    return results


def delete_stale_chunks(source_id: str, chunk_count: int) -> None:
    """Remove excess chunks after a successful re-ingestion of a source."""
    delete_stale_sources({source_id: chunk_count})


def delete_stale_sources(chunk_counts: Mapping[str, int]) -> None:
    """Remove stale chunks with bounded filter requests grouped by chunk count."""
    grouped: dict[int, list[str]] = {}
    for source_id, chunk_count in chunk_counts.items():
        if chunk_count < 0:
            raise ValueError("chunk_count must not be negative.")
        grouped.setdefault(chunk_count, []).append(source_id)
    if not grouped:
        return
    index = get_index()
    try:
        for count, source_ids in grouped.items():
            for offset in range(0, len(source_ids), DELETE_FILTER_BATCH_SIZE):
                index.delete(
                    filter={
                        "$and": [
                            {
                                "source_id": {
                                    "$in": source_ids[
                                        offset : offset + DELETE_FILTER_BATCH_SIZE
                                    ]
                                }
                            },
                            {"chunk_number": {"$gte": count}},
                        ]
                    }
                )
    except Exception as exc:
        raise PineconeStoreError(
            "Could not remove stale vectors after re-ingestion."
        ) from exc
