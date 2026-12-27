"""Semantic search and citation formatting for Pinecone contexts."""

from typing import Any, Callable, Mapping

from backend.config import get_rag_settings
from backend.rag.embeddings import embed_query
from backend.rag.pinecone_store import query_vectors
from backend.security.pii import redact_pii
from backend.services.timing import measure_stage


def retrieve(
    question: str,
    top_k: int | None = None,
    metadata_filter: Mapping[str, Any] | None = None,
    embedder: Callable[[str], list[float]] | None = None,
    search: Callable[..., list[dict[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    """Return ranked Pinecone matches with citation identifiers."""
    if not question or not question.strip():
        raise ValueError("Question must not be empty.")
    count = get_rag_settings().top_k if top_k is None else top_k
    if count <= 0:
        raise ValueError("top_k must be positive.")

    safe_question = redact_pii(question)
    topic = safe_question.strip()
    if topic.startswith("Qualitative topic:"):
        topic = topic.partition(":")[2].splitlines()[0].strip()
    retrieval_query = f"Customer review evidence relevant to: {topic}"
    vector = (embedder or embed_query)(retrieval_query)
    with measure_stage("pinecone_search"):
        matches = (search or query_vectors)(vector, count, metadata_filter)
    results = []
    for index, match in enumerate(matches, start=1):
        raw_metadata = dict(match.get("metadata") or {})
        metadata = {
            key: value for key, value in raw_metadata.items()
            if key in {"document_type", "chunk_number"}
        }
        citation = f"source:{match.get('id', index)}"
        results.append(
            {
                "id": str(match.get("id", index)),
                "text": redact_pii(str(match.get("text", ""))),
                "score": match.get("score"),
                "metadata": metadata,
                "citation_id": f"S{index}",
                "citation": citation,
            }
        )
    return results


def format_contexts(sources: list[dict[str, Any]]) -> str:
    """Format retrieved chunks with compact, stable citation labels."""
    return "\n\n".join(
        f"[{source['citation_id']}] {source['citation']}\n{source['text']}"
        for source in sources
        if source.get("text")
    )
