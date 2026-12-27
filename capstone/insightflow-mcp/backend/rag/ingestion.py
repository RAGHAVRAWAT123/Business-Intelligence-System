"""Explicit ingestion of Olist reviews and user-selected local documents."""

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from backend.config import get_rag_settings
from backend.database import connect_database
from backend.rag.embeddings import embed_documents
from backend.rag.pinecone_store import delete_stale_sources, upsert_records
from backend.security.pii import redact_pii


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOCUMENTS_DIR = PROJECT_ROOT / "data" / "documents"
UPLOADS_DIR = PROJECT_ROOT / "data" / "uploads"
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx", ".xlsx"}
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024
CHUNK_SIZE_WORDS = 250
CHUNK_OVERLAP_WORDS = 40
EMBEDDING_BATCH_SIZE = 32


@dataclass(frozen=True)
class TextChunk:
    source_id: str
    chunk_number: int
    text: str
    metadata: dict[str, Any]

    @property
    def vector_id(self) -> str:
        return stable_vector_id(self.source_id, self.chunk_number)


@dataclass(frozen=True)
class IngestionSummary:
    processed_rows: int
    chunks: int
    uploaded_vectors: int


def stable_vector_id(source_id: str, chunk_number: int) -> str:
    """Build a Pinecone-compatible deterministic ID for one source chunk."""
    if chunk_number < 0:
        raise ValueError("chunk_number must not be negative.")
    return hashlib.sha256(f"{source_id}:{chunk_number}".encode("utf-8")).hexdigest()


def split_text(
    text: str,
    chunk_size_words: int = CHUNK_SIZE_WORDS,
    overlap_words: int = CHUNK_OVERLAP_WORDS,
) -> list[str]:
    """Split text on whitespace into bounded overlapping chunks."""
    if chunk_size_words <= 0:
        raise ValueError("chunk_size_words must be positive.")
    if overlap_words < 0 or overlap_words >= chunk_size_words:
        raise ValueError("overlap_words must be non-negative and smaller than chunk_size_words.")
    words = text.split()
    if not words:
        return []
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size_words, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = end - overlap_words
    return chunks


def _make_chunks(
    source_id: str, text: str, metadata: Mapping[str, Any]
) -> list[TextChunk]:
    safe_source_id = hashlib.sha256(source_id.encode("utf-8")).hexdigest()
    safe_metadata = {
        "document_type": str(metadata.get("document_type", "document"))[:64],
    }
    return [
        TextChunk(
            source_id=safe_source_id,
            chunk_number=number,
            text=redact_pii(chunk_text),
            metadata={**safe_metadata, "source_id": safe_source_id, "chunk_number": number},
        )
        for number, chunk_text in enumerate(split_text(text))
    ]


def _upload_chunks(
    chunks: Sequence[TextChunk],
    embedder: Callable[[list[str]], list[list[float]]] | None = None,
    upsert: Callable[..., int] | None = None,
) -> int:
    embedder = embedder or embed_documents
    upsert = upsert or upsert_records
    uploaded = 0
    for offset in range(0, len(chunks), EMBEDDING_BATCH_SIZE):
        batch = chunks[offset : offset + EMBEDDING_BATCH_SIZE]
        vectors = embedder([chunk.text for chunk in batch])
        records = [
            {"id": chunk.vector_id, "text": chunk.text, "metadata": chunk.metadata}
            for chunk in batch
        ]
        uploaded += upsert(records, vectors)
    return uploaded


def _delete_stale_source_chunks(chunks: Iterable[TextChunk]) -> None:
    counts: dict[str, int] = {}
    for chunk in chunks:
        counts[chunk.source_id] = max(counts.get(chunk.source_id, 0), chunk.chunk_number + 1)
    delete_stale_sources(counts)


def ingest_reviews(
    limit: int | None = None,
    connection: Any | None = None,
    embedder: Callable[[list[str]], list[list[float]]] | None = None,
    upsert: Callable[..., int] | None = None,
) -> IngestionSummary:
    """Ingest at most the configured number of deterministically ordered reviews."""
    settings = get_rag_settings()
    row_limit = settings.max_review_rows if limit is None else min(
        limit, settings.max_review_rows
    )
    if row_limit <= 0:
        raise ValueError("Review ingestion limit must be positive.")

    owns_connection = connection is None
    if owns_connection:
        connection = connect_database()
    try:
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT review_id, order_id, review_comment_title, "
                "review_comment_message FROM olist_order_reviews_dataset "
                "ORDER BY order_id, review_id LIMIT %s",
                (row_limit,),
            )
            rows = cursor.fetchall()
    finally:
        if owns_connection:
            connection.close()

    chunks: list[TextChunk] = []
    for review_id, order_id, title, message in rows:
        text = " ".join(
            part.strip() for part in (title or "", message or "") if part and part.strip()
        )
        if not text:
            continue
        source_id = f"olist_review:{review_id}:{order_id}"
        chunks.extend(
            _make_chunks(
                source_id,
                text,
                {
                    "document_type": "olist_review",
                    "review_id": str(review_id),
                    "order_id": str(order_id),
                    "citation": f"review:{review_id}/order:{order_id}",
                },
            )
        )
    uploaded = _upload_chunks(chunks, embedder=embedder, upsert=upsert)
    _delete_stale_source_chunks(chunks)
    return IngestionSummary(len(rows), len(chunks), uploaded)


def _resolve_allowed_file(path: Path) -> tuple[Path, str]:
    resolved = path.resolve(strict=True)
    allowed_roots = (
        ("documents", DOCUMENTS_DIR.resolve()),
        ("uploads", UPLOADS_DIR.resolve()),
    )
    for source_type, root in allowed_roots:
        try:
            relative_path = resolved.relative_to(root)
            break
        except ValueError:
            continue
    else:
        raise ValueError(
            f"Document must be explicitly selected from {DOCUMENTS_DIR} "
            f"or {UPLOADS_DIR}: {path}"
        )
    source_path = Path(source_type) / relative_path
    if not resolved.is_file():
        raise ValueError(f"Document is not a regular file: {path}")
    if resolved.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported document type {resolved.suffix!r}; supported: "
            f"{', '.join(sorted(SUPPORTED_EXTENSIONS))}."
        )
    size = resolved.stat().st_size
    if size > MAX_FILE_SIZE_BYTES:
        raise ValueError(
            f"Document {resolved.name!r} is {size:,} bytes; maximum is "
            f"{MAX_FILE_SIZE_BYTES:,} bytes."
        )
    return resolved, source_path.as_posix()


def _extract_document_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".txt":
        return path.read_text(encoding="utf-8-sig")
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader

            reader = PdfReader(path)
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as exc:
            raise ValueError(f"Could not extract text from PDF {path.name!r}.") from exc
    if suffix == ".docx":
        try:
            from docx import Document

            document = Document(path)
            parts = [paragraph.text for paragraph in document.paragraphs]
            parts.extend(
                " ".join(cell.text for cell in row.cells)
                for table in document.tables
                for row in table.rows
            )
            return "\n".join(parts)
        except Exception as exc:
            raise ValueError(f"Could not extract text from DOCX {path.name!r}.") from exc
    if suffix == ".xlsx":
        try:
            from openpyxl import load_workbook

            workbook = load_workbook(path, read_only=True, data_only=True)
            try:
                return "\n".join(
                    " ".join(str(value) for value in row if value is not None)
                    for worksheet in workbook.worksheets
                    for row in worksheet.iter_rows(values_only=True)
                    if any(value is not None for value in row)
                )
            finally:
                workbook.close()
        except Exception as exc:
            raise ValueError(f"Could not extract text from XLSX {path.name!r}.") from exc
    raise ValueError(f"Unsupported document type: {suffix}")


def ingest_documents(
    files: Sequence[Path],
    embedder: Callable[[list[str]], list[list[float]]] | None = None,
    upsert: Callable[..., int] | None = None,
) -> IngestionSummary:
    """Ingest only the explicitly supplied files under the documents/uploads roots."""
    if not files:
        raise ValueError("Select at least one document file to ingest.")
    selected: dict[str, tuple[Path, str]] = {}
    for file_path in files:
        path, relative_path = _resolve_allowed_file(Path(file_path))
        selected[relative_path] = (path, relative_path)

    chunks: list[TextChunk] = []
    for path, relative_path in selected.values():
        text = _extract_document_text(path)
        if not text.strip():
            continue
        source_id = f"document:{relative_path}"
        chunks.extend(
            _make_chunks(
                source_id,
                text,
                {
                    "document_type": path.suffix.lower().lstrip("."),
                    "source_filename": path.name,
                    "source_path": relative_path,
                    "citation": relative_path,
                },
            )
        )
    uploaded = _upload_chunks(chunks, embedder=embedder, upsert=upsert)
    _delete_stale_source_chunks(chunks)
    return IngestionSummary(len(selected), len(chunks), uploaded)
