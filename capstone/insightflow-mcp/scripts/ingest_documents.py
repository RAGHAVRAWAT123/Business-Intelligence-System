"""CLI for explicitly selected Phase 2 review or document ingestion."""

import argparse
from pathlib import Path
import sys

from backend.rag.embeddings import EmbeddingError
from backend.rag.ingestion import ingest_documents, ingest_reviews
from backend.rag.pinecone_store import PineconeStoreError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("reviews", "documents"),
        default="reviews",
        help="Ingest a bounded set of Olist reviews (default) or selected documents.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Maximum review rows; cannot exceed RAG_MAX_REVIEW_ROWS.",
    )
    parser.add_argument(
        "--file",
        action="append",
        type=Path,
        default=[],
        help="Specific file under data/documents or data/uploads; repeat as needed.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.mode == "reviews" and args.file:
        parser.error("--file can only be used with --mode documents.")
    if args.mode == "documents" and args.limit is not None:
        parser.error("--limit can only be used with --mode reviews.")
    if args.mode == "documents" and not args.file:
        parser.error("--mode documents requires at least one explicit --file.")

    try:
        if args.mode == "reviews":
            result = ingest_reviews(limit=args.limit)
        else:
            result = ingest_documents(args.file)
    except (EmbeddingError, PineconeStoreError, OSError, RuntimeError, ValueError) as exc:
        print(f"Ingestion failed: {exc}", file=sys.stderr)
        return 1

    print(f"Processed rows/files: {result.processed_rows:,}")
    print(f"Text chunks: {result.chunks:,}")
    print(f"Uploaded vectors: {result.uploaded_vectors:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
