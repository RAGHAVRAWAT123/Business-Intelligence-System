"""Run a single retrieval-augmented question from PowerShell."""

import argparse
import sys

from backend.agents.rag_agent import RAGError, answer_question
from backend.rag.embeddings import EmbeddingError
from backend.rag.pinecone_store import PineconeStoreError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", help="Natural-language question to ask the Olist corpus.")
    args = parser.parse_args(argv)

    try:
        response = answer_question(args.question)
    except (EmbeddingError, PineconeStoreError, RAGError, OSError, ValueError) as exc:
        print(f"RAG query failed: {exc}", file=sys.stderr)
        return 1

    print("Answer:")
    print(response.answer)
    if response.sources:
        print("\nSources:")
        for source in response.sources:
            score = source.get("score")
            print(f"  [{source['citation_id']}] {source['citation']} (score={score})")
    else:
        print("\nNo matching indexed sources were found.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
