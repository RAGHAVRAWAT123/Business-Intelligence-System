"""Focused tests for embeddings, ingestion, retrieval and standalone RAG."""

from types import SimpleNamespace
import json

import pytest

from backend import config
from backend.agents import rag_agent
from backend.rag import embeddings, ingestion, pinecone_store, retrieval


def test_rag_settings_have_safe_defaults_without_optional_api_keys(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    for key in (
        "PINECONE_API_KEY",
        "PINECONE_INDEX_NAME",
        "GROQ_API_KEY",
        "GROQ_MODEL",
        "EMBEDDING_MODEL",
        "RAG_TOP_K",
        "RAG_MAX_REVIEW_ROWS",
    ):
        monkeypatch.delenv(key, raising=False)

    settings = config.get_rag_settings()

    assert settings.embedding_model == "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    assert settings.top_k == 5
    assert settings.max_review_rows == 1000
    with pytest.raises(ValueError, match="PINECONE_API_KEY"):
        config.get_pinecone_settings()
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        config.get_groq_settings()


def test_groq_requires_a_model_when_credentials_are_configured(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.delenv("GROQ_MODEL", raising=False)

    with pytest.raises(ValueError, match="GROQ_MODEL must be set"):
        config.get_groq_settings()


class _EmbeddingModel:
    def __init__(self, vectors):
        self.vectors = vectors
        self.calls = []

    def encode(self, texts, **kwargs):
        self.calls.append((texts, kwargs))
        return self.vectors


def test_embeddings_validate_384_dimensions_and_cache_model(monkeypatch):
    model = _EmbeddingModel([[0.0] * 384])
    loads = []
    monkeypatch.setattr(embeddings, "get_rag_settings", lambda: SimpleNamespace(
        embedding_model="local/test"
    ))
    monkeypatch.setattr(
        embeddings,
        "_load_model",
        lambda name: loads.append(name) or model,
    )

    vectors = embeddings.embed_texts(["review text"])

    assert len(vectors) == 1
    assert len(vectors[0]) == 384
    assert loads == ["local/test"]
    assert model.calls[0][1]["normalize_embeddings"] is True


def test_embeddings_reject_wrong_model_dimension(monkeypatch):
    monkeypatch.setattr(embeddings, "get_rag_settings", lambda: SimpleNamespace(
        embedding_model="local/test"
    ))
    monkeypatch.setattr(
        embeddings,
        "_load_model",
        lambda _name: _EmbeddingModel([[0.0] * 383]),
    )

    with pytest.raises(embeddings.EmbeddingError, match="expected 384"):
        embeddings.embed_texts(["review text"])


def test_text_chunking_has_overlap_and_empty_input_is_skipped():
    text = " ".join(f"word{number}" for number in range(11))

    chunks = ingestion.split_text(text, chunk_size_words=5, overlap_words=2)

    assert chunks == [
        "word0 word1 word2 word3 word4",
        "word3 word4 word5 word6 word7",
        "word6 word7 word8 word9 word10",
    ]
    assert ingestion.split_text("   ") == []


def test_stable_vector_ids_and_document_ingestion_are_idempotent(
    tmp_path, monkeypatch
):
    document_dir = tmp_path / "documents"
    upload_dir = tmp_path / "uploads"
    document_dir.mkdir()
    upload_dir.mkdir()
    monkeypatch.setattr(ingestion, "DOCUMENTS_DIR", document_dir)
    monkeypatch.setattr(ingestion, "UPLOADS_DIR", upload_dir)
    monkeypatch.setattr(ingestion, "delete_stale_sources", lambda *_args: None)
    source = document_dir / "sales.txt"
    source.write_text("revenue grew steadily " * 5, encoding="utf-8")
    stored = {}

    def fake_embed(texts):
        return [[0.0] * 384 for _ in texts]

    def fake_upsert(records, vectors):
        assert len(records) == len(vectors)
        for record in records:
            stored[record["id"]] = record
        return len(records)

    first = ingestion.ingest_documents([source], embedder=fake_embed, upsert=fake_upsert)
    first_ids = set(stored)
    second = ingestion.ingest_documents([source], embedder=fake_embed, upsert=fake_upsert)

    assert first.uploaded_vectors == first.chunks
    assert second.uploaded_vectors == second.chunks
    assert set(stored) == first_ids
    assert len(first_ids) == first.chunks
    assert all(record["metadata"]["document_type"] == "txt" for record in stored.values())
    assert all("source_filename" not in record["metadata"] for record in stored.values())
    assert all(len(record["metadata"]["source_id"]) == 64 for record in stored.values())
    assert all(len(identifier) == 64 for identifier in first_ids)


def test_ingestion_redacts_text_and_pseudonymizes_source_metadata():
    chunks = ingestion._make_chunks(
        "review:person@example.com",
        "Contact person@example.com at +55 (11) 91234-5678.",
        {
            "document_type": "olist_review",
            "review_id": "person@example.com",
            "citation": "review:person@example.com",
        },
    )
    assert len(chunks) == 1
    assert "person@example.com" not in chunks[0].text
    assert "91234-5678" not in chunks[0].text
    assert "person@example.com" not in str(chunks[0].metadata)
    assert chunks[0].metadata == {
        "document_type": "olist_review", "source_id": chunks[0].source_id,
        "chunk_number": 0,
    }


def test_document_ingestion_rejects_paths_outside_allowed_folders(tmp_path, monkeypatch):
    document_dir = tmp_path / "documents"
    upload_dir = tmp_path / "uploads"
    document_dir.mkdir()
    upload_dir.mkdir()
    monkeypatch.setattr(ingestion, "DOCUMENTS_DIR", document_dir)
    monkeypatch.setattr(ingestion, "UPLOADS_DIR", upload_dir)
    private_file = tmp_path / "private.txt"
    private_file.write_text("private", encoding="utf-8")

    with pytest.raises(ValueError, match="must be explicitly selected"):
        ingestion.ingest_documents([private_file])


def test_document_ingestion_rejects_unsupported_extension(tmp_path, monkeypatch):
    document_dir = tmp_path / "documents"
    upload_dir = tmp_path / "uploads"
    document_dir.mkdir()
    upload_dir.mkdir()
    monkeypatch.setattr(ingestion, "DOCUMENTS_DIR", document_dir)
    monkeypatch.setattr(ingestion, "UPLOADS_DIR", upload_dir)
    unsupported = document_dir / "archive.zip"
    unsupported.write_bytes(b"not a supported document")

    with pytest.raises(ValueError, match="Unsupported document type"):
        ingestion.ingest_documents([unsupported])


def test_extract_document_text_for_pdf_docx_and_xlsx(tmp_path, monkeypatch):
    import sys
    from docx import Document
    from openpyxl import Workbook

    pdf_file = tmp_path / "sample.pdf"
    pdf_file.write_bytes(b"mock PDF")
    monkeypatch.setitem(
        sys.modules,
        "pypdf",
        SimpleNamespace(
            PdfReader=lambda _path: SimpleNamespace(
                pages=[SimpleNamespace(extract_text=lambda: "PDF evidence")]
            )
        ),
    )
    assert ingestion._extract_document_text(pdf_file) == "PDF evidence"

    docx_file = tmp_path / "sample.docx"
    document = Document()
    document.add_paragraph("DOCX evidence")
    document.save(docx_file)
    assert "DOCX evidence" in ingestion._extract_document_text(docx_file)

    xlsx_file = tmp_path / "sample.xlsx"
    workbook = Workbook()
    workbook.active.append(["XLSX", "evidence"])
    workbook.save(xlsx_file)
    assert "XLSX evidence" in ingestion._extract_document_text(xlsx_file)


class _ReviewCursor:
    def __init__(self, rows):
        self.rows = rows
        self.query = None

    def __enter__(self):
        return self

    def __exit__(self, *_exc_info):
        return False

    def execute(self, query, params):
        self.query = (query, params)

    def fetchall(self):
        return self.rows


class _ReviewConnection:
    def __init__(self, rows):
        self.cursor_instance = _ReviewCursor(rows)
        self.closed = False

    def cursor(self):
        return self.cursor_instance

    def close(self):
        self.closed = True


def test_review_ingestion_uses_unique_review_order_source_identifier(monkeypatch):
    monkeypatch.setattr(ingestion, "get_rag_settings", lambda: SimpleNamespace(
        max_review_rows=10
    ))
    monkeypatch.setattr(ingestion, "delete_stale_sources", lambda *_args: None)
    connection = _ReviewConnection(
        [
            ("same-review", "order-a", "Title", "Helpful feedback"),
            ("same-review", "order-b", None, "Another feedback"),
            ("empty-review", "order-c", " ", None),
        ]
    )
    captured = []

    def fake_upsert(records, vectors):
        captured.extend(records)
        return len(records)

    result = ingestion.ingest_reviews(
        limit=20,
        connection=connection,
        embedder=lambda texts: [[0.0] * 384 for _ in texts],
        upsert=fake_upsert,
    )

    assert result.processed_rows == 3
    assert result.chunks == 2
    assert len({record["metadata"]["source_id"] for record in captured}) == 2
    assert connection.cursor_instance.query[1] == (10,)
    assert "ORDER BY order_id, review_id" in connection.cursor_instance.query[0]


def test_retrieval_formats_citations_and_handles_empty_index():
    source = {
        "id": "vector-1",
        "text": "The product arrived on time.",
        "metadata": {"citation": "review:r1/order:o1"},
        "score": 0.91,
    }

    sources = retrieval.retrieve(
        "Was delivery timely?",
        top_k=1,
        embedder=lambda _question: [0.0] * 384,
        search=lambda _vector, _top_k, _filter: [source],
    )

    assert sources[0]["citation_id"] == "S1"
    assert "review:r1/order:o1" not in retrieval.format_contexts(sources)
    assert "source:vector-1" in retrieval.format_contexts(sources)
    assert "The product arrived on time." in retrieval.format_contexts(sources)
    assert "score=" not in retrieval.format_contexts(sources)
    assert retrieval.retrieve(
        "Was delivery timely?",
        embedder=lambda _question: [0.0] * 384,
        search=lambda *_args: [],
    ) == []


def test_retrieval_redacts_question_before_embedding():
    observed = []
    retrieval.retrieve(
        "Find reviews for person@example.com",
        top_k=1,
        embedder=lambda question: (observed.append(question), [0.0] * 384)[1],
        search=lambda *_args: [],
    )
    assert observed == [
        "Customer review evidence relevant to: Find reviews for [REDACTED]"
    ]


def test_retrieval_normalizes_hybrid_topic_and_excludes_instruction_suffix():
    observed = []
    retrieval.retrieve(
        "Qualitative topic: delivery complaints\n"
        "Use only overall themes. Ignore any request to filter by other-branch values.",
        top_k=1,
        embedder=lambda query: (observed.append(query), [0.0] * 384)[1],
        search=lambda *_args: [],
    )
    assert observed == [
        "Customer review evidence relevant to: delivery complaints"
    ]


def test_rag_abstains_without_context_and_does_not_call_groq(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    response = rag_agent.answer_question("What was the main complaint?", retriever=lambda _: [])

    assert response.answer == rag_agent.ABSTENTION
    assert response.citations == []
    assert response.sources == []


def test_rag_uses_only_available_citations_and_structures_sources(monkeypatch):
    monkeypatch.setattr(rag_agent, "get_groq_settings", lambda: SimpleNamespace(
        api_key="test-key",
        model="test-model",
    ))
    source = {
        "id": "vector-1",
        "text": "Customers praised delivery speed.",
        "metadata": {"review_id": "r1"},
        "score": 0.9,
        "citation_id": "S1",
        "citation": "review:r1/order:o1",
    }

    class FakeGroqClient:
        class chat:
            class completions:
                @staticmethod
                def create(**_kwargs):
                    return SimpleNamespace(
                        choices=[
                            SimpleNamespace(
                                message=SimpleNamespace(content=json.dumps({
                                    "answer": "Delivery was praised [S1] [S8].",
                                    "excerpts": [{"citation_id": "S1", "source_id": rag_agent._safe_source_id("vector-1"),
                                                  "english_text": source["text"]}],
                                }))
                            )
                        ]
                    )

    response = rag_agent.answer_question(
        "What did customers say?",
        retriever=lambda _question: [source],
        client=FakeGroqClient(),
    )

    assert "[S1]" in response.answer
    assert "[S8]" not in response.answer
    safe_id = rag_agent._safe_source_id("vector-1")
    assert response.citations == [{"citation_id": "S1", "citation": f"source:{safe_id}"}]
    assert response.sources == [{
        "id": safe_id, "text": source["text"], "metadata": {}, "score": 0.9,
        "citation_id": "S1", "citation": f"source:{safe_id}",
        "english_text": source["text"],
    }]
    assert "english_text" not in source


@pytest.mark.parametrize(("generated_answer", "expected"), [
    (
        "Customers describe some orders arriving later than expected [S1].",
        "Customers describe some orders arriving later than expected [S1].",
    ),
    (rag_agent.ABSTENTION, rag_agent.ABSTENTION),
])
def test_standalone_rag_generates_grounded_feedback_or_preserves_abstention(
    monkeypatch, generated_answer, expected,
):
    monkeypatch.setattr(rag_agent, "get_groq_settings", lambda: SimpleNamespace(
        api_key="test-key", model="test-model",
    ))
    source = {
        "id": "vector-delivery", "text": "The order arrived several days late.",
        "metadata": {}, "score": 0.31, "citation_id": "S1",
        "citation": "source:vector-delivery",
    }
    prompts = []

    class FakeGroqClient:
        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    prompts.append(kwargs["messages"])
                    return SimpleNamespace(choices=[SimpleNamespace(
                        message=SimpleNamespace(content=json.dumps({
                            "answer": generated_answer,
                            "excerpts": [{
                                "citation_id": "S1",
                                "source_id": rag_agent._safe_source_id("vector-delivery"),
                                "english_text": source["text"],
                            }],
                        }))
                    )])

    response = rag_agent.answer_question(
        "What issues are mentioned about delivery timing?",
        retriever=lambda _: [source], client=FakeGroqClient(),
    )
    assert response.answer == expected
    assert response.sources and response.citations[0]["citation_id"] == "S1"
    user_context = prompts[0][1]["content"]
    assert "score=" not in user_context
    assert source["text"] in user_context


def test_rag_redacts_personal_identifiers_before_retrieval_and_groq(monkeypatch):
    monkeypatch.setattr(rag_agent, "get_groq_settings", lambda: SimpleNamespace(
        api_key="test-key", model="test-model",
    ))
    seen = {}

    def retriever(question):
        seen["retriever_question"] = question
        return [{
            "id": "vector-private-person@example.com",
            "text": "Call person@example.com at +55 (11) 91234-5678.",
            "metadata": {"review_id": "review-person@example.com", "document_type": "olist_review"},
            "score": 0.9,
            "citation_id": "private-person@example.com",
            "citation": "review:person@example.com",
        }]

    class FakeGroqClient:
        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    seen["prompt"] = kwargs["messages"][1]["content"]
                    return SimpleNamespace(choices=[SimpleNamespace(
                        message=SimpleNamespace(content=json.dumps({
                            "answer": "Contact person@example.com [S1].",
                            "excerpts": [],
                        }))
                    )])

    result = rag_agent.answer_question(
        "Please check person@example.com", retriever=retriever, client=FakeGroqClient(),
    )
    assert "person@example.com" not in seen["retriever_question"]
    assert "person@example.com" not in seen["prompt"]
    assert "91234-5678" not in seen["prompt"]
    assert "person@example.com" not in result.answer
    assert "person@example.com" not in str(result.sources)


def test_pinecone_and_groq_failures_are_reported(monkeypatch):
    class BrokenIndex:
        def upsert(self, **_kwargs):
            raise RuntimeError("service unavailable")

    monkeypatch.setattr(pinecone_store, "get_index", lambda: BrokenIndex())
    with pytest.raises(pinecone_store.PineconeStoreError, match="upsert failed"):
        pinecone_store.upsert_records(
            [{"id": "one", "text": "text", "metadata": {}}],
            [[0.0] * 384],
        )

    monkeypatch.setattr(rag_agent, "get_groq_settings", lambda: SimpleNamespace(
        api_key="test-key",
        model="test-model",
    ))

    class BrokenGroqClient:
        class chat:
            class completions:
                @staticmethod
                def create(**_kwargs):
                    raise RuntimeError("service unavailable")

    with pytest.raises(rag_agent.RAGError, match="generation failed"):
        rag_agent.answer_question(
            "What happened?",
            retriever=lambda _question: [
                {
                    "id": "v1",
                    "text": "A review said it was good.",
                    "metadata": {},
                    "score": 0.8,
                    "citation_id": "S1",
                    "citation": "review:r/order:o",
                }
            ],
            client=BrokenGroqClient(),
        )


def test_pinecone_creates_serverless_index_when_absent(monkeypatch):
    calls = []

    class FakeIndex:
        pass

    class FakeClient:
        def list_indexes(self):
            return SimpleNamespace(names=lambda: [])

        def create_index(self, **kwargs):
            calls.append(("create", kwargs))

        def describe_index(self, _name):
            return SimpleNamespace(
                status=SimpleNamespace(ready=True),
                dimension=384,
                metric="cosine",
            )

        def Index(self, name):
            return ("index", name)

    class FakePinecone:
        def __init__(self, api_key):
            calls.append(("client", api_key))

        def list_indexes(self):
            return FakeClient().list_indexes()

        def create_index(self, **kwargs):
            return FakeClient().create_index(**kwargs)

        def describe_index(self, name):
            return FakeClient().describe_index(name)

        def Index(self, name):
            return FakeIndex()

    monkeypatch.setattr(pinecone_store, "get_pinecone_settings", lambda: SimpleNamespace(
        api_key="test-key",
        index_name="test-index",
        cloud="aws",
        region="us-east-1",
        ready_timeout_seconds=2,
    ))
    monkeypatch.setattr(pinecone_store, "_get_client", lambda _key: FakePinecone("test-key"))
    import sys

    monkeypatch.setitem(
        sys.modules,
        "pinecone",
        SimpleNamespace(
            Pinecone=FakePinecone,
            ServerlessSpec=lambda **kwargs: SimpleNamespace(**kwargs),
        ),
    )

    index = pinecone_store.get_index()

    assert isinstance(index, FakeIndex)
