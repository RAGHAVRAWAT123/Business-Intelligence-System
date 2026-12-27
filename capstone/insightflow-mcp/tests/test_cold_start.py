"""Offline startup, model-cache, timing and timed-out worker recovery regressions."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import importlib
import logging
import sys
from threading import Barrier, Event, get_ident
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

from backend.agents import rag_agent
from backend.config import APISettings
from backend.api.main import create_app
from backend.api.models import ReadyResponse
from backend.services import business_service
from backend.rag import embeddings, retrieval
from backend.services.business_service import ServiceError
from backend.services.request_executor import RequestExecutor
from backend.services.timing import measure_stage


@pytest.fixture
def fake_model(monkeypatch):
    embeddings._cached_model.cache_clear()
    loads, encodes = [], []
    model = SimpleNamespace(
        encode=lambda texts, **kwargs: encodes.append((texts, kwargs)) or [
            [1.0] + [0.0] * 383 for _ in texts
        ]
    )

    def construct(name):
        loads.append((name, get_ident()))
        return model

    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=construct))
    monkeypatch.setattr(embeddings, "get_rag_settings", lambda: SimpleNamespace(
        embedding_model="mock/local-model",
    ))
    yield loads, encodes, model
    embeddings._cached_model.cache_clear()


def test_startup_and_repeated_queries_share_one_validated_model(fake_model):
    loads, encodes, _ = fake_model
    startup_thread = get_ident()
    embeddings.initialize_embeddings()
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(embeddings.embed_query, ["first", "second"]))
    embeddings.initialize_embeddings()
    assert loads == [("mock/local-model", startup_thread)]
    assert all(len(vector) == 384 for vector in results)
    assert len(encodes) == 4
    assert all(options["normalize_embeddings"] for _, options in encodes)


def test_concurrent_cold_cache_misses_construct_only_one_model(fake_model, monkeypatch):
    loads, _, model = fake_model
    barrier, entered, release = Barrier(4), Event(), Event()

    def construct(name):
        loads.append((name, get_ident()))
        entered.set()
        assert release.wait(5)
        return model

    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=construct))

    def query(_):
        barrier.wait(timeout=5)
        return embeddings.embed_query("Concurrent query")

    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks = [pool.submit(query, index) for index in range(4)]
        try:
            assert entered.wait(5)
        finally:
            release.set()
        assert all(len(task.result(timeout=5)) == 384 for task in tasks)
    assert len(loads) == 1


def test_failed_model_initialization_is_not_cached(fake_model, monkeypatch):
    calls = []
    model = fake_model[2]

    def construct(_):
        calls.append(True)
        if len(calls) == 1:
            raise RuntimeError("Private provider details")
        return model

    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=construct))
    with pytest.raises(embeddings.EmbeddingError):
        embeddings.initialize_embeddings()
    embeddings.initialize_embeddings()
    assert len(calls) == 2


def test_api_import_does_not_initialize_embeddings(monkeypatch):
    from backend.api import main

    try:
        with monkeypatch.context() as patch:
            patch.setattr(embeddings, "initialize_embeddings", lambda: pytest.fail(
                "Loading a model during module import is forbidden."
            ))
            importlib.reload(main)
            assert not main.app.state.embedding_ready
    finally:
        importlib.reload(main)


def test_first_rag_api_request_is_already_warm_and_repeated_requests_reuse_model(
    fake_model, monkeypatch,
):
    loads, encodes, _ = fake_model
    startup_threads = []
    original = embeddings.initialize_embeddings

    def initialize():
        startup_threads.append(get_ident())
        original()

    monkeypatch.setattr("backend.api.main.initialize_embeddings", initialize)
    monkeypatch.setattr(business_service, "_configuration", lambda *_: None)
    sources = [{"id": "r1", "text": "Private review text", "score": 0.7,
                "metadata": {"citation": "review:1"}}]
    monkeypatch.setattr(retrieval, "query_vectors", lambda *_: sources)
    monkeypatch.setattr(rag_agent, "get_groq_settings", lambda: SimpleNamespace(
        api_key="private-token", model="mock",
    ))
    monkeypatch.setattr(sys.modules.get("groq") or __import__("groq"), "Groq", lambda **_: SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(
                content='{"answer":"Delivery issue [S1].","excerpts":[]}',
            ))],
        ))),
    ))
    monkeypatch.setattr("backend.api.main.check_readiness", lambda _: ReadyResponse(
        status="ready", checks={"configuration": True, "postgresql": True, "pinecone": True},
    ))
    application = create_app(APISettings())
    assert not application.state.embedding_ready
    with TestClient(application) as client:
        assert len(loads) == len(encodes) == 1
        assert loads[0][1] == startup_threads[0]
        assert application.state.embedding_ready
        for _ in range(2):
            response = client.post("/api/v1/rag", json={"question": "Private question"})
            assert response.status_code == 200
            assert response.json()["citations"] == [{
                "citation_id": "S1",
                "citation": f"source:{rag_agent._safe_source_id('r1')}",
            }]
        assert len(loads) == 1 and len(encodes) == 3
        ready = client.get("/ready")
        assert ready.status_code == 200 and ready.json()["checks"]["embedding_model"]
        application.state.embedding_ready = False
        assert client.get("/ready").status_code == 503
    assert not application.state.embedding_ready


def test_startup_failure_aborts_before_workers_are_created(fake_model, monkeypatch, caplog):
    model = fake_model[2]
    model.encode = lambda *_args, **_kwargs: [[0.0] * 383]
    application = create_app(APISettings())
    with pytest.raises(RuntimeError, match="startup aborted"):
        with TestClient(application):
            pytest.fail("Server must not accept requests after failed warm-up.")
    assert not application.state.embedding_ready
    assert not hasattr(application.state, "executor")
    assert "status=unavailable" in caplog.text


def test_timing_records_all_rag_stages_without_input_or_credentials(fake_model, monkeypatch, caplog):
    monkeypatch.setattr(retrieval, "query_vectors", lambda *_: [
        {"id": "review1", "text": "Secret review", "score": 0.9, "metadata": {"citation": "review:1"}},
    ])
    monkeypatch.setattr(rag_agent, "get_groq_settings", lambda: SimpleNamespace(
        api_key="secret-key", model="mock",
    ))
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=lambda **_: SimpleNamespace(choices=[
            SimpleNamespace(message=SimpleNamespace(content='{"answer":"Delivery [S1].","excerpts":[]}')),
        ]),
    )))
    with caplog.at_level(logging.INFO, logger="backend.services.timing"):
        result = rag_agent.answer_question("Secret user question", client=client)
    assert "[S1]" in result.answer
    for stage in ("embedding_model_initialization", "embedding_native_import",
                  "query_embedding", "pinecone_search", "groq_answer", "rag_total"):
        assert f"stage={stage} status=started" in caplog.text
        assert f"stage={stage} status=completed elapsed_ms=" in caplog.text
    for secret in ("Secret review", "Secret user question", "secret-key"):
        assert secret not in caplog.text


def test_timing_failure_is_sanitized(caplog):
    with caplog.at_level(logging.INFO):
        with pytest.raises(RuntimeError):
            with measure_stage("test"):
                raise RuntimeError("Private exception data")
    assert "stage=test status=failed elapsed_ms=" in caplog.text
    assert "Private exception data" not in caplog.text


@pytest.mark.parametrize("worker_fails", [False, True])
def test_timeout_retains_slot_then_recovers_on_actual_worker_completion(worker_fails, monkeypatch, caplog):
    async def scenario():
        release = Event()
        executor = RequestExecutor(APISettings(concurrency_limit=1, request_timeout_seconds=1))
        submitted = []
        submit = executor._pool.submit

        def track(operation):
            future = submit(operation)
            submitted.append(future)
            return future

        monkeypatch.setattr(executor._pool, "submit", track)

        def slow():
            assert release.wait(5)
            if worker_fails:
                raise RuntimeError("Private worker exception")
            return "finished"

        try:
            with pytest.raises(ServiceError) as timeout:
                await executor.execute(slow)
            assert timeout.value.status_code == 504 and not submitted[0].done()
            for _ in range(3):
                with pytest.raises(ServiceError) as overloaded:
                    await executor.execute(lambda: pytest.fail("Slot released prematurely"))
                assert overloaded.value.status_code == 429
            assert len(submitted) == 1
            release.set()
            if worker_fails:
                with pytest.raises(RuntimeError):
                    await asyncio.wrap_future(submitted[0])
            else:
                assert await asyncio.wrap_future(submitted[0]) == "finished"
            assert await executor.execute(lambda: "recovered") == "recovered"
        finally:
            release.set()
            executor.close()

    with caplog.at_level(logging.INFO):
        asyncio.run(scenario())
    assert "status=timeout" in caplog.text and "worker_active=True" in caplog.text
    assert "slot=released" in caplog.text
    assert "Private worker exception" not in caplog.text


def test_api_recovers_after_504_only_when_original_worker_finishes(fake_model, monkeypatch):
    from backend.api.models import RAGAPIResponse

    release = Event()
    calls = []
    application = create_app(APISettings(concurrency_limit=1, request_timeout_seconds=1))
    with TestClient(application) as client:
        executor = application.state.executor
        submitted = []
        submit = executor._pool.submit

        def track(operation):
            future = submit(operation)
            submitted.append(future)
            return future

        monkeypatch.setattr(executor._pool, "submit", track)

        def rag(request, request_id):
            calls.append(request.question)
            if len(calls) == 1:
                assert release.wait(5)
            return RAGAPIResponse(
                request_id=request_id, question=request.question, answer="No evidence.",
                sources=[], citations=[], insufficient_evidence=True,
            )

        monkeypatch.setattr(application.state.service, "rag", rag)
        try:
            timeout = client.post("/api/v1/rag", json={"question": "first"})
            assert timeout.status_code == 504 and not submitted[0].done()
            assert client.get("/health").status_code == 200
            busy = client.post("/api/v1/rag", json={"question": "must not run"})
            assert busy.status_code == 429
            assert calls == ["first"] and len(submitted) == 1
            release.set()
            submitted[0].result(timeout=5)
            # Waiting through the done callback avoids a thread-completion race.
            with executor._slots:
                pass
            recovered = client.post("/api/v1/rag", json={"question": "second"})
            assert recovered.status_code == 200
            assert calls == ["first", "second"]
        finally:
            release.set()
