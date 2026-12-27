"""Offline API validation, evidence, authentication and execution tests."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from decimal import Decimal
from threading import Event
from types import SimpleNamespace
from uuid import UUID, uuid4

from fastapi import HTTPException
from fastapi.testclient import TestClient
import pytest

from backend.agents.rag_agent import ABSTENTION, RAGError, RAGResponse
from backend.agents.sql_agent import SQLResponse
from backend.agents.state import WorkflowResult
from backend.config import APISettings, get_api_settings
from backend.api.main import create_app
from backend.api.models import QueryResponse, ReadyResponse
from backend.services import business_service, readiness
from backend.services.business_service import ServiceError, _configuration
from backend.services.request_executor import RequestExecutor
from backend.services.sql_service import QueryResult


def workflow(question, request_id, route="sql", **_):
    sources = [{
        "id": "review1", "text": "Entrega atrasada.", "citation_id": "S1",
        "citation": "review:1", "score": 0.7, "metadata": {"order_id": "1"},
    }] if route in {"rag", "hybrid"} else []
    return WorkflowResult(
        question=question, request_id=request_id, route=route, plan={},
        final_answer="Evidence [S1]" if sources else "SP: 41746",
        sql="SELECT approved query" if route != "rag" else None,
        sql_columns=["state", "orders"] if route != "rag" else [],
        sql_rows=[("SP", 41746)] if route != "rag" else [],
        rag_sources=sources, metrics={}, report=None, activity_log=[],
        errors=[], partial_success=False,
        agents_executed=["sql", "rag", "analytics", "report"] if route == "hybrid" else [route],
        pending_tasks=[], step_count=7 if route == "hybrid" else 3,
    )


@pytest.fixture(autouse=True)
def mock_embedding_startup(monkeypatch):
    monkeypatch.setattr("backend.api.main.initialize_embeddings", lambda: None)


@pytest.fixture
def api(monkeypatch):
    monkeypatch.setattr(business_service, "_configuration", lambda *_: None)
    monkeypatch.setattr(business_service, "run_workflow", workflow)
    application = create_app(APISettings())
    with TestClient(application, raise_server_exceptions=False) as client:
        yield application, client


def test_health_has_no_external_calls_and_import_is_lazy(monkeypatch):
    import importlib

    def forbidden(*_, **__):
        pytest.fail("Liveness/import must not call external services.")

    monkeypatch.setattr(business_service, "run_workflow", forbidden)
    monkeypatch.setattr(readiness, "check_postgres", forbidden)
    monkeypatch.setattr(readiness, "check_pinecone", forbidden)
    importlib.reload(importlib.import_module("backend.api.main"))
    monkeypatch.setattr("backend.api.main.initialize_embeddings", lambda: None)
    with TestClient(create_app(APISettings())) as client:
        assert client.get("/health").json() == {"status": "ok", "service": "insightflow-api"}


@pytest.mark.parametrize("ready,status", [(True, 200), (False, 503)])
def test_readiness_status(api, monkeypatch, ready, status):
    _, client = api
    monkeypatch.setattr("backend.api.main.check_readiness", lambda _: ReadyResponse(
        status="ready" if ready else "unavailable",
        checks={"configuration": True, "postgresql": ready, "pinecone": ready},
    ))
    response = client.get("/ready")
    assert response.status_code == status
    assert response.json()["checks"]["postgresql"] is ready


def test_readiness_categorizes_failures_without_details(monkeypatch):
    for name in ("get_groq_settings", "get_sql_settings", "get_pinecone_settings", "get_rag_settings"):
        monkeypatch.setattr(readiness, name, lambda: None)
    monkeypatch.setattr(readiness, "check_postgres", lambda _: True)

    def broken(_):
        raise RuntimeError("secret host/password")

    monkeypatch.setattr(readiness, "check_pinecone", broken)
    result = readiness.check_readiness(APISettings())
    assert result.checks == {"configuration": True, "postgresql": True, "pinecone": False}
    assert "secret" not in result.model_dump_json()


@pytest.mark.parametrize("body", [
    {}, {"question": ""}, {"question": "   "}, {"question": "x" * 4001},
    {"question": 42}, {"question": "Revenue?", "sql": "DROP TABLE secret"},
])
def test_strict_requests_rejected_without_echoing_input(api, body):
    _, client = api
    for endpoint in ("query", "sql", "rag"):
        response = client.post(f"/api/v1/{endpoint}", json=body)
        assert response.status_code == 422
        assert response.json()["error"]["category"] == "validation"
        assert "DROP" not in response.text and "secret" not in response.text


@pytest.mark.parametrize("route", ["sql", "rag", "hybrid"])
def test_query_reuses_workflow_and_preserves_evidence(api, monkeypatch, route):
    _, client = api
    calls = []

    def run(question, **kwargs):
        calls.append((question, kwargs))
        return workflow(question, route=route, **kwargs)

    monkeypatch.setattr(business_service, "run_workflow", run)
    request_id = str(uuid4())
    response = client.post(
        "/api/v1/query", json={"question": "Business question"},
        headers={"X-Request-ID": request_id},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["request_id"] == response.headers["X-Request-ID"] == request_id
    assert body["route"] == route
    assert calls == [("Business question", {
        "request_id": request_id, "max_steps": 10, "recursion_limit": 12,
    })]
    if route in {"rag", "hybrid"}:
        assert body["citations"] == [{"citation_id": "S1", "citation": "review:1"}]
        assert body["rag_sources"][0]["metadata"] == {"order_id": "1"}


def test_query_returns_complete_json_and_stream_endpoint_is_removed(api):
    application, client = api
    response = client.post("/api/v1/query", json={"question": "Revenue?"})
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json"
    result = QueryResponse.model_validate(response.json())
    assert result.final_answer == "SP: 41746"
    assert result.sql_columns == ["state", "orders"]
    assert result.sql_rows == [("SP", 41746)]
    assert "/api/v1/query/stream" not in application.openapi()["paths"]
    assert client.post("/api/v1/query/stream", json={"question": "Revenue?"}).status_code == 404


def test_partial_success_is_http_200(api, monkeypatch):
    _, client = api

    def partial(question, request_id, **kwargs):
        result = workflow(question, request_id)
        result.partial_success = True
        result.errors = [{"agent": "rag", "category": "retrieval", "message": "RAG unavailable."}]
        return result

    monkeypatch.setattr(business_service, "run_workflow", partial)
    response = client.post("/api/v1/query", json={"question": "Compare feedback"})
    assert response.status_code == 200 and response.json()["partial_success"]
    assert response.json()["errors"][0]["agent"] == "rag"


def test_insufficient_rag_is_a_truthful_http_200_not_a_dependency_failure(api, monkeypatch):
    _, client = api

    def abstained(question, request_id, **_):
        result = workflow(question, request_id, route="rag")
        result.final_answer = (
            "No supported answer\n\nRetrieved reviews were not sufficient to support a "
            "grounded answer. No review-based conclusion was generated."
        )
        result.rag_sources = [{
            "id": "safe-vector", "text": "Unrelated review.", "citation_id": "S1",
            "citation": "source:safe-vector", "score": 0.5, "metadata": {},
        }]
        result.errors = [{
            "agent": "rag", "category": "insufficient",
            "message": "Retrieved evidence is insufficient.",
        }]
        return result

    monkeypatch.setattr(business_service, "run_workflow", abstained)
    response = client.post(
        "/api/v1/query", json={"question": "What are customers saying about late deliveries?"},
    )
    assert response.status_code == 200
    assert "not sufficient to support a grounded answer" in response.json()["final_answer"]
    assert response.json()["errors"][0]["category"] == "insufficient"


def test_supervisor_provider_failure_is_not_returned_as_success(api, monkeypatch):
    _, client = api
    monkeypatch.setattr(business_service, "run_workflow", lambda question, request_id, **_: (
        workflow(question, request_id, route="clarification")
        .model_copy(update={
            "sql_rows": [], "rag_sources": [], "errors": [{
                "agent": "supervisor", "category": "provider",
                "message": "Structured routing failed.",
            }],
        })
    ))
    response = client.post("/api/v1/query", json={"question": "Compare sales evidence"})
    assert response.status_code == 503
    assert response.json()["error"]["category"] == "provider"


@pytest.mark.parametrize(("category", "status"), [
    ("provider", 503),
    ("provider_rate_limit", 503),
    ("provider_outage", 503),
    ("provider_timeout", 503),
    ("provider_network", 503),
    ("provider_authentication", 502),
    ("provider_request", 502),
    ("invalid_plan", 502),
    ("internal", 500),
])
def test_supervisor_failures_keep_their_actual_api_category(api, monkeypatch, category, status):
    _, client = api
    monkeypatch.setattr(business_service, "run_workflow", lambda question, request_id, **_: (
        workflow(question, request_id, route="clarification").model_copy(update={
            "sql_rows": [], "rag_sources": [], "errors": [{
                "agent": "supervisor", "category": category,
                "message": "Safe fallback used.",
            }],
        })
    ))
    response = client.post("/api/v1/query", json={"question": "Compare business results"})
    assert response.status_code == status
    assert response.json()["error"]["category"] == category
    if category == "invalid_plan":
        assert "could not produce a valid workflow plan" in response.json()["error"]["message"]


def test_generated_request_id_and_safe_openapi(api):
    _, client = api
    response = client.post(
        "/api/v1/query", json={"question": "Orders?"}, headers={"X-Request-ID": "invalid secret"},
    )
    UUID(response.json()["request_id"])
    assert "invalid secret" not in response.text
    spec = client.get("/openapi.json").json()
    assert spec["components"]["securitySchemes"]["APIKeyHeader"]["name"] == "X-API-Key"
    assert "/api/v1/analytics" not in spec["paths"]
    assert client.get("/docs").status_code == 200


@pytest.mark.parametrize("key", [None, "incorrect", "local-key"])
def test_authentication_and_public_health(monkeypatch, key):
    monkeypatch.setattr(business_service, "_configuration", lambda *_: None)
    monkeypatch.setattr(business_service, "run_workflow", workflow)
    with TestClient(create_app(APISettings(api_key="local-key"))) as client:
        assert client.get("/health").status_code == 200
        headers = {"X-API-Key": key} if key else {}
        response = client.post("/api/v1/query", json={"question": "Orders?"}, headers=headers)
        assert response.status_code == (200 if key == "local-key" else 401)
        assert "local-key" not in response.text and "incorrect" not in response.text
        if key != "local-key":
            assert response.json()["error"]["category"] == "authentication"
            for endpoint in ("/ready", "/api/v1/sql", "/api/v1/rag"):
                other = client.get(endpoint) if endpoint == "/ready" else client.post(
                    endpoint, json={"question": "Orders?"}
                )
                assert other.status_code == 401


def test_deployed_settings_require_key_and_restrict_cors(monkeypatch):
    with pytest.raises(ValueError, match="required"):
        APISettings(environment="deployed")
    with pytest.raises(ValueError, match="wildcard"):
        APISettings(cors_origins=("*",))
    monkeypatch.setattr("backend.config._load_environment", lambda: None)
    monkeypatch.setenv("INSIGHTFLOW_ENV", "deployed")
    monkeypatch.delenv("INSIGHTFLOW_API_KEY", raising=False)
    with pytest.raises(ValueError, match="required"):
        get_api_settings()


def test_cors_only_configured_origin():
    with TestClient(create_app(APISettings(cors_origins=("http://localhost:8501",)))) as client:
        allowed = client.get("/health", headers={"Origin": "http://localhost:8501"})
        assert allowed.headers["access-control-allow-origin"] == "http://localhost:8501"
        assert "access-control-allow-credentials" not in allowed.headers
        denied = client.get("/health", headers={"Origin": "https://unapproved.example"})
        assert "access-control-allow-origin" not in denied.headers


@pytest.mark.parametrize("error,status,category", [
    (ServiceError(503, "dependency", "Service unavailable."), 503, "dependency"),
    (RuntimeError("secret password"), 500, "internal"),
    (HTTPException(403, "secret authorization details"), 403, "authorization"),
])
def test_safe_central_errors(api, monkeypatch, error, status, category):
    _, client = api

    def broken(*_, **__):
        raise error

    monkeypatch.setattr(business_service, "run_workflow", broken)
    response = client.post("/api/v1/query", json={"question": "Orders?"})
    assert response.status_code == status
    assert response.json()["error"]["category"] == category
    assert response.json()["request_id"] == response.headers["X-Request-ID"]
    assert "secret" not in response.text and "Traceback" not in response.text


def test_decimal_date_uuid_and_metadata_serialization(api, monkeypatch):
    _, client = api
    identifier = uuid4()

    def run(question, request_id, **_):
        result = workflow(question, request_id, "hybrid")
        result.sql_rows = [(Decimal("123456789.123456789"), date(2018, 1, 1),
                            datetime(2018, 1, 1, 12, 30), identifier)]
        result.metrics = {"revenue": Decimal("1.10")}
        result.rag_sources[0]["metadata"]["date"] = date(2018, 1, 1)
        return result

    monkeypatch.setattr(business_service, "run_workflow", run)
    response = client.post("/api/v1/query", json={"question": "Revenue?"})
    assert response.status_code == 200
    assert response.json()["sql_rows"][0] == [
        "123456789.123456789", "2018-01-01", "2018-01-01T12:30:00", str(identifier),
    ]
    assert response.json()["metrics"]["revenue"] == "1.10"
    assert response.json()["rag_sources"][0]["metadata"]["date"] == "2018-01-01"


def test_direct_sql_uses_only_existing_guarded_agent(api, monkeypatch):
    _, client = api
    calls = []

    def sql(question):
        calls.append(question)
        return SQLResponse(question, "SELECT guarded", QueryResult(["revenue"], [
            (Decimal("200.10"),),
        ], 100), None, None, 1)

    monkeypatch.setattr(business_service, "answer_sql_question", sql)
    response = client.post("/api/v1/sql", json={"question": "Revenue?"})
    assert response.status_code == 200
    assert calls == ["Revenue?"]
    assert response.json()["rows"] == [["200.10"]]
    assert response.json()["attempts"] == 1


@pytest.mark.parametrize("category", ["connection", "configuration", "generation", "role", "schema"])
def test_sql_dependency_errors_are_sanitized(api, monkeypatch, category):
    _, client = api
    monkeypatch.setattr(business_service, "answer_sql_question", lambda question: SQLResponse(
        question, None, None, "secret credentials", category, 1,
    ))
    response = client.post("/api/v1/sql", json={"question": "Orders?"})
    assert response.status_code == 503 and "secret" not in response.text


def test_sql_validation_refusal_is_not_dependency_failure(api, monkeypatch):
    _, client = api
    monkeypatch.setattr(business_service, "answer_sql_question", lambda question: SQLResponse(
        question, "DELETE unsafe", None, "private diagnostic", "validation", 1,
    ))
    response = client.post("/api/v1/sql", json={"question": "Delete orders"})
    assert response.status_code == 200
    assert response.json()["error_category"] == "validation"
    assert "private" not in response.text


def test_sql_privacy_error_explains_safe_restriction_without_query_details(api, monkeypatch):
    _, client = api
    monkeypatch.setattr(business_service, "answer_sql_question", lambda question: SQLResponse(
        question, "SELECT customer_id FROM customers", None,
        "Only aggregated metrics and privacy-reviewed dimensions may be returned.",
        "privacy", 1,
    ))
    response = client.post("/api/v1/sql", json={"question": "Show customer details"})
    assert response.status_code == 200
    assert response.json()["error_category"] == "privacy"
    assert "aggregated metrics and privacy-reviewed dimensions" in response.json()["error"]
    assert "private diagnostic" not in response.text


@pytest.mark.parametrize("empty", [False, True])
def test_rag_sources_citations_and_insufficient_evidence(api, monkeypatch, empty):
    _, client = api
    sample = workflow("feedback", "id", "rag")
    monkeypatch.setattr(business_service, "answer_question", lambda _: RAGResponse(
        ABSTENTION if empty else "Delivery [S1].",
        [] if empty else [{"citation_id": "S1", "citation": "review:1"}],
        [] if empty else sample.rag_sources,
    ))
    response = client.post("/api/v1/rag", json={"question": "Delivery?"})
    assert response.status_code == 200
    assert response.json()["insufficient_evidence"] is empty
    if not empty:
        assert response.json()["citations"][0]["citation_id"] == "S1"


def test_rag_dependency_error(api, monkeypatch):
    _, client = api

    def fail(_):
        raise RAGError("secret token")

    monkeypatch.setattr(business_service, "answer_question", fail)
    response = client.post("/api/v1/rag", json={"question": "Delivery?"})
    assert response.status_code == 503 and "secret" not in response.text


def test_internal_error_is_sanitized_even_with_server_exception_reporting(api, monkeypatch, caplog):
    application, _ = api

    def broken(*_, **__):
        raise RuntimeError("sensitive-token-value")

    monkeypatch.setattr(business_service, "run_workflow", broken)
    with TestClient(application) as client:
        response = client.post("/api/v1/query", json={"question": "Orders?"})
        assert response.status_code == 500
        assert "sensitive-token-value" not in response.text + caplog.text


def test_readiness_timeout_is_503(api, monkeypatch):
    application, client = api

    async def deadline(_):
        raise ServiceError(504, "timeout", "Request deadline exceeded.")

    monkeypatch.setattr(application.state.readiness_executor, "execute", deadline)
    response = client.get("/ready")
    assert response.status_code == 503
    assert response.json()["checks"]["embedding_model"]
    assert not any(value for name, value in response.json()["checks"].items() if name != "embedding_model")


def test_api_request_timeout_has_structured_504(api, monkeypatch):
    application, client = api

    async def deadline(_):
        raise ServiceError(504, "timeout", "Work may still be finishing; it was not retried.")

    monkeypatch.setattr(application.state.executor, "execute", deadline)
    response = client.post("/api/v1/query", json={"question": "Orders?"})
    assert response.status_code == 504
    assert response.json()["error"]["category"] == "timeout"


@pytest.mark.parametrize("category,status", [("connection", 503), ("execution", 500)])
def test_workflow_total_failure_is_not_success(api, monkeypatch, category, status):
    _, client = api

    def failed(question, request_id, **_):
        result = workflow(question, request_id)
        result.sql_rows = []
        result.errors = [{"agent": "sql", "category": category, "message": "Component failed."}]
        return result

    monkeypatch.setattr(business_service, "run_workflow", failed)
    assert client.post("/api/v1/query", json={"question": "Orders?"}).status_code == status


def test_missing_provider_configuration_is_503_not_raw_value_error():
    def missing():
        raise ValueError("secret configuration value")

    with pytest.raises(ServiceError) as failure:
        _configuration(missing)
    assert failure.value.status_code == 503
    assert "secret" not in failure.value.message


def test_postgres_readiness_probe_uses_readonly_bounded_connection(monkeypatch):
    calls = []
    statements = []

    class Cursor:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def execute(self, sql):
            statements.append(sql)

        def fetchone(self):
            return (1,)

    class Connection:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def cursor(self):
            return Cursor()

    def connect(**kwargs):
        calls.append(kwargs)
        return Connection()

    monkeypatch.setattr(readiness, "get_sql_settings", lambda: SimpleNamespace(
        database=SimpleNamespace(
            host="local", port=5432, name="olist", user="readonly", password="mock", sslmode="prefer",
        )
    ))
    monkeypatch.setattr(readiness.psycopg, "connect", connect)
    assert readiness.check_postgres(5)
    assert calls[0]["user"] == "readonly"
    assert calls[0]["connect_timeout"] == 5
    assert calls[0]["options"] == "-c default_transaction_read_only=on -c statement_timeout=5000"
    assert statements == ["SELECT 1"]


def test_pinecone_readiness_describes_only_existing_index_with_timeout(monkeypatch):
    calls = []

    class Client:
        def __init__(self, **kwargs):
            assert kwargs == {"timeout": 5}

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def get(self, url, **kwargs):
            calls.append((url, kwargs))
            return SimpleNamespace(
                raise_for_status=lambda: None,
                json=lambda: {"dimension": 384, "metric": "cosine", "status": {"ready": True}},
            )

    monkeypatch.setattr(readiness.httpx, "Client", Client)
    monkeypatch.setattr(readiness, "get_pinecone_settings", lambda: SimpleNamespace(
        api_key="mock-key", index_name="insightflow-rag-multilingual",
    ))
    assert readiness.check_pinecone(5)
    assert len(calls) == 1
    assert calls[0][0] == "https://api.pinecone.io/indexes/insightflow-rag-multilingual"
    assert calls[0][1]["headers"]["Api-Key"] == "mock-key"


def test_concurrency_overload_keeps_health_responsive(monkeypatch):
    monkeypatch.setattr(business_service, "_configuration", lambda *_: None)
    started, release = Event(), Event()

    def blocking(question, request_id, **kwargs):
        started.set()
        assert release.wait(10)
        return workflow(question, request_id)

    monkeypatch.setattr(business_service, "run_workflow", blocking)
    with TestClient(create_app(APISettings(concurrency_limit=1))) as client:
        with ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(client.post, "/api/v1/query", json={"question": "Orders?"})
            try:
                assert started.wait(5)
                assert client.get("/health").status_code == 200
                response = client.post("/api/v1/query", json={"question": "Orders?"})
                assert response.status_code == 429
                assert response.json()["error"]["category"] == "overload"
            finally:
                release.set()
            assert first.result(timeout=5).status_code == 200


@pytest.mark.parametrize("cancel", [False, True])
def test_timeout_or_cancellation_keeps_slot_and_does_not_retry(cancel):
    async def scenario():
        started, release = Event(), Event()
        calls = []
        executor = RequestExecutor(APISettings(concurrency_limit=1, request_timeout_seconds=1))

        def slow():
            calls.append(True)
            started.set()
            assert release.wait(5)
            return "done"

        try:
            task = asyncio.create_task(executor.execute(slow))
            assert await asyncio.to_thread(started.wait, 2)
            if cancel:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                with pytest.raises(ServiceError) as timed_out:
                    await task
                assert timed_out.value.status_code == 504
            with pytest.raises(ServiceError) as overloaded:
                await executor.execute(lambda: "not run")
            assert overloaded.value.status_code == 429
            assert calls == [True]
        finally:
            release.set()
            executor.close()

    asyncio.run(scenario())
