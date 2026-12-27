"""Offline HTTP, display, session and real Streamlit-script regression tests."""

from copy import deepcopy
from contextlib import contextmanager
from datetime import date
from decimal import Decimal
import json
from pathlib import Path
from uuid import UUID, uuid4

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from frontend.api_client import APIClient, APIClientError
from frontend.charts import DisplayDataError, csv_bytes, make_chart, numeric, prepare_chart, result_table
from frontend.components import report_markdown
from frontend.components import _column_label, _table_formatters
from frontend.config import UISettings, get_ui_settings
from frontend.contracts import RAGResult, SQLResult, Workflow
from frontend.execution_flow import execution_flow


REQUEST_ID = str(uuid4())
SOURCE = {
    "id": "review1", "text": "<script>not HTML</script> Entrega atrasada.",
    "metadata": {"order_id": "1"}, "score": 0.72,
    "citation_id": "S1", "citation": "review:1",
}
REPORT = {
    "title": "Retail evidence", "executive_summary": "Revenue and sample feedback [S1]",
    "key_metrics": {"revenue": "123.45"},
    "major_findings": {"quantitative": ["Item revenue: 123.45"], "qualitative": ["Delivery delays [S1]"]},
    "supporting_evidence": {"rag_sources": [SOURCE]}, "recommendations": ["Review delivery evidence"],
    "limitations": ["Bounded sample, not population statistics"],
}


def sql_payload(**changes):
    return {
        "request_id": REQUEST_ID, "question": "Retail question", "generated_sql": "SELECT price FROM public.olist_order_items_dataset",
        "columns": ["category", "revenue"], "rows": [["health_beauty", "123.45"]],
        "row_limit": 100, "attempts": 1, "error": None, "error_category": None, **changes,
    }


def rag_payload(**changes):
    return {
        "request_id": REQUEST_ID, "question": "Delivery question", "answer": "Delivery delays [S1]",
        "sources": [deepcopy(SOURCE)], "citations": [{"citation_id": "S1", "citation": "review:1"}],
        "insufficient_evidence": False, **changes,
    }


def workflow_payload(**changes):
    return {
        "request_id": REQUEST_ID, "question": "Retail question", "route": "hybrid",
        "plan": {
            "route": "hybrid", "sql_task": "Quantitative question", "rag_task": "Qualitative question",
            "analytics": True, "report": True, "metric": "rankings",
        },
        "final_answer": "Item revenue and separate sample feedback [S1]",
        "agents_executed": ["sql", "rag", "analytics", "report"],
        "sql": "SELECT price FROM public.olist_order_items_dataset",
        "sql_columns": ["category", "revenue"], "sql_rows": [["health_beauty", "123.45"]],
        "sql_row_limit": 100,
        "rag_sources": [deepcopy(SOURCE)], "citations": [{"citation_id": "S1", "citation": "review:1"}],
        "metrics": {"revenue": "123.45"}, "report": deepcopy(REPORT),
        "activity_log": [
            {"timestamp": "2026-01-01", "agent": "supervisor", "action": "plan",
             "description": "Plan selected", "success": True},
            {"timestamp": "2026-01-01", "agent": "sql", "action": "query",
             "description": "Read-only query", "success": True},
            {"timestamp": "2026-01-01", "agent": "rag", "action": "retrieve",
             "description": "Retrieved feedback", "success": True},
            {"timestamp": "2026-01-01", "agent": "join", "action": "synchronize",
             "description": "Branches synchronized", "success": True},
            {"timestamp": "2026-01-01", "agent": "analytics", "action": "calculate",
             "description": "Calculated metrics", "success": True},
            {"timestamp": "2026-01-01", "agent": "report", "action": "assemble",
             "description": "Report assembled", "success": True},
            {"timestamp": "2026-01-01", "agent": "finalize", "action": "summarize",
             "description": "Answer finalized", "success": True},
        ],
        "errors": [], "partial_success": False, "pending_tasks": [], "step_count": 7, **changes,
    }


@pytest.fixture
def http_ui():
    calls = []

    def handler(request):
        calls.append(request)
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok", "service": "insightflow-api"})
        if request.url.path == "/ready":
            return httpx.Response(200, json={"status": "ready", "checks": {
                "configuration": True, "postgresql": True, "pinecone": True, "embedding_model": True,
            }})
        mode = request.url.path.rsplit("/", 1)[-1]
        payload = {"sql": sql_payload, "rag": rag_payload, "query": workflow_payload}[mode]()
        payload["question"] = json.loads(request.content)["question"]
        return httpx.Response(200, json=payload)

    client = APIClient(UISettings(), httpx.MockTransport(handler))
    yield client, calls
    client.close()


@pytest.mark.parametrize("mode,model", [("query", Workflow), ("sql", SQLResult), ("rag", RAGResult)])
def test_http_contract_formatting_and_unknown_fields(mode, model):
    calls = []
    payload = {"query": workflow_payload, "sql": sql_payload, "rag": rag_payload}[mode]()
    payload["future_field"] = "ignored"

    def handler(request):
        calls.append(request)
        return httpx.Response(200, json=payload)

    client = APIClient(UISettings(api_key="test-key"), httpx.MockTransport(handler))
    try:
        reply = client.ask(mode, "A retail question?")
        assert isinstance(reply.result, model)
        assert reply.elapsed_seconds >= 0
        assert len(calls) == 1
        request = calls[0]
        assert request.url == f"http://127.0.0.1:8000/api/v1/{mode}"
        assert request.headers["X-API-Key"] == "test-key"
        UUID(request.headers["X-Request-ID"])
        assert json.loads(request.content) == {"question": "A retail question?"}
        assert "test-key" not in repr(client.settings)
        assert request.extensions["timeout"]["read"] == 135
    finally:
        client.close()


def test_health_ready_and_no_default_key(http_ui):
    client, calls = http_ui
    assert client.status().ready
    assert [request.url.path for request in calls] == ["/health", "/ready"]
    assert all("X-API-Key" not in request.headers for request in calls)


def test_memory_http_client_lifecycle_and_query_continuation():
    conversation_id = str(uuid4())
    now = "2026-01-01T00:00:00Z"
    summary = {
        "conversation_id": conversation_id, "created_at": now, "updated_at": now,
        "expires_at": "2026-01-31T00:00:00Z", "turn_count": 1,
    }
    turn = {
        "request_id": REQUEST_ID, "question": "Which states?",
        "answer": "SP and RJ.", "route": "sql", "citations": [],
        "evidence": {"sql_row_count": 2}, "created_at": now,
    }
    calls = []

    def handler(request):
        calls.append(request)
        if request.method == "POST" and request.url.path == "/api/v1/conversations":
            return httpx.Response(200, json=summary)
        if request.method == "GET" and request.url.path == "/api/v1/conversations":
            return httpx.Response(200, json={"conversations": [summary]})
        if request.method == "GET" and request.url.path == f"/api/v1/conversations/{conversation_id}":
            return httpx.Response(200, json={**summary, "turns": [turn]})
        if request.method == "DELETE" and request.url.path == f"/api/v1/conversations/{conversation_id}":
            return httpx.Response(200, json={"deleted": True})
        if request.method == "POST" and request.url.path == "/api/v1/query":
            body = json.loads(request.content)
            assert body == {
                "question": "Which has higher AOV?", "conversation_id": conversation_id,
            }
            return httpx.Response(
                200, json=workflow_payload(question=body["question"], conversation_id=conversation_id),
            )
        raise AssertionError(f"Unexpected memory API request: {request.method} {request.url.path}")

    client = APIClient(UISettings(), httpx.MockTransport(handler))
    try:
        assert client.create_conversation().conversation_id == conversation_id
        assert client.list_conversations().conversations[0].turn_count == 1
        assert client.get_conversation(conversation_id).turns[0].question == "Which states?"
        reply = client.ask("query", "Which has higher AOV?", conversation_id=conversation_id)
        assert reply.result.conversation_id == conversation_id
        assert client.delete_conversation(conversation_id).deleted
        assert [request.method for request in calls] == ["POST", "GET", "GET", "POST", "DELETE"]
    finally:
        client.close()


@pytest.mark.parametrize("status", [400, 401, 403, 422, 429, 500, 503, 504, 302])
def test_error_statuses_sanitized_without_post_retries(status):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(status, headers={"X-Request-ID": REQUEST_ID, "Location": "https://evil.example"},
                              json={"error": {"message": "private provider credentials"}})

    client = APIClient(UISettings(api_key="test-key"), httpx.MockTransport(handler))
    try:
        with pytest.raises(APIClientError) as error:
            client.ask("query", "Retail?")
        assert error.value.category == f"http_{status}"
        assert error.value.request_id == REQUEST_ID
        assert "private" not in str(error.value) and "test-key" not in str(error.value)
        assert len(calls) == 1
        if status == 504:
            assert "still be running" in str(error.value)
    finally:
        client.close()


def test_503_uses_safe_backend_detail_but_rejects_sensitive_details():
    details = iter([
        "A required business service is unavailable.",
        "api_key=private-value",
    ])

    def handler(_):
        return httpx.Response(503, json={"error": {
            "category": "dependency", "message": next(details),
        }})

    client = APIClient(UISettings(), httpx.MockTransport(handler))
    try:
        with pytest.raises(APIClientError, match="Request failed \\(503\\): A required business service"):
            client.ask("query", "Question?", conversation_id=str(uuid4()))
        with pytest.raises(APIClientError) as exc:
            client.ask("query", "Question?", conversation_id=str(uuid4()))
        assert "private-value" not in str(exc.value)
        assert "api_key" not in str(exc.value)
    finally:
        client.close()


@pytest.mark.parametrize("exception", [httpx.ConnectError, httpx.ReadTimeout])
def test_network_failures_bounded_get_retries_and_no_post_retry(exception):
    calls = []

    def handler(request):
        calls.append(request)
        raise exception("private network details", request=request)

    client = APIClient(UISettings(), httpx.MockTransport(handler))
    try:
        assert not client.status().ready
        assert len(calls) == 2
        with pytest.raises(APIClientError) as error:
            client.ask("rag", "Delivery?")
        assert len(calls) == 3 and "private" not in str(error.value)
    finally:
        client.close()


def test_readiness_503_disables_work():
    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok", "service": "insightflow-api"})
        return httpx.Response(503, json={"status": "unavailable", "checks": {"embedding_model": False}})

    client = APIClient(UISettings(), httpx.MockTransport(handler))
    try:
        status = client.status()
        assert not status.ready and status.checks == {"embedding_model": False}
        assert "starting" in status.message
    finally:
        client.close()


def test_readiness_503_error_contract_is_actionable():
    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok", "service": "insightflow-api"})
        return httpx.Response(503, json={"error": {"category": "dependency", "message": "private"}})

    client = APIClient(UISettings(), httpx.MockTransport(handler))
    try:
        status = client.status()
        assert not status.ready and "dependency" in status.message and "private" not in status.message
    finally:
        client.close()


@pytest.mark.parametrize("payload", [
    {}, sql_payload(rows=[["extra", 1, 2]]), sql_payload(columns=["x", "x"], rows=[[1, 2]]),
    sql_payload(rows=[[{"nested": "invalid"}, 1]]), sql_payload(attempts="1"),
])
def test_malformed_sql_response_not_rendered(payload):
    client = APIClient(UISettings(), httpx.MockTransport(lambda _: httpx.Response(200, json=payload)))
    try:
        with pytest.raises(APIClientError, match="unexpected response"):
            client.ask("sql", "Retail?")
    finally:
        client.close()


@pytest.mark.parametrize("mode,payload", [
    ("query", workflow_payload(report={"title": "missing fields"})),
    ("query", workflow_payload(sql_rows=[[1]])),
    ("rag", rag_payload(sources=[{"id": "missing fields"}])),
    ("rag", rag_payload(insufficient_evidence="false")),
    ("rag", rag_payload(sources=[{**SOURCE, "score": float("inf")}])),
])
def test_malformed_nested_wire_contracts(mode, payload):
    from pydantic import ValidationError

    model = {"query": Workflow, "rag": RAGResult}[mode]
    with pytest.raises(ValidationError):
        model.model_validate(payload)


def test_invalid_json_is_sanitized():
    client = APIClient(UISettings(), httpx.MockTransport(lambda _: httpx.Response(200, text="not json")))
    try:
        with pytest.raises(APIClientError, match="unexpected response"):
            client.ask("rag", "Delivery?")
    finally:
        client.close()


@pytest.mark.parametrize("question", ["", "  ", "x" * 4001, None, 12])
def test_input_validation_never_posts(http_ui, question):
    client, calls = http_ui
    with pytest.raises(APIClientError):
        client.ask("sql", question)
    assert calls == []


@pytest.mark.parametrize("url", [
    "file:///private", "http://remote.example", "https://user:secret@host",
    "https://host/path", "https://host?key=secret", "https://host#fragment", "http://localhost:bad",
])
def test_config_rejects_unsafe_origins(url):
    with pytest.raises(ValueError):
        UISettings(backend_url=url)


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf")])
def test_config_rejects_invalid_timeouts(value):
    with pytest.raises(ValueError):
        UISettings(read_timeout=value)


def test_environment_config(monkeypatch):
    monkeypatch.setattr("frontend.config.load_dotenv", lambda *_: None)
    monkeypatch.setenv("UI_BACKEND_URL", "https://example.test/")
    monkeypatch.setenv("UI_CONNECT_TIMEOUT_SECONDS", "4")
    monkeypatch.setenv("UI_READ_TIMEOUT_SECONDS", "130")
    monkeypatch.setenv("INSIGHTFLOW_API_KEY", "private-key")
    settings = get_ui_settings()
    assert settings.backend_url == "https://example.test"
    assert settings.connect_timeout == 4
    assert "private-key" not in repr(settings)


def test_tables_keep_precision_empty_results_and_safe_csv():
    rows = [["=HYPERLINK(\"evil\")", "123456789.123456789"], ["\tformula", None]]
    table = result_table(["category", "revenue"], rows)
    assert table.iloc[0, 1] == "123456789.123456789"
    exported = csv_bytes(["category", "revenue"], rows).decode("utf-8-sig")
    assert "'=HYPERLINK" in exported and "'\tformula" in exported
    assert "123456789.123456789" in exported
    assert result_table(["category", "revenue"], []).empty


@pytest.mark.parametrize("value", [None, True, "not numeric", "NaN", "Infinity"])
def test_invalid_numbers(value):
    with pytest.raises(DisplayDataError):
        numeric(value)


@pytest.mark.parametrize("columns,rows", [
    (["unknown"], [[1]]), (["category", "revenue"], []),
    (["category", "revenue"], [[None, 1]]),
    (["category", "revenue"], [["same", 1], ["same", 2]]),
    (["category", "revenue"], [["label", "1e999"]]),
    (["month", "revenue"], [["bad date", 1]]),
    (["month", "revenue"], [["2026-13-01", 1]]),
    (["category", "revenue"], [["label"]]),
])
def test_chart_fallback(columns, rows):
    with pytest.raises(DisplayDataError):
        prepare_chart(columns, rows)


def test_chart_date_sorting_units_no_fabricated_months():
    data = prepare_chart(["month", "revenue"], [["2018-03-01", "20.25"], ["2018-01", "10.00"]])
    assert list(data.frame["month"]) == ["2018-01", "2018-03-01"]
    assert len(data.frame) == 2 and "BRL" in data.unit
    assert "Item" not in data.unit
    assert make_chart(data).data[0].type == "bar"
    trend = prepare_chart(["month", "revenue"], [["2018-02", "20.25"], ["2018-01", "10.00"]])
    assert trend.kind == "line" and make_chart(trend).data[0].type == "scatter"
    payments = prepare_chart(["payment_type", "payment_value"], [["credit_card", "12.34"]])
    assert payments.unit == "Payment value (BRL)"


def test_table_headings_and_formatters_preserve_source_precision():
    assert _column_label("product_category_name_english") == "Category"
    assert _column_label("order_count") == "Orders"
    formatters = _table_formatters(["revenue", "growth_pct", "order_count", "purchase_date"])
    assert formatters["revenue"]("1234567.123456") == "R$ 1,234,567.123456"
    assert formatters["growth_pct"]("12.3456") == "12.3456%"
    assert formatters["order_count"]("12000") == "12,000"
    assert formatters["purchase_date"](date(2026, 10, 16)) == "2026-10-16"


def test_markdown_preserves_evidence_citations_and_partial_disclosure():
    workflow = Workflow.model_validate(workflow_payload(
        partial_success=True, errors=[{"agent": "sql", "category": "query", "message": "Unavailable"}],
    ))
    text = report_markdown(workflow.report, workflow)
    for expected in ("Quantitative findings", "Qualitative observations", "review:1", "S1",
                     "Bounded sample", "Partial success: True", "Unavailable"):
        assert expected in text


def test_authoritative_backend_schema_compatibility():
    from backend.api.models import SQLAPIResponse, RAGAPIResponse, QueryResponse

    sql = SQLAPIResponse.model_validate(sql_payload(columns=["date", "revenue"],
                                                   rows=[(date(2018, 1, 1), Decimal("123.45"))]))
    result = SQLResult.model_validate_json(sql.model_dump_json())
    assert result.rows == [["2018-01-01", "123.45"]]
    assert RAGResult.model_validate_json(RAGAPIResponse.model_validate(rag_payload()).model_dump_json())
    assert Workflow.model_validate_json(QueryResponse.model_validate(workflow_payload()).model_dump_json())


def test_http_client_to_real_fastapi_routes(monkeypatch):
    from fastapi.testclient import TestClient
    from backend.config import APISettings
    from backend.api.main import create_app
    from backend.api.models import SQLAPIResponse, RAGAPIResponse, QueryResponse, ReadyResponse

    class Service:
        def sql(self, body, request_id):
            return SQLAPIResponse.model_validate(sql_payload(question=body.question, request_id=request_id))

        def rag(self, body, request_id):
            return RAGAPIResponse.model_validate(rag_payload(question=body.question, request_id=request_id))

        def query(self, body, request_id, **_):
            return QueryResponse.model_validate(workflow_payload(question=body.question, request_id=request_id))

    monkeypatch.setattr("backend.api.main.initialize_embeddings", lambda: None)
    monkeypatch.setattr("backend.api.main.check_readiness", lambda _: ReadyResponse(
        status="ready", checks={"configuration": True, "postgresql": True, "pinecone": True},
    ))
    application = create_app(APISettings())
    with TestClient(application) as backend:
        application.state.service = Service()

        def handler(request):
            response = backend.request(request.method, request.url.path, content=request.content,
                                       headers=dict(request.headers))
            return httpx.Response(response.status_code, headers=response.headers, content=response.content)

        client = APIClient(UISettings(), httpx.MockTransport(handler))
        try:
            assert client.status().ready
            assert client.ask("sql", "States?").result.rows
            assert client.ask("rag", "Delivery?").result.citations
            assert client.ask("query", "Report?").result.report
        finally:
            client.close()


APP = Path(__file__).resolve().parents[1] / "frontend" / "streamlit_app.py"


@pytest.fixture
def chatbot(monkeypatch):
    conversations = {}
    calls = []
    flags = {"fail_query": False, "fail_history": set(), "workflow_overrides": {}}

    def handler(request):
        calls.append(request)
        path = request.url.path
        if request.method == "GET" and path == "/api/v1/conversations":
            rows = [item["summary"] for item in conversations.values()]
            return httpx.Response(200, json={"conversations": rows})
        if request.method == "POST" and path == "/api/v1/conversations":
            conversation_id = str(uuid4())
            summary = {
                "conversation_id": conversation_id,
                "created_at": "2026-01-01T00:00:00Z",
                "updated_at": f"2026-01-01T00:00:{len(conversations):02d}Z",
                "expires_at": "2026-01-31T00:00:00Z", "turn_count": 0,
            }
            conversations[conversation_id] = {"summary": summary, "turns": []}
            return httpx.Response(200, json=summary)
        if request.method == "GET" and path.startswith("/api/v1/conversations/"):
            conversation_id = path.rsplit("/", 1)[-1]
            if conversation_id in flags["fail_history"]:
                return httpx.Response(503, json={"error": {
                    "category": "dependency", "message": "Conversation memory is unavailable.",
                }})
            saved = conversations[conversation_id]
            return httpx.Response(200, json={
                **saved["summary"], "turns": saved["turns"],
            })
        if request.method == "POST" and path == "/api/v1/query":
            body = json.loads(request.content)
            assert set(body) == {"question", "conversation_id"}
            if flags["fail_query"]:
                return httpx.Response(503, json={"error": {
                    "category": "dependency",
                    "message": "A required business service is unavailable.",
                }})
            conversation_id = body["conversation_id"]
            saved = conversations[conversation_id]
            answer = f"Answer to: {body['question']}"
            request_id = str(uuid4())
            workflow = workflow_payload(
                request_id=request_id, question=body["question"],
                final_answer=answer, conversation_id=conversation_id,
            )
            workflow.update(flags["workflow_overrides"])
            saved["turns"].append({
                "request_id": request_id, "question": body["question"],
                "answer": answer, "route": workflow["route"],
                "citations": workflow["citations"],
                "evidence": {
                    "sql_columns": workflow["sql_columns"],
                    "sql_rows": workflow["sql_rows"],
                    "sql_row_count": len(workflow["sql_rows"]),
                    "metrics": workflow["metrics"],
                    "report": workflow["report"],
                },
                "created_at": "2026-01-01T00:00:00Z",
            })
            saved["summary"]["turn_count"] = len(saved["turns"])
            saved["summary"]["updated_at"] = f"2026-01-02T00:00:{len(saved['turns']):02d}Z"
            return httpx.Response(200, json=workflow)
        raise AssertionError(f"Unexpected request: {request.method} {path}")

    client = APIClient(UISettings(), httpx.MockTransport(handler))
    monkeypatch.setattr("frontend.api_client.APIClient", lambda *_: client)
    app = AppTest.from_file(str(APP), default_timeout=15)
    yield app, conversations, calls, flags
    client.close()


def click_button(app, label):
    return next(item for item in app.button if item.label == label)


def send_chat(app, question):
    app.chat_input[0].set_value(question).run()
    assert not app.exception


def test_single_page_chatbot_has_only_conversation_controls(chatbot):
    app, _, calls, _ = chatbot
    app.run()
    assert not app.exception
    assert app.title[0].value == "InsightFlow AI"
    assert app.chat_input
    assert not app.radio and not app.tabs and not app.text_area
    assert [request.url.path for request in calls] == ["/api/v1/conversations"]
    assert any(item.label == "New Chat" for item in app.sidebar.button)
    assert any("Conversation History" in item.value for item in app.markdown)


def test_hybrid_report_renders_structured_results_and_sources(chatbot):
    app, _, _, flags = chatbot
    flags["workflow_overrides"] = {
        "route": "hybrid",
        "sql_columns": ["category", "revenue"],
        "sql_rows": [["health_beauty", "1258681.34"], ["watches_gifts", "1205005.68"]],
        "metrics": {"rankings": {"ranked_by": "revenue", "ranking": [
            {"rank": 1, "label": "health_beauty", "value": "1258681.34"},
        ]}},
        "report": {
            **REPORT,
            "executive_summary": "Revenue leaders are listed below. Customers mention delivery delays [S1].",
            "major_findings": {
                "quantitative": ["Revenue leaders are listed below."],
                "qualitative": ["Customers mention delivery delays [S1]."],
            },
        },
    }
    app.run()
    click_button(app, "New Chat").click().run()
    send_chat(app, "Compare revenue and feedback.")

    assert not app.exception
    markdown = "\n".join(element.value for element in app.markdown)
    assert "Revenue leaders" in markdown
    assert "Quantitative results" in markdown
    assert "Customer feedback" in markdown
    assert "Recommendations" in markdown and "Limitations" in markdown
    assert len(app.dataframe) >= 1
    assert len(app.metric) >= 1
    assert len(app.get("plotly_chart")) >= 2
    assert sum("Customers mention delivery delays" in text for text in markdown.splitlines()) == 1
    assert not any("source_id" in text or "SELECT " in text for text in markdown.splitlines())
    assert any("Agent execution flow" in item.label for item in app.expander)
    assert any("Execution details" in item.label for item in app.expander)


def test_rag_response_is_readable_and_source_details_are_expandable(chatbot):
    app, _, _, flags = chatbot
    flags["workflow_overrides"] = {
        "route": "rag",
        "plan": {
            "route": "rag", "sql_task": None, "rag_task": "Review delivery feedback",
            "analytics": False, "report": False, "metric": "summary",
        },
        "final_answer": "Customers mention delayed deliveries and limited tracking [S1].",
        "agents_executed": ["rag"],
        "sql_columns": [], "sql_rows": [], "metrics": {}, "report": None,
        "rag_sources": [SOURCE],
        "citations": [{"citation_id": "S1", "citation": "review:1"}],
        "activity_log": [
            {"timestamp": "2026-01-01", "agent": "supervisor", "action": "plan",
             "description": "Plan selected", "success": True},
            {"timestamp": "2026-01-01", "agent": "rag", "action": "retrieve",
             "description": "Retrieved feedback", "success": True},
            {"timestamp": "2026-01-01", "agent": "finalize", "action": "summarize",
             "description": "Answer finalized", "success": True},
        ],
    }
    app.run()
    click_button(app, "New Chat").click().run()
    send_chat(app, "Summarize delivery feedback.")
    markdown = "\n".join(element.value for element in app.markdown)
    assert "delayed deliveries and limited tracking" in markdown
    assert any("Sources (1)" in item.label for item in app.expander)
    assert any("Entrega atrasada" in element.value for element in app.get("text"))
    assert not any("source_id" in element.value for element in app.get("text"))


def test_structured_hybrid_history_restores_its_own_table_and_report(chatbot):
    app, conversations, _, flags = chatbot
    flags["workflow_overrides"] = {
        "route": "hybrid",
        "sql_columns": ["category", "revenue"],
        "sql_rows": [["health_beauty", "1258681.34"]],
    }
    app.run()
    click_button(app, "New Chat").click().run()
    conversation_id = app.session_state["active_conversation_id"]
    send_chat(app, "Compare quantitative and qualitative evidence.")

    restored = AppTest.from_file(str(APP), default_timeout=15)
    restored.run()
    next(item for item in restored.sidebar.button if item.help == conversation_id).click().run()
    assert not restored.exception
    assert len(restored.dataframe) >= 1
    assert any("Retail evidence" in element.value for element in restored.subheader)
    assert conversations[conversation_id]["turns"][0]["evidence"]["sql_rows"] == [
        ["health_beauty", "1258681.34"]
    ]


def test_partial_workflow_keeps_available_answer_and_never_fabricates_table(chatbot):
    app, _, _, flags = chatbot
    flags["workflow_overrides"] = {
        "partial_success": True,
        "errors": [{"agent": "sql", "category": "validation", "message": "SQL validation failed."}],
        "sql_columns": [], "sql_rows": [], "report": None, "rag_sources": [],
        "citations": [],
    }
    app.run()
    click_button(app, "New Chat").click().run()
    send_chat(app, "Compare revenue and delivery feedback.")
    assert any("PARTIAL ANSWER" in element.value for element in app.warning)
    assert any("Execution details" in item.label for item in app.expander)
    assert not app.dataframe
    assert len(app.get("plotly_chart")) == 1


def test_sql_privacy_suppression_is_explained_without_rendering_rows(chatbot):
    app, _, _, flags = chatbot
    flags["workflow_overrides"] = {
        "route": "sql",
        "partial_success": False,
        "final_answer": (
            "I can’t provide individual-level customer or identifying data. "
            "I can help with privacy-preserving aggregate results instead."
        ),
        "errors": [{"agent": "sql", "category": "privacy", "message": "Policy refusal."}],
        "plan": {"route": "sql", "sql_task": "Aggregate only"},
        "agents_executed": [],
        "sql_columns": [], "sql_rows": [], "report": None, "rag_sources": [],
        "citations": [], "activity_log": [],
    }
    app.run()
    click_button(app, "New Chat").click().run()
    send_chat(app, "Show customer details.")
    assert any("individual-level customer" in element.value for element in app.markdown)
    assert any("Execution details" in item.label for item in app.expander)
    assert not app.dataframe
    assert not app.get("plotly_chart")


def test_sql_scalar_kpi_ranking_table_and_time_series_charts(tmp_path):
    script = (
        "import streamlit as st\n"
        "from frontend.components import render_sql, render_chart\n"
        "render_sql(['revenue'], [['12345.67']])\n"
        "render_sql(['category', 'revenue'], "
        "[['health_beauty', '125.00'], ['sports_leisure', '100.00']])\n"
        "render_chart(['category', 'revenue'], "
        "[['health_beauty', '125.00'], ['sports_leisure', '100.00']], key='ranking')\n"
        "render_chart(['month', 'revenue'], "
        "[['2018-01', '100.00'], ['2018-02', '125.00']], key='trend')\n"
    )
    path = tmp_path / "structured_sql_render_test.py"
    path.write_text(script, encoding="utf-8")
    app = AppTest.from_file(str(path)).run()
    assert not app.exception
    assert len(app.metric) == 1
    assert len(app.dataframe) == 1
    assert len(app.get("plotly_chart")) == 2


def test_empty_sql_result_and_suppressed_result_are_clear(tmp_path):
    script = (
        "import streamlit as st\n"
        "from frontend.components import render_assistant_message\n"
        "with st.chat_message('assistant'):\n"
        "    render_assistant_message({'content':'No data.', 'evidence':"
        "{'sql_columns':['category','revenue'], 'sql_rows':[]}})\n"
    )
    path = tmp_path / "empty_result_test.py"
    path.write_text(script, encoding="utf-8")
    app = AppTest.from_file(str(path), default_timeout=15).run()
    assert any("without matching rows" in item.value for item in app.info)


def test_execution_flow_uses_structured_route_and_branch_metadata():
    result = Workflow.model_validate(workflow_payload())
    rendered = execution_flow(result)
    assert rendered is not None
    figure, skipped = rendered
    labels = figure.data[0].text
    assert any("SQL<br>Executed" in label for label in labels)
    assert any("RAG<br>Executed" in label for label in labels)
    assert any("Analytics<br>Executed" in label for label in labels)
    assert any("Report<br>Executed" in label for label in labels)
    assert skipped == []
    assert len(figure.layout.annotations) == 7

    failed_result = Workflow.model_validate(workflow_payload(
        errors=[{"agent": "rag", "category": "retrieval", "message": "Retrieval failed"}],
        activity_log=[
            *workflow_payload()["activity_log"][:-5],
            {"timestamp": "2026-01-01", "agent": "rag", "action": "retrieve",
             "description": "Retrieve", "success": False},
            {"timestamp": "2026-01-01", "agent": "join", "action": "synchronize",
             "description": "Join", "success": True},
            {"timestamp": "2026-01-01", "agent": "analytics", "action": "calculate",
             "description": "Calculate", "success": True},
            {"timestamp": "2026-01-01", "agent": "report", "action": "assemble",
             "description": "Report", "success": True},
            {"timestamp": "2026-01-01", "agent": "finalize", "action": "summarize",
             "description": "Finalize", "success": False},
        ],
    ))
    failed_flow = execution_flow(failed_result)
    assert failed_flow is not None
    assert any("RAG<br>Failed" in label for label in failed_flow[0].data[0].text)


def test_execution_flow_requires_traceable_nonunsupported_workflow():
    no_trace = Workflow.model_validate(workflow_payload(plan={}, activity_log=[]))
    unsupported = Workflow.model_validate(workflow_payload(
        route="unsupported", plan={"route": "unsupported"}, activity_log=[],
    ))
    clarification = Workflow.model_validate(workflow_payload(
        route="clarification",
        plan={"route": "clarification", "clarification_question": "Which measure?"},
        activity_log=[],
    ))
    refusal = Workflow.model_validate(workflow_payload(
        route="refusal", plan={"route": "refusal", "refusal_kind": "read_only"},
        activity_log=[],
    ))
    assert execution_flow(no_trace) is None
    assert execution_flow(unsupported) is None
    assert execution_flow(clarification) is None
    assert execution_flow(refusal) is None


def test_chat_waits_for_complete_json_response_with_loading_indicator(chatbot, monkeypatch):
    app, _, calls, _ = chatbot
    events = []
    ask = APIClient.ask

    @contextmanager
    def spinner(text, **kwargs):
        assert text == "InsightFlow is working…"
        events.append("loading")
        yield
        events.append("finished")

    def complete_query(client, *args, **kwargs):
        assert events == ["loading"]
        reply = ask(client, *args, **kwargs)
        events.append("validated")
        return reply

    monkeypatch.setattr("streamlit.spinner", spinner)
    monkeypatch.setattr(APIClient, "ask", complete_query)
    app.run()
    send_chat(app, "Show monthly revenue")
    assert events == ["loading", "validated", "finished"]
    assert len(app.chat_message) == 2
    assert app.session_state["messages"][-1]["content"] == "Answer to: Show monthly revenue"
    queries = [request for request in calls if request.method == "POST"
               and request.url.path == "/api/v1/query"]
    assert len(queries) == 1


def test_new_chat_followups_and_streamlit_reruns_do_not_duplicate(chatbot):
    app, conversations, calls, _ = chatbot
    app.run()
    click_button(app, "New Chat").click().run()
    conversation_id = app.session_state["active_conversation_id"]
    assert conversation_id in conversations
    assert app.session_state["messages"] == []

    send_chat(app, "Which states have the most customers?")
    send_chat(app, "Which of those has the highest order value?")
    queries = [request for request in calls if request.url.path == "/api/v1/query"]
    assert len(queries) == 2
    assert all(json.loads(request.content)["conversation_id"] == conversation_id for request in queries)
    assert [turn["question"] for turn in conversations[conversation_id]["turns"]] == [
        "Which states have the most customers?",
        "Which of those has the highest order value?",
    ]
    assert len(app.session_state["messages"]) == 4
    assert len(app.chat_message) == 4
    assistants = [message for message in app.session_state["messages"]
                  if message["role"] == "assistant"]
    assert len(assistants) == 2
    assert all("execution" in message for message in assistants)
    assert len(app.get("plotly_chart")) == 4
    post_count = len(queries)
    app.run()
    assert len([request for request in calls if request.url.path == "/api/v1/query"]) == post_count


def test_first_message_without_active_chat_creates_backend_conversation(chatbot):
    app, conversations, calls, _ = chatbot
    app.run()
    assert "active_conversation_id" not in app.session_state
    send_chat(app, "Start directly from the chat input")
    conversation_id = app.session_state["active_conversation_id"]
    assert conversation_id in conversations
    paths = [request.url.path for request in calls]
    assert paths.index("/api/v1/conversations") < paths.index("/api/v1/query")
    request = next(request for request in calls if request.url.path == "/api/v1/query")
    assert json.loads(request.content) == {
        "question": "Start directly from the chat input",
        "conversation_id": conversation_id,
    }


def test_selecting_conversations_loads_backend_history_without_leaking(chatbot):
    app, conversations, calls, _ = chatbot
    app.run()
    click_button(app, "New Chat").click().run()
    first_id = app.session_state["active_conversation_id"]
    send_chat(app, "First conversation question")
    click_button(app, "New Chat").click().run()
    second_id = app.session_state["active_conversation_id"]
    send_chat(app, "Second conversation question")
    assert first_id != second_id

    app.run()
    old_button = next(
        item for item in app.sidebar.button
        if item.help == first_id
    )
    old_button.click().run()
    assert app.session_state["active_conversation_id"] == first_id
    assert [item["content"] for item in app.session_state["messages"]] == [
        "First conversation question", "Answer to: First conversation question",
    ]
    assert all("execution" not in item for item in app.session_state["messages"])
    assert len(app.get("plotly_chart")) == 1
    assert "Second conversation question" not in repr(app.session_state["messages"])
    assert any(
        request.method == "GET" and request.url.path == f"/api/v1/conversations/{first_id}"
        for request in calls
    )
    assert conversations[first_id]["summary"]["turn_count"] == 1


def test_history_reload_after_new_streamlit_session_uses_backend(chatbot):
    app, conversations, calls, _ = chatbot
    app.run()
    click_button(app, "New Chat").click().run()
    conversation_id = app.session_state["active_conversation_id"]
    send_chat(app, "Persisted question")

    restarted = AppTest.from_file(str(APP), default_timeout=15).run()
    assert not restarted.exception
    assert "messages" not in restarted.session_state
    saved_button = next(item for item in restarted.sidebar.button if item.help == conversation_id)
    saved_button.click().run()
    assert [item["content"] for item in restarted.session_state["messages"]] == [
        "Persisted question", "Answer to: Persisted question",
    ]
    assert any(
        request.method == "GET" and request.url.path == f"/api/v1/conversations/{conversation_id}"
        for request in calls
    )
    assert conversation_id in conversations


def test_503_is_shown_safely_and_does_not_change_conversation(chatbot):
    app, conversations, calls, flags = chatbot
    app.run()
    click_button(app, "New Chat").click().run()
    conversation_id = app.session_state["active_conversation_id"]
    send_chat(app, "Successful first question")
    prior_messages = list(app.session_state["messages"])

    flags["fail_query"] = True
    send_chat(app, "Question that fails")
    assert app.session_state["active_conversation_id"] == conversation_id
    assert app.session_state["messages"] == prior_messages
    assert any("Request failed (503)" in item.value for item in app.error)
    assert any("A required business service is unavailable." in item.value for item in app.error)
    assert "Question that fails" not in repr(app.session_state["messages"])
    queries = [request for request in calls if request.url.path == "/api/v1/query"]
    assert all(json.loads(request.content)["conversation_id"] == conversation_id for request in queries)
    assert len(conversations[conversation_id]["turns"]) == 1


def test_failed_history_selection_clears_other_conversation_messages(chatbot):
    app, _, _, flags = chatbot
    app.run()
    click_button(app, "New Chat").click().run()
    first_id = app.session_state["active_conversation_id"]
    send_chat(app, "First conversation only")
    click_button(app, "New Chat").click().run()
    second_id = app.session_state["active_conversation_id"]
    send_chat(app, "Second conversation only")

    flags["fail_history"].add(first_id)
    app.run()
    next(item for item in app.sidebar.button if item.help == first_id).click().run()
    assert app.session_state["active_conversation_id"] == first_id
    assert app.session_state["messages"] == []
    assert any("Could not load this conversation" in item.value for item in app.sidebar.error)
    assert "Second conversation only" not in repr(app.session_state["messages"])
    assert second_id != first_id


def test_ui_has_no_backend_execution_imports():
    import ast

    for path in APP.parent.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            assert not any(name != "backend.presentation" and name.split(".")[0] in {
                "app", "backend", "psycopg", "pinecone", "sentence_transformers", "langgraph", "groq",
            } for name in names), path.name
    presentation = ast.parse(
        (APP.parent.parent / "backend" / "presentation.py").read_text(encoding="utf-8")
    )
    for node in ast.walk(presentation):
        if isinstance(node, ast.ImportFrom):
            assert node.module in {"decimal", "typing"}
        elif isinstance(node, ast.Import):
            assert all(alias.name == "re" for alias in node.names)
