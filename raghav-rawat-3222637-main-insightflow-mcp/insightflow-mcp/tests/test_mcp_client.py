"""Offline tests for LangGraph MCP client adapters and real stdio transport."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from pathlib import Path

from fastapi.testclient import TestClient
from mcp.types import CallToolResult, TextContent
import pytest

from backend.agents.graph import ExecutionPlan, run_workflow
from backend.agents.mcp_client import (
    MCPAgentClient,
    MCPClientError,
    MCPToolError,
    _parse_rag_response,
    _parse_sql_response,
)
from backend.agents.rag_agent import ABSTENTION, RAGResponse
from backend.agents.sql_agent import SQLResponse
from backend.agents.state import WorkflowResult
from backend.api.models import QuestionRequest
from backend.api.main import create_app
from backend.config import APISettings
from backend.services import business_service
from backend.services.business_service import BusinessService, ServiceError
from backend.services.sql_service import QueryResult
from backend.security.pii import redact_pii
from tests.test_mcp import query_response


ROOT = Path(__file__).resolve().parents[1]
FIXTURE_SERVER = ["-m", "tests.mcp_stdio_fixture"]


def call_result(body=None, *, is_error=False):
    return CallToolResult(
        content=[TextContent(type="text", text="fixture")],
        structuredContent=body,
        isError=is_error,
    )


def sql_body(question="Sales?"):
    return {
        "question": question,
        "generated_sql": "SELECT revenue",
        "columns": ["revenue", "count"],
        "rows": [["12.50", 3]],
        "row_limit": 100,
        "attempts": 1,
        "error": None,
        "error_category": None,
    }


def rag_body(question="Feedback?", *, insufficient=False):
    sources = [] if insufficient else [{
        "id": "review1",
        "citation_id": "S1",
        "citation": "review:1",
        "text": "Delivery was delayed.",
        "metadata": {},
    }]
    citations = [] if insufficient else [
        {"citation_id": "S1", "citation": "review:1"}
    ]
    return {
        "question": question,
        "answer": ABSTENTION if insufficient else "Delivery was delayed [S1].",
        "sources": sources,
        "citations": citations,
        "insufficient_evidence": insufficient,
    }


def workflow_result(question, request_id):
    response = query_response(question, request_id)
    return WorkflowResult(**response.model_dump(exclude={"citations", "conversation_id"}))


class StubMCPClient(MCPAgentClient):
    def __init__(self, *, barrier=None):
        super().__init__()
        self.barrier = barrier

    def _call_tool(self, name, question):
        if self.barrier is not None:
            self.barrier.wait(timeout=5)
        if name == "ask_safe_sql_question":
            return call_result(sql_body(question))
        if question == "no evidence":
            return call_result(rag_body(question, insufficient=True))
        return call_result(rag_body(question))


def test_sql_adapter_converts_rows_and_preserves_json_scalar_types():
    response = _parse_sql_response(call_result(sql_body()), "Sales?")

    assert response == SQLResponse(
        "Sales?",
        "SELECT revenue",
        QueryResult(["revenue", "count"], [("12.50", 3)], 100),
        None,
        None,
        1,
    )


def test_sql_adapter_accepts_server_redaction_of_question_pii():
    question = "Contact test@example.com about sales"
    response = _parse_sql_response(
        call_result(sql_body(redact_pii(question))),
        question,
    )

    assert response.question == redact_pii(question)


def test_rag_adapter_preserves_citations_and_insufficient_evidence():
    cited = _parse_rag_response(call_result(rag_body()), "Feedback?")
    abstained = _parse_rag_response(
        call_result(rag_body("no evidence", insufficient=True)), "no evidence"
    )

    assert cited.citations == [{"citation_id": "S1", "citation": "review:1"}]
    assert cited.sources[0]["text"] == "Delivery was delayed."
    assert abstained.answer == ABSTENTION
    assert abstained.citations == []
    assert abstained.sources == []


def test_mcp_tool_errors_are_not_converted_to_success_responses():
    failure = call_result(
        {"error": {"category": "dependency", "message": "sensitive provider details"}},
        is_error=True,
    )

    with pytest.raises(MCPToolError, match="dependency") as caught:
        _parse_sql_response(failure, "Sales?")
    assert "sensitive provider details" not in str(caught.value)


@pytest.mark.parametrize("result", [
    call_result(),
    call_result({"question": "Sales?", "generated_sql": "SELECT 1"}),
    call_result({
        **sql_body(),
        "rows": [["12.50"]],
    }),
])
def test_sql_adapter_rejects_missing_or_malformed_structured_payloads(result):
    with pytest.raises(MCPClientError):
        _parse_sql_response(result, "Sales?")


@pytest.mark.parametrize("body", [
    None,
    {**rag_body(), "citations": [{"citation_id": "S2", "citation": "review:other"}]},
    {**rag_body(), "insufficient_evidence": True},
])
def test_rag_adapter_rejects_missing_or_fabricated_evidence(body):
    with pytest.raises(MCPClientError):
        _parse_rag_response(call_result(body), "Feedback?")


def test_hybrid_langgraph_invokes_injected_mcp_runners_concurrently():
    barrier = Barrier(2)
    client = StubMCPClient(barrier=barrier)
    plan = ExecutionPlan(route="hybrid", sql_task="Sales?", rag_task="Feedback?")

    result = run_workflow(
        "Business question",
        router=lambda _: plan,
        sql_runner=client.mcp_sql_runner,
        rag_runner=client.mcp_rag_runner,
    )

    assert result.agents_executed == ["sql", "rag"]
    assert result.sql_rows == [("12.50", 3)]
    assert result.rag_sources[0]["citation_id"] == "S1"
    assert result.errors == []


def test_real_stdio_transport_reuses_one_session_and_multiplexes_hybrid_tools():
    client = MCPAgentClient(
        timeout_seconds=10,
        server_args=FIXTURE_SERVER,
        server_cwd=ROOT,
    )
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            sql = pool.submit(client.mcp_sql_runner, "hybrid")
            rag = pool.submit(client.mcp_rag_runner, "hybrid")
            assert sql.result(timeout=15).result.rows == [(7,)]
            response = rag.result(timeout=15)
            assert response.answer == "The review describes prompt delivery [S1]."
            assert response.citations == [{"citation_id": "S1", "citation": "review:fixture"}]
    finally:
        client.close()


def test_stdio_connection_failure_and_tool_timeout_are_explicit():
    unavailable = MCPAgentClient(
        timeout_seconds=1,
        server_command=str(ROOT / "tests" / "does-not-exist.exe"),
        server_args=[],
        server_cwd=ROOT,
    )
    try:
        with pytest.raises(MCPClientError, match="connect"):
            unavailable.mcp_sql_runner("Sales?")
    finally:
        unavailable.close()

    slow = MCPAgentClient(
        timeout_seconds=1,
        server_args=FIXTURE_SERVER,
        server_cwd=ROOT,
    )
    try:
        with pytest.raises(MCPClientError, match="timed out|failed"):
            slow.mcp_sql_runner("slow")
    finally:
        slow.close()


def test_business_service_passes_mcp_runners_only_in_mcp_mode(monkeypatch):
    monkeypatch.setattr(business_service, "_configuration", lambda *_: None)
    calls = []

    class FakeClient:
        def mcp_sql_runner(self, question):
            calls.append(("sql", question))
            return SQLResponse(question, "SELECT 1", QueryResult(["n"], [(1,)], 10), None, None, 1)

        def mcp_rag_runner(self, question):
            calls.append(("rag", question))
            return RAGResponse("Evidence [S1]", [], [])

        def close(self):
            pass

    client = FakeClient()

    def workflow(question, **kwargs):
        assert kwargs["sql_runner"]("SQL task").result.rows == [(1,)]
        assert kwargs["rag_runner"]("RAG task").answer == "Evidence [S1]"
        calls.append(("workflow", question))
        return workflow_result(question, kwargs["request_id"])

    monkeypatch.setattr(business_service, "run_workflow", workflow)
    service = BusinessService(APISettings(agent_tool_mode="mcp"), mcp_client=client)
    service.query(QuestionRequest(question="Question?"), "request-1")
    service.close()

    assert calls == [
        ("sql", "SQL task"),
        ("rag", "RAG task"),
        ("workflow", "Question?"),
    ]


def test_business_service_direct_mode_keeps_default_workflow_runners(monkeypatch):
    monkeypatch.setattr(business_service, "_configuration", lambda *_: None)
    calls = []

    def workflow(question, **kwargs):
        calls.append(kwargs)
        return workflow_result(question, kwargs["request_id"])

    monkeypatch.setattr(business_service, "run_workflow", workflow)
    service = BusinessService(APISettings())
    service.query(QuestionRequest(question="Question?"), "request-1")

    assert service.mcp_client is None
    assert calls == [{
        "request_id": "request-1",
        "max_steps": 10,
        "recursion_limit": 12,
    }]


def test_fastapi_query_uses_mcp_runners_when_configured(monkeypatch):
    monkeypatch.setattr("backend.api.main.initialize_embeddings", lambda: None)
    monkeypatch.setattr(business_service, "_configuration", lambda *_: None)
    calls = []

    class FakeClient:
        def mcp_sql_runner(self, question):
            calls.append(("sql", question))
            return SQLResponse(question, "SELECT 1", QueryResult(["n"], [(1,)], 10), None, None, 1)

        def mcp_rag_runner(self, question):
            calls.append(("rag", question))
            return RAGResponse("Evidence [S1]", [], [])

        def close(self):
            calls.append(("closed", ""))

    monkeypatch.setattr(
        business_service, "MCPAgentClient", lambda _timeout: FakeClient()
    )

    def workflow(question, **kwargs):
        kwargs["sql_runner"]("SQL task")
        kwargs["rag_runner"]("RAG task")
        calls.append(("workflow", question))
        return workflow_result(question, kwargs["request_id"])

    monkeypatch.setattr(business_service, "run_workflow", workflow)
    with TestClient(create_app(APISettings(agent_tool_mode="mcp"))) as client:
        response = client.post("/api/v1/query", json={"question": "Business question"})

    assert response.status_code == 200
    assert calls == [
        ("sql", "SQL task"),
        ("rag", "RAG task"),
        ("workflow", "Business question"),
        ("closed", ""),
    ]


def test_mcp_mode_does_not_bypass_client_for_standalone_service_methods(monkeypatch):
    monkeypatch.setattr(business_service, "_configuration", lambda *_: None)

    class FakeClient:
        def mcp_sql_runner(self, question):
            return SQLResponse(question, "SELECT 1", QueryResult(["n"], [(1,)], 10), None, None, 1)

        def mcp_rag_runner(self, question):
            return RAGResponse("Evidence [S1]", [{"citation_id": "S1", "citation": "review:1"}], [{
                "citation_id": "S1", "citation": "review:1", "text": "Evidence",
            }])

        def close(self):
            pass

    def direct_bypass(*_):
        pytest.fail("MCP mode must not call a direct SQL/RAG service.")

    monkeypatch.setattr(business_service, "answer_sql_question", direct_bypass)
    monkeypatch.setattr(business_service, "answer_question", direct_bypass)
    service = BusinessService(APISettings(agent_tool_mode="mcp"), mcp_client=FakeClient())
    sql = service.sql(QuestionRequest(question="Sales?"), "request-1")
    rag = service.rag(QuestionRequest(question="Feedback?"), "request-2")

    assert sql.rows == [(1,)]
    assert rag.citations == [{"citation_id": "S1", "citation": "review:1"}]


def test_mcp_client_failures_are_explicit_service_errors(monkeypatch):
    monkeypatch.setattr(business_service, "_configuration", lambda *_: None)

    class FailingClient:
        def mcp_sql_runner(self, _):
            raise MCPClientError("internal transport detail")

        def mcp_rag_runner(self, _):
            raise MCPClientError("internal transport detail")

        def close(self):
            pass

    service = BusinessService(APISettings(agent_tool_mode="mcp"), mcp_client=FailingClient())
    for method in (service.sql, service.rag):
        with pytest.raises(ServiceError, match="MCP service is unavailable") as caught:
            method(QuestionRequest(question="Question?"), "request-1")
        assert "internal transport detail" not in str(caught.value)


def test_api_settings_validate_tool_mode(monkeypatch):
    from backend import config

    monkeypatch.setattr(config, "_load_environment", lambda: None)
    monkeypatch.delenv("AGENT_TOOL_MODE", raising=False)
    assert config.get_api_settings().agent_tool_mode == "direct"
    monkeypatch.setenv("AGENT_TOOL_MODE", "mcp")
    assert config.get_api_settings().agent_tool_mode == "mcp"
    monkeypatch.setenv("AGENT_TOOL_MODE", "invalid")
    with pytest.raises(ValueError, match="AGENT_TOOL_MODE"):
        config.get_api_settings()
