"""Offline MCP discovery, validation, serialization and error-safety tests."""

import asyncio
from decimal import Decimal
from datetime import date
from threading import Event
from types import SimpleNamespace
from uuid import UUID

from mcp.shared.memory import create_connected_server_and_client_session
import pytest

from backend.agents.sql_agent import SQLResponse
from backend.agents.rag_agent import ABSTENTION, RAGResponse
from backend.config import APISettings
from backend.api.models import QueryResponse, RAGAPIResponse, SQLAPIResponse
from backend.services import business_service
from backend.services.business_service import BusinessService, ServiceError
from backend.mcp.server import create_mcp
from backend.services.sql_service import QueryResult


def query_response(question: str, request_id: str) -> QueryResponse:
    return QueryResponse(
        question=question,
        request_id=request_id,
        route="hybrid",
        plan={},
        final_answer="Revenue is supported by feedback [S1].",
        sql="SELECT revenue",
        sql_columns=["revenue"],
        sql_rows=[(12.5,)],
        rag_sources=[{"citation_id": "S1", "citation": "review:order-1"}],
        citations=[{"citation_id": "S1", "citation": "review:order-1"}],
        metrics={},
        report=None,
        activity_log=[],
        errors=[],
        partial_success=False,
        agents_executed=["sql", "rag"],
        pending_tasks=[],
        step_count=2,
    )


class StubService:
    def __init__(self):
        self.calls = []

    def query(self, request, request_id):
        self.calls.append(("query", request.question, request_id))
        return query_response(request.question, request_id)

    def sql(self, request, request_id):
        self.calls.append(("sql", request.question, request_id))
        return SQLAPIResponse(
            request_id=request_id,
            question=request.question,
            generated_sql="SELECT revenue",
            columns=["revenue"],
            rows=[(12.5,)],
            row_limit=100,
            attempts=1,
            error=None,
            error_category=None,
        )

    def rag(self, request, request_id):
        self.calls.append(("rag", request.question, request_id))
        return RAGAPIResponse(
            request_id=request_id,
            question=request.question,
            answer="Delivery feedback [S1].",
            sources=[{"citation_id": "S1", "citation": "review:order-1"}],
            citations=[{"citation_id": "S1", "citation": "review:order-1"}],
            insufficient_evidence=False,
        )


async def call_tools(server, calls):
    async with create_connected_server_and_client_session(server) as client:
        tools = await client.list_tools()
        results = {}
        for name, arguments in calls:
            results[name] = await client.call_tool(name, arguments)
        return tools, results


def structured(result):
    assert not result.isError
    assert result.structuredContent is not None
    return result.structuredContent


def test_official_client_discovers_and_calls_all_three_tools():
    service = StubService()
    server = create_mcp(APISettings(), service=service)
    tools, results = asyncio.run(call_tools(server, [
        ("ask_business_question", {"question": "Revenue?"}),
        ("ask_safe_sql_question", {"question": "Revenue SQL?"}),
        ("search_customer_feedback", {"question": "Delivery feedback?"}),
    ]))

    by_name = {tool.name: tool for tool in tools.tools}
    assert set(by_name) == {
        "ask_business_question",
        "ask_safe_sql_question",
        "search_customer_feedback",
    }
    for tool in by_name.values():
        question_schema = tool.inputSchema["properties"]["question"]
        assert question_schema["type"] == "string"
        assert question_schema["minLength"] == 1
        assert question_schema["maxLength"] == 4000
        assert tool.inputSchema["required"] == ["question"]
    business = structured(results["ask_business_question"])
    sql = structured(results["ask_safe_sql_question"])
    rag = structured(results["search_customer_feedback"])
    assert business["final_answer"].endswith("[S1].")
    assert sql["generated_sql"] == "SELECT revenue"
    assert rag["citations"] == [{"citation_id": "S1", "citation": "review:order-1"}]
    assert [call[:2] for call in service.calls] == [
        ("query", "Revenue?"),
        ("sql", "Revenue SQL?"),
        ("rag", "Delivery feedback?"),
    ]
    assert all(UUID(call[2]) for call in service.calls)


def test_safe_sql_tool_reuses_business_service_and_guarded_agent(monkeypatch):
    calls = []

    def guarded_sql(question):
        calls.append(question)
        return SQLResponse(
            question,
            "SELECT revenue",
            QueryResult(["revenue"], [(Decimal("12.50"),)], 100),
            None,
            None,
            1,
        )

    monkeypatch.setattr(business_service, "_configuration", lambda *_: None)
    monkeypatch.setattr(business_service, "answer_sql_question", guarded_sql)
    server = create_mcp(
        APISettings(),
        service=BusinessService(APISettings()),
    )
    _, results = asyncio.run(call_tools(server, [
        ("ask_safe_sql_question", {"question": "Revenue?"}),
    ]))

    assert calls == ["Revenue?"]
    assert structured(results["ask_safe_sql_question"])["rows"] == [["12.50"]]
    assert structured(results["ask_safe_sql_question"])["generated_sql"] == "SELECT revenue"


@pytest.mark.parametrize("question", ["", "   ", "x" * 4001])
def test_invalid_questions_return_safe_validation_details_without_service_call(question):
    service = StubService()
    server = create_mcp(APISettings(), service=service)
    _, results = asyncio.run(call_tools(server, [
        ("ask_business_question", {"question": question}),
    ]))

    result = results["ask_business_question"]
    assert result.isError
    assert result.structuredContent["error"]["category"] == "validation"
    assert len(result.content[0].text) < 200
    assert service.calls == []


@pytest.mark.parametrize("arguments", [
    {}, {"question": 42}, {"question": None},
    {"question": "Orders?", "secret-field": "sensitive token"},
])
def test_missing_or_non_string_question_is_a_structured_validation_error(arguments):
    service = StubService()
    server = create_mcp(APISettings(), service=service)
    _, results = asyncio.run(call_tools(server, [
        ("ask_business_question", arguments),
    ]))

    result = results["ask_business_question"]
    assert result.isError
    assert result.structuredContent["error"]["category"] == "validation"
    assert "sensitive token" not in str(result) and "secret-field" not in str(result)
    assert service.calls == []


@pytest.mark.parametrize(
    "failure,expected",
    [
        (
            ServiceError(503, "dependency", "The feedback service is unavailable."),
            {"category": "dependency", "message": "The feedback service is unavailable."},
        ),
        (
            RuntimeError("sensitive provider token"),
            {"category": "internal", "message": "The request could not be completed."},
        ),
    ],
)
def test_errors_are_structured_and_never_expose_exception_details(failure, expected):
    class FailingService(StubService):
        def sql(self, request, request_id):
            raise failure

    server = create_mcp(APISettings(), service=FailingService())
    _, results = asyncio.run(call_tools(server, [
        ("ask_safe_sql_question", {"question": "Orders?"}),
    ]))

    result = results["ask_safe_sql_question"]
    assert result.isError
    assert result.structuredContent["error"] == expected
    UUID(result.structuredContent["request_id"])
    assert "sensitive provider token" not in str(result)


def test_mcp_sql_keeps_ast_guard_and_never_executes_rejected_sql(monkeypatch):
    from backend.agents import sql_agent

    monkeypatch.setattr(business_service, "_configuration", lambda *_: None)
    monkeypatch.setattr(sql_agent, "get_groq_settings", lambda: SimpleNamespace(
        api_key="mock", model="mock",
    ))
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=lambda **_: SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content='{"sql":"DELETE FROM public.olist_orders_dataset","reason":null}')
        )]),
    )))

    def guarded(question):
        return sql_agent.answer_sql_question(
            question, client=client, schema_provider=lambda: (),
            executor=lambda _: pytest.fail("MCP must not bypass AST validation."),
        )

    monkeypatch.setattr(business_service, "answer_sql_question", guarded)
    _, results = asyncio.run(call_tools(create_mcp(APISettings()), [
        ("ask_safe_sql_question", {"question": "Delete orders"}),
    ]))
    body = structured(results["ask_safe_sql_question"])
    assert body["error_category"] == "read_only" and not body["rows"]
    assert body["attempts"] == 1


@pytest.mark.parametrize("empty", [False, True])
def test_mcp_reuses_rag_agent_preserving_citations_and_abstention(monkeypatch, empty):
    calls = []
    sources = [{"id": "review1", "citation_id": "S1", "citation": "review:1",
                "metadata": {"date": date(2018, 1, 1)}}]
    citations = [{"citation_id": "S1", "citation": "review:1"}]

    def rag(question):
        calls.append(question)
        return RAGResponse(
            ABSTENTION if empty else "Delivery delayed [S1].",
            [] if empty else citations, [] if empty else sources,
        )

    monkeypatch.setattr(business_service, "_configuration", lambda *_: None)
    monkeypatch.setattr(business_service, "answer_question", rag)
    _, results = asyncio.run(call_tools(create_mcp(APISettings()), [
        ("search_customer_feedback", {"question": "Delivery complaints?"}),
    ]))
    body = structured(results["search_customer_feedback"])
    assert calls == ["Delivery complaints?"]
    assert body["insufficient_evidence"] is empty
    assert body["citations"] == ([] if empty else citations)
    if not empty:
        assert body["sources"][0]["metadata"]["date"] == "2018-01-01"


def test_mcp_workflow_preserves_budgets_and_partial_answer(monkeypatch):
    from backend.agents.state import WorkflowResult

    calls = []

    def workflow(question, **kwargs):
        calls.append(kwargs)
        base = query_response(question, kwargs["request_id"]).model_dump(exclude={"citations"})
        base["partial_success"] = True
        base["errors"] = [{"agent": "rag", "category": "retrieval", "message": "RAG unavailable."}]
        return WorkflowResult(**base)

    monkeypatch.setattr(business_service, "_configuration", lambda *_: None)
    monkeypatch.setattr(business_service, "run_workflow", workflow)
    _, results = asyncio.run(call_tools(
        create_mcp(APISettings(max_steps=7, recursion_limit=10)),
        [("ask_business_question", {"question": "Compare revenue and feedback"})],
    ))
    body = structured(results["ask_business_question"])
    assert body["partial_success"]
    assert body["errors"][0]["agent"] == "rag"
    assert calls[0]["max_steps"] == 7 and calls[0]["recursion_limit"] == 10
    assert calls[0]["request_id"] == body["request_id"]


@pytest.mark.parametrize("timeout", [False, True])
def test_mcp_overload_and_deadline_are_explicit_errors_without_retry(timeout):
    started, release = Event(), Event()

    class SlowService(StubService):
        def sql(self, request, request_id):
            started.set()
            assert release.wait(10)
            return super().sql(request, request_id)

    service = SlowService()
    server = create_mcp(
        APISettings(concurrency_limit=1, request_timeout_seconds=1 if timeout else 10),
        service=service,
    )

    async def scenario():
        async with create_connected_server_and_client_session(server) as client:
            first = asyncio.create_task(client.call_tool(
                "ask_safe_sql_question", {"question": "Orders?"},
            ))
            try:
                assert await asyncio.to_thread(started.wait, 5)
                if timeout:
                    deadline = await first
                    assert deadline.isError
                    assert deadline.structuredContent["error"]["category"] == "timeout"
                overloaded = await client.call_tool("ask_safe_sql_question", {"question": "Other?"})
                assert overloaded.isError
                assert overloaded.structuredContent["error"]["category"] == "overload"
            finally:
                release.set()
            if not timeout:
                assert not (await first).isError

    asyncio.run(scenario())


def test_unknown_tool_returns_safe_protocol_error():
    _, results = asyncio.run(call_tools(
        create_mcp(APISettings(), StubService()),
        [("secret-tool-name", {"question": "Orders?"})],
    ))
    result = results["secret-tool-name"]
    assert result.isError
    assert result.structuredContent["error"]["category"] == "unsupported"
    assert "secret-tool-name" not in str(result)


def test_workflow_business_refusal_is_preserved_not_fabricated_success(monkeypatch):
    from backend.agents.state import WorkflowResult

    def refused(question, **kwargs):
        body = query_response(question, kwargs["request_id"]).model_dump(exclude={"citations"})
        body.update(
            route="sql", sql_rows=[], rag_sources=[], agents_executed=["sql"],
            final_answer="NO COMPLETE ANSWER",
            errors=[{"agent": "sql", "category": "unsupported", "message": "Unsupported question."}],
        )
        return WorkflowResult(**body)

    monkeypatch.setattr(business_service, "_configuration", lambda *_: None)
    monkeypatch.setattr(business_service, "run_workflow", refused)
    _, results = asyncio.run(call_tools(create_mcp(APISettings()), [
        ("ask_business_question", {"question": "Unsupported business question"}),
    ]))
    body = structured(results["ask_business_question"])
    assert not body["sql_rows"] and not body["rag_sources"]
    assert body["errors"][0]["category"] == "unsupported"
    assert body["final_answer"] == "NO COMPLETE ANSWER"


def test_windows_stdio_initializes_native_package_before_reader_threads(monkeypatch, capsys):
    from backend.mcp import server as mcp_server

    calls = []

    def initialize(package):
        calls.append(package)
        print("Package diagnostic")

    monkeypatch.setattr(mcp_server.sys, "platform", "win32")
    monkeypatch.setattr(mcp_server, "import_module", initialize)
    monkeypatch.setattr(mcp_server, "create_mcp", lambda: SimpleNamespace(
        run=lambda **kwargs: calls.append(kwargs),
    ))
    mcp_server.main()
    assert calls == ["sentence_transformers", {"transport": "stdio"}]
    captured = capsys.readouterr()
    assert not captured.out and "Package diagnostic" in captured.err


def test_non_windows_does_not_require_native_bootstrap(monkeypatch):
    from backend.mcp import server as mcp_server

    monkeypatch.setattr(mcp_server.sys, "platform", "linux")
    monkeypatch.setattr(mcp_server, "import_module", lambda _: pytest.fail("Unnecessary bootstrap"))
    mcp_server._initialize_native_dependencies()
