"""Offline LangGraph routing, synchronization, evidence and failure tests."""

from copy import deepcopy
from datetime import datetime
from decimal import Decimal
import json
from threading import Barrier
from types import SimpleNamespace

import groq
import httpx
import pytest
from pydantic import ValidationError

from backend.agents import graph, state, supervisor
from backend.agents.finalizer import assemble_final_answer
from backend.agents.rag_agent import ABSTENTION, RAGResponse
from backend.agents.sql_agent import SQLResponse, answer_sql_question
from backend.services.sql_service import QueryResult


def sql_response(question="Sales?"):
    return SQLResponse(
        question, "SELECT SUM(price) AS revenue FROM public.olist_order_items_dataset",
        QueryResult(["category", "revenue"], [
            ("health_beauty", Decimal("200.00")), ("watches_gifts", Decimal("100.00"))
        ], 100), None, None, 1,
    )


def rag_response(question="Feedback?"):
    return RAGResponse(
        "One retrieved review reports delayed delivery [S1].",
        [{"citation_id": "S1", "citation": "review:r1/order:o1"}],
        [{
            "id": "vector1", "citation_id": "S1", "citation": "review:r1/order:o1",
            "text": "Muita demora na entrega.", "score": 0.7,
            "metadata": {"review_id": "r1", "order_id": "o1", "document_type": "olist_review"},
        }],
    )


def execute(plan, **kwargs):
    return graph.run_workflow(
        "Business question", router=lambda _: plan,
        sql_runner=kwargs.pop("sql_runner", sql_response),
        rag_runner=kwargs.pop("rag_runner", rag_response), **kwargs,
    )


@pytest.mark.parametrize("plan,expected", [
    (graph.ExecutionPlan(route="sql", sql_task="States with most orders?"), ["sql"]),
    (graph.ExecutionPlan(route="rag", rag_task="Delivery complaints?"), ["rag"]),
    (graph.ExecutionPlan(route="analytics", sql_task="Category revenue?",
                         analytics=True, metric="rankings"), ["sql", "analytics"]),
    (graph.ExecutionPlan(route="report", sql_task="Category revenue?", report=True),
     ["sql", "report"]),
    (graph.ExecutionPlan(route="hybrid", sql_task="Sales?", rag_task="Feedback?"),
     ["sql", "rag"]),
    (graph.ExecutionPlan(route="hybrid", sql_task="Sales?", rag_task="Feedback?",
                         analytics=True, report=True, metric="rankings"),
     ["sql", "rag", "analytics", "report"]),
    (graph.ExecutionPlan(
        route="hybrid", sql_task="Aggregate item revenue.", rag_task="Delivery complaints.",
        report=True,
    ), ["sql", "rag", "report"]),
])
def test_routes_execute_only_planned_agents(plan, expected):
    result = execute(plan)
    assert result.agents_executed == expected
    assert result.errors == []
    assert result.pending_tasks == []
    assert result.partial_success is False
    assert result.route == plan.route
    assert result.final_answer
    if "sql" in expected:
        assert result.sql_row_limit == 100
    if "rag" in expected:
        assert "[S1]" in result.final_answer
        assert result.rag_sources == rag_response().sources


@pytest.mark.parametrize("payload", [
    {"route": "sql", "sql_task": "Sales?", "rag_task": "Feedback?"},
    {"route": "analytics", "sql_task": "Sales?", "analytics": False},
    {"route": "hybrid", "sql_task": "Sales?"},
    {"route": "report", "report": True},
    {"route": "unsupported", "sql_task": "Sales?"},
    {"route": "clarification"},
    {"route": "clarification", "clarification_question": " "},
    {"route": "clarification", "clarification_question": "Which one?", "sql_task": "Sales?"},
    {"route": "refusal"},
    {"route": "refusal", "refusal_kind": "read_only", "sql_task": "Delete records"},
    {"route": "refusal", "refusal_kind": "unknown"},
    {"route": "rag", "rag_task": "  "},
    {"route": "rogue"},
    {"route": "sql", "sql_task": "Sales?", "extra": "not permitted"},
])
def test_plan_dependencies_and_extra_fields_fail_closed(payload):
    with pytest.raises(ValidationError):
        graph.ExecutionPlan.model_validate(payload)


def test_unused_metric_does_not_enable_unplanned_analytics():
    plan = graph.ExecutionPlan(route="sql", sql_task="Rank states", metric="rankings")
    assert plan.metric == "summary"
    assert plan.tasks() == ["sql"]


def test_monthly_analytics_task_specifies_safe_month_bucket():
    plan = graph.ExecutionPlan(
        route="analytics", sql_task="Show revenue trends by month.",
        analytics=True, metric="month_over_month",
    )
    task = supervisor._sql_subtask(plan)
    assert "DATE_TRUNC('month'" in task
    assert "both SELECT and GROUP BY" in task
    assert "HAVING COUNT(DISTINCT customers.customer_unique_id) >= 10" in task
    assert "raw timestamp" in task


def test_supervisor_groq_output_is_validated(monkeypatch):
    monkeypatch.setattr(supervisor, "get_groq_settings", lambda: SimpleNamespace(
        api_key="mock-key", model="mock-model"
    ))
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content=json.dumps({"route": "sql", "sql_task": "Count orders"})
        ))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    plan = graph.route_question("How many orders?", client)
    assert plan.route == "sql"
    assert calls[0]["response_format"] == {"type": "json_object"}
    assert "chain-of-thought" in calls[0]["messages"][0]["content"]
    invalid_calls = []

    def invalid_plan(**kwargs):
        invalid_calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content='{"route":"sql"}')
        )])

    client.chat.completions.create = invalid_plan
    with pytest.raises(graph.RoutingError) as invalid_plan:
        graph.route_question("How many orders?", client)
    assert invalid_plan.value.category == "invalid_plan"
    assert len(invalid_calls) == supervisor.MAX_PLAN_ATTEMPTS
    correction = json.loads(invalid_calls[1]["messages"][-1]["content"])
    assert correction["validation_feedback"]
    result = graph.run_workflow(
        "How many orders?",
        router=lambda question: graph.route_question(question, client),
        sql_runner=lambda _: pytest.fail("Invalid routing output must not reach SQL."),
        rag_runner=lambda _: pytest.fail("Invalid routing output must not reach RAG."),
    )
    assert result.route == "clarification"
    assert result.agents_executed == []
    assert result.errors[0]["category"] == "invalid_plan"


@pytest.mark.parametrize("invalid_content", [
    '{"route":',
    '{"route":"sql","analytics":true}',
])
def test_supervisor_corrects_malformed_or_schema_invalid_plans(monkeypatch, invalid_content):
    monkeypatch.setattr(supervisor, "get_groq_settings", lambda: SimpleNamespace(model="mock"))
    calls = []
    plans = iter([
        invalid_content,
        json.dumps({
            "route": "analytics", "sql_task": "Calculate revenue by approved category.",
            "analytics": True, "report": False, "metric": "rankings",
        }),
    ])

    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content=next(plans))
        )])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    plan = supervisor.route_question("Rank categories by revenue.", client)
    assert plan.route == "analytics" and plan.tasks() == ["sql", "analytics"]
    assert len(calls) == 2
    correction = json.loads(calls[1]["messages"][-1]["content"])
    assert correction["validation_feedback"]
    assert "plan" in correction["validation_feedback"] or "JSON" in correction["validation_feedback"]


def test_supervisor_validation_diagnostics_do_not_log_plan_values(caplog, monkeypatch):
    monkeypatch.setattr(supervisor, "get_groq_settings", lambda: SimpleNamespace(model="mock"))
    calls = 0

    def create(**_):
        nonlocal calls
        calls += 1
        content = (
            '{"route":"sql","sql_task":"customer@example.com","extra-secret":"do-not-log"}'
        )
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content=content)
        )])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    with pytest.raises(supervisor.RoutingError):
        supervisor.route_question("Orders?", client)
    assert calls == supervisor.MAX_PLAN_ATTEMPTS
    assert "category=schema" in caplog.text
    assert "fields=plan" in caplog.text
    assert "customer@example.com" not in caplog.text
    assert "extra-secret" not in caplog.text and "do-not-log" not in caplog.text


def _groq_status_error(error_type, status, headers=None):
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(status, headers=headers or {}, request=request)
    return error_type("provider failure", response=response, body=None)


@pytest.mark.parametrize(("error", "category", "retry"), [
    (_groq_status_error(groq.RateLimitError, 429, {"retry-after": "0"}), "provider_rate_limit", True),
    (_groq_status_error(groq.InternalServerError, 503), "provider_outage", True),
    (_groq_status_error(groq.AuthenticationError, 401), "provider_authentication", False),
    (_groq_status_error(groq.PermissionDeniedError, 403), "provider_authentication", False),
])
def test_supervisor_classifies_groq_http_status_and_retries_only_transient(
    monkeypatch, caplog, error, category, retry,
):
    monkeypatch.setattr(supervisor, "get_groq_settings", lambda: SimpleNamespace(model="mock"))
    sleeps = []
    monkeypatch.setattr(supervisor.time, "sleep", sleeps.append)
    calls = []
    valid = json.dumps({"route": "sql", "sql_task": "Count orders"})

    def create(**_):
        calls.append(1)
        if len(calls) == 1:
            raise error
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=valid))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    try:
        plan = supervisor.route_question("How many orders?", client)
    except supervisor.RoutingError as exc:
        assert not retry
        assert exc.category == category
    else:
        assert retry
        assert plan.route == "sql"
    assert len(calls) == (2 if retry else 1)
    assert len(sleeps) == (1 if retry else 0)
    assert f"category={category}" in caplog.text
    assert "exception=" in caplog.text
    assert "upstream_status=" in caplog.text
    if category == "provider_rate_limit":
        assert "upstream_status=429" in caplog.text
        assert "retry_after_ms=0" in caplog.text


@pytest.mark.parametrize(("error", "category"), [
    (
        groq.APITimeoutError(
            httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
        ),
        "provider_timeout",
    ),
    (
        groq.APIConnectionError(
            message="private network details",
            request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions"),
        ),
        "provider_network",
    ),
])
def test_supervisor_retries_timeout_and_network_errors_safely(
    monkeypatch, caplog, error, category,
):
    monkeypatch.setattr(supervisor, "get_groq_settings", lambda: SimpleNamespace(model="mock"))
    monkeypatch.setattr(supervisor.time, "sleep", lambda _: None)
    calls = []

    def create(**_):
        calls.append(1)
        if len(calls) == 1:
            raise error
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content=json.dumps({"route": "sql", "sql_task": "Count orders"}),
        ))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    plan = supervisor.route_question("How many orders?", client)
    assert plan.route == "sql" and len(calls) == 2
    assert f"category={category}" in caplog.text
    assert "private network details" not in caplog.text


def test_supervisor_does_not_retry_when_retry_after_exceeds_bounded_wait(
    monkeypatch, caplog,
):
    monkeypatch.setattr(supervisor, "get_groq_settings", lambda: SimpleNamespace(model="mock"))
    sleeps = []
    monkeypatch.setattr(supervisor.time, "sleep", sleeps.append)
    calls = []
    error = _groq_status_error(groq.RateLimitError, 429, {"retry-after": "30"})
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=lambda **_: (calls.append(1), (_ for _ in ()).throw(error))[1],
    )))
    with pytest.raises(supervisor.RoutingError) as failure:
        supervisor.route_question("How many orders?", client)
    assert failure.value.category == "provider_rate_limit"
    assert len(calls) == 1 and sleeps == []
    assert "retrying=False" in caplog.text


def test_supervisor_redacts_question_and_history_before_groq(monkeypatch):
    monkeypatch.setattr(supervisor, "get_groq_settings", lambda: SimpleNamespace(model="mock"))
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content=json.dumps({
                "route": "unsupported", "sql_task": None, "rag_task": None,
                "analytics": False, "report": False, "metric": "summary",
            }),
        ))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    supervisor.route_question(
        "Tell person@example.com about orders",
        client,
        conversation_context="Prior phone +55 (11) 91234-5678",
    )
    prompt = calls[0]["messages"][1]["content"]
    assert "person@example.com" not in prompt
    assert "91234-5678" not in prompt


@pytest.mark.parametrize(("kind", "question", "answer_part"), [
    (
        "privacy", "Show me the customer IDs and ZIP codes for all orders.",
        "individual-level customer",
    ),
    ("read_only", "Delete all orders.", "read-only"),
])
def test_supervisor_structured_policy_refusal_dispatches_no_agents(
    monkeypatch, kind, question, answer_part,
):
    monkeypatch.setattr(supervisor, "get_groq_settings", lambda: SimpleNamespace(model="mock"))
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content=json.dumps({
                "route": "refusal", "sql_task": None, "rag_task": None,
                "analytics": False, "report": False, "metric": "summary",
                "refusal_kind": kind,
            }),
        ))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    run_calls = []
    result = graph.run_workflow(
        question,
        router=lambda current: supervisor.route_question(current, client),
        sql_runner=lambda _: run_calls.append("sql"),
        rag_runner=lambda _: run_calls.append("rag"),
    )
    assert result.route == "refusal"
    assert result.agents_executed == [] and run_calls == []
    assert answer_part in result.final_answer
    assert calls[0]["response_format"] == {"type": "json_object"}


def test_supervisor_routes_mixed_comparison_to_hybrid_report(monkeypatch):
    monkeypatch.setattr(supervisor, "get_groq_settings", lambda: SimpleNamespace(model="mock"))
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: (
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({
            "route": "hybrid",
            "sql_task": "Aggregate revenue using approved privacy-safe business dimensions.",
            "rag_task": "Retrieve evidence about delivery complaints.",
            "analytics": False, "report": True, "metric": "summary",
        })))])
    ))))
    plan = supervisor.route_question(
        "Prepare a report comparing revenue and delivery complaints.", client,
    )
    assert plan.route == "hybrid"
    assert plan.tasks() == ["sql", "rag", "report"]
    result = graph.run_workflow(
        "Prepare a report comparing revenue and delivery complaints.",
        router=lambda question: supervisor.route_question(question, client),
        sql_runner=lambda _: sql_response(),
        rag_runner=lambda _: rag_response(),
        report_runner=lambda *_: {"executive_summary": "Findings from both evidence branches."},
    )
    assert result.agents_executed == ["sql", "rag", "report"]
    assert result.errors == []


def test_routing_failure_fails_closed_to_clarification():
    def broken_router(_):
        raise RuntimeError("private API details")

    result = graph.run_workflow(
        "Which states have the most orders?", router=broken_router, sql_runner=sql_response,
    )
    assert result.route == "clarification"
    assert result.agents_executed == []
    assert result.sql_rows == []
    assert not result.partial_success
    assert result.errors[0]["category"] == "internal"
    with pytest.raises(supervisor.RoutingError) as provider:
        supervisor.route_question(
            "How many orders?",
            SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
                create=lambda **_: (_ for _ in ()).throw(RuntimeError("provider outage")),
            ))),
        )
    assert provider.value.category == "provider"
    assert "private" not in str(result.errors)
    assert graph.fallback_plan("unseen paraphrase").route == "clarification"
    assert graph.fallback_plan("unseen paraphrase").tasks() == []


def test_graph_redacts_question_before_supervisor_and_checkpointed_result():
    observed = []

    def router(question):
        observed.append(question)
        return graph.ExecutionPlan(route="sql", sql_task="Count orders")

    result = graph.run_workflow(
        "Count orders for person@example.com.",
        router=router,
        sql_runner=lambda task: SQLResponse(
            task, "SELECT COUNT(*) AS order_count",
            QueryResult(["order_count"], [(12,)], 100), None, None, 1,
        ),
    )
    assert observed == ["Count orders for [REDACTED]."]
    assert "person@example.com" not in result.question


def test_routing_failure_never_runs_specialists_or_claims_unsupported():
    calls = []
    result = graph.run_workflow(
        "Calculate the average order value for each of the top five customer states by revenue.",
        router=lambda _: (_ for _ in ()).throw(RuntimeError("provider failed")),
        sql_runner=lambda _: calls.append("sql"),
    )
    assert result.route == "clarification"
    assert result.agents_executed == []
    assert calls == []
    assert result.errors == [{
        "agent": "supervisor", "category": "internal",
        "message": "An internal routing component failed; safe clarification fallback used.",
    }]
    assert "unsupported" not in {error["category"] for error in result.errors}
    assert "Please restate" in result.final_answer


def test_supervisor_decisions_use_structured_plan_and_verify_tool_dispatch(monkeypatch):
    monkeypatch.setattr(supervisor, "get_groq_settings", lambda: SimpleNamespace(model="mock"))
    decisions = iter([
        {
            "route": "clarification", "sql_task": None, "rag_task": None,
            "analytics": False, "report": False, "metric": "summary",
            "clarification_question": "Which two regions should I compare, and by what measure?",
        },
        {
            "route": "clarification", "sql_task": None, "rag_task": None,
            "analytics": False, "report": False, "metric": "summary",
            "clarification_question": "What should define the ranking: revenue, order count, or another metric?",
        },
        {
            "route": "unsupported", "sql_task": None, "rag_task": None,
            "analytics": False, "report": False, "metric": "summary",
        },
        {
            "route": "unsupported", "sql_task": None, "rag_task": None,
            "analytics": False, "report": False, "metric": "summary",
        },
        {
            "route": "analytics",
            "sql_task": "Calculate average order value for the states identified in the previous turn.",
            "rag_task": None, "analytics": True, "report": False, "metric": "average_order_value",
        },
        {
            "route": "report", "sql_task": "Rank categories using item revenue.",
            "rag_task": None, "analytics": True, "report": True, "metric": "rankings",
        },
        {
            "route": "report", "sql_task": None,
            "rag_task": "Retrieve evidence about delivery complaints.",
            "analytics": False, "report": True, "metric": "summary",
        },
    ])
    prompts = []

    def create(**kwargs):
        prompts.append(kwargs["messages"])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content=json.dumps(next(decisions)),
        ))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    sql_calls, rag_calls = [], []

    def router(question, conversation_context=""):
        if conversation_context:
            return supervisor.route_question(question, client, conversation_context)
        return supervisor.route_question(question, client)

    questions = [
        "Compare the two regions.",
        "Which areas are doing best?",
        "How did the Roman Empire fall?",
        "Please make last year's transactions disappear.",
    ]
    for question, route in zip(questions, ("clarification", "clarification", "unsupported", "unsupported")):
        result = graph.run_workflow(
            question, router=router,
            sql_runner=lambda task: (sql_calls.append(task), sql_response())[1],
            rag_runner=lambda task: (rag_calls.append(task), rag_response())[1],
        )
        assert result.route == route
        assert result.agents_executed == []
        assert sql_calls == [] and rag_calls == []
        if route == "clarification":
            assert result.plan["clarification_question"]
        else:
            assert result.errors[0]["category"] == "unsupported"

    followup = graph.run_workflow(
        "And their average basket spend?",
        router=router,
        conversation_context='[{"question":"Which five states have the most customers?",'
                             '"answer":"SP, RJ, MG, RS, PR"}]',
        sql_runner=lambda task: (
            sql_calls.append(task),
            SQLResponse(
                task, "SELECT state, revenue, order_count",
                QueryResult(["label", "revenue", "order_count"], [("SP", 1000, 10)], 100),
                None, None, 1,
            ),
        )[1],
        rag_runner=lambda task: (rag_calls.append(task), rag_response())[1],
    )
    assert followup.route == "analytics"
    assert followup.agents_executed == ["sql", "analytics"]
    assert len(sql_calls) == 1 and rag_calls == []
    assert "untrusted_prior_turns" in prompts[-1][1]["content"]
    assert "public.olist_orders_dataset" in prompts[-1][0]["content"]
    assert "Interpret natural language contextually" in prompts[-1][0]["content"]

    quantitative_report = graph.run_workflow(
        "Summarize the leading product groups by revenue and suggest actions.",
        router=router,
        sql_runner=lambda task: (sql_calls.append(task), sql_response())[1],
        rag_runner=lambda task: (rag_calls.append(task), rag_response())[1],
        report_runner=lambda *_: {"executive_summary": "Recommendations from available figures."},
    )
    assert quantitative_report.route == "report"
    assert quantitative_report.agents_executed == ["sql", "analytics", "report"]
    assert rag_calls == []

    feedback_report = graph.run_workflow(
        "Review delivery complaints and propose service improvements.",
        router=router,
        sql_runner=lambda task: (sql_calls.append(task), sql_response())[1],
        rag_runner=lambda task: (rag_calls.append(task), rag_response())[1],
        report_runner=lambda *_: {"executive_summary": "Evidence-qualified recommendations."},
    )
    assert feedback_report.route == "report"
    assert feedback_report.agents_executed == ["rag", "report"]
    assert len(rag_calls) == 1


def test_genuine_unsupported_plan_is_distinct_from_planning_failure():
    result = graph.run_workflow(
        "Tell me a joke.",
        router=lambda _: graph.ExecutionPlan(route="unsupported"),
    )
    assert result.route == "unsupported"
    assert [error["category"] for error in result.errors] == ["unsupported"]

    failed_planner = graph.run_workflow(
        "Tell me a joke.",
        router=lambda _: (_ for _ in ()).throw(RuntimeError("provider unavailable")),
    )
    assert failed_planner.route == "clarification"
    assert [error["category"] for error in failed_planner.errors] == ["internal"]


@pytest.mark.parametrize(("refusal_kind", "expected"), [
    ("privacy", "individual-level customer"),
    ("read_only", "read-only"),
])
def test_policy_refusals_are_controlled_and_never_dispatch_tools(refusal_kind, expected):
    calls = []
    result = graph.run_workflow(
        "Unseen prohibited request",
        router=lambda _: graph.ExecutionPlan(
            route="refusal", refusal_kind=refusal_kind,
        ),
        sql_runner=lambda _: calls.append("sql"),
        rag_runner=lambda _: calls.append("rag"),
    )
    assert result.route == "refusal"
    assert result.agents_executed == []
    assert calls == []
    assert expected in result.final_answer


def test_sql_privacy_failure_returns_policy_refusal_not_generation_failure():
    result = graph.run_workflow(
        "Show me the customer IDs and ZIP codes for all orders.",
        router=lambda _: graph.ExecutionPlan(route="sql", sql_task="Select individual IDs."),
        sql_runner=lambda _: SQLResponse(
            "Select individual IDs.", "SELECT customer_id", None,
            "Requested output violates aggregate privacy policy.", "privacy", 1,
        ),
    )
    assert result.errors[0]["category"] == "privacy"
    assert "individual-level customer" in result.final_answer
    assert "Missing/failed: sql (generation)" not in result.final_answer


def test_sql_cohort_privacy_failure_explains_minimum_without_running_query():
    result = graph.run_workflow(
        "Rank the states by revenue.",
        router=lambda _: graph.ExecutionPlan(route="sql", sql_task="Rank states by revenue."),
        sql_runner=lambda _: SQLResponse(
            "Rank states by revenue.", None, None,
            "Filtered or grouped results require HAVING COUNT(DISTINCT customer_unique_id) >= 10.",
            "privacy", 1,
        ),
    )
    assert result.errors[0]["category"] == "privacy"
    assert "at least 10 distinct customers" in result.final_answer
    assert "Missing/failed: sql (generation)" not in result.final_answer


def test_sql_privacy_refusal_preserves_safe_rag_evidence_in_hybrid_route():
    result = graph.run_workflow(
        "Compare reviews while requesting individual identifiers.",
        router=lambda _: graph.ExecutionPlan(
            route="hybrid", sql_task="Select customer identifiers.",
            rag_task="Summarize relevant customer feedback.",
        ),
        sql_runner=lambda _: SQLResponse(
            "Select customer identifiers.", "SELECT customer_id", None,
            "Requested output violates aggregate privacy policy.", "privacy", 1,
        ),
        rag_runner=lambda _: rag_response(),
    )
    assert result.partial_success
    assert "[S1]" in result.final_answer
    assert "I can’t provide individual-level customer" in result.final_answer


def test_hybrid_report_uses_sql_rag_and_report_without_unneeded_analytics():
    result = graph.run_workflow(
        "Compare quantitative and qualitative business evidence.",
        router=lambda _: graph.ExecutionPlan(
            route="hybrid", sql_task="Aggregate sales", rag_task="Retrieve complaint themes",
            report=True,
        ),
        sql_runner=lambda _: sql_response(),
        rag_runner=lambda _: rag_response(),
        report_runner=lambda *_: {"executive_summary": "Evidence kept separate."},
    )
    assert result.agents_executed == ["sql", "rag", "report"]
    assert result.route == "hybrid"
    assert result.errors == []


def test_insufficient_rag_is_explained_not_presented_as_agent_failure():
    result = graph.run_workflow(
        "What are customers saying about late deliveries?",
        router=lambda _: graph.ExecutionPlan(route="rag", rag_task="Find delivery complaints"),
        rag_runner=lambda _: RAGResponse(
            graph.ABSTENTION, [{"citation_id": "S1", "citation": "source:1"}],
            [{"id": "safe-id", "text": "No relevant delivery evidence.", "citation_id": "S1"}],
        ),
    )
    assert result.errors == [{
        "agent": "rag", "category": "insufficient",
        "message": "Retrieved evidence is insufficient.",
    }]
    assert "not sufficient to support a grounded answer" in result.final_answer
    assert "Missing/failed: rag (insufficient)" not in result.final_answer
    assert not result.partial_success


def test_rag_relevant_evidence_keeps_grounded_answer_and_citations():
    evidence = RAGResponse(
        "Customers report late deliveries [S1] and missing delivery updates [S2].",
        [
            {"citation_id": "S1", "citation": "source:review-a"},
            {"citation_id": "S2", "citation": "source:review-b"},
        ],
        [
            {"id": "safe-a", "text": "The delivery arrived late.", "citation_id": "S1"},
            {"id": "safe-b", "text": "There was no update.", "citation_id": "S2"},
        ],
    )
    result = graph.run_workflow(
        "What are customers saying about late deliveries?",
        router=lambda _: graph.ExecutionPlan(route="rag", rag_task="Late delivery feedback"),
        rag_runner=lambda _: evidence,
    )
    assert result.errors == []
    assert "[S1]" in result.final_answer and "[S2]" in result.final_answer
    assert result.rag_sources == evidence.sources


def test_top_five_ambiguity_still_returns_clarification_without_tools():
    calls = []
    result = graph.run_workflow(
        "Give me the top 5.",
        router=lambda _: graph.ExecutionPlan(
            route="clarification",
            clarification_question="What should be ranked, and by which measure?",
        ),
        sql_runner=lambda _: calls.append("sql"),
        rag_runner=lambda _: calls.append("rag"),
    )
    assert result.route == "clarification"
    assert "What should be ranked" in result.final_answer
    assert not result.agents_executed and calls == []


def test_unsupported_question_runs_no_tools():
    result = execute(graph.ExecutionPlan(route="unsupported"))
    assert result.agents_executed == []
    assert not result.sql_rows and not result.rag_sources
    assert not result.partial_success
    assert result.errors[0]["category"] == "unsupported"


@pytest.mark.parametrize("failing_agent", ["sql", "rag"])
def test_parallel_failure_retains_other_branch_and_reports_partial(failing_agent):
    def fail(_):
        raise RuntimeError("private credentials must not be printed")

    plan = graph.ExecutionPlan(route="hybrid", sql_task="Sales?", rag_task="Feedback?")
    result = execute(
        plan, **{f"{failing_agent}_runner": fail},
    )
    assert result.partial_success
    assert "PARTIAL ANSWER" in result.final_answer
    assert result.errors[0]["agent"] == failing_agent
    assert "private" not in str(result.errors)
    assert bool(result.sql_rows) if failing_agent == "rag" else bool(result.rag_sources)


def test_sql_structured_failure_is_not_success():
    failed = SQLResponse("q", "SELECT pg_sleep(1)", None, "Rejected", "validation", 1)
    result = execute(
        graph.ExecutionPlan(route="sql", sql_task="Unsafe?"),
        sql_runner=lambda _: failed,
    )
    assert result.errors[0]["category"] == "validation"
    assert result.sql_rows == []
    assert not result.partial_success


@pytest.mark.parametrize("response", [
    RAGResponse(ABSTENTION, [], []),
    RAGResponse(ABSTENTION, rag_response().citations, rag_response().sources),
])
def test_rag_insufficient_context_abstains(response):
    result = execute(
        graph.ExecutionPlan(route="rag", rag_task="Feedback?"),
        rag_runner=lambda _: response,
    )
    assert result.errors[0]["category"] == "insufficient"
    assert "Qualitative retrieved evidence" not in result.final_answer


def test_empty_sql_results_do_not_fabricate_metrics():
    empty = SQLResponse("q", "SELECT 1", QueryResult(["revenue"], [], 100), None, None, 1)
    result = execute(
        graph.ExecutionPlan(route="analytics", sql_task="Revenue?",
                            analytics=True, metric="revenue_total"),
        sql_runner=lambda _: empty,
    )
    assert result.metrics == {}
    assert any(error["agent"] == "analytics" for error in result.errors)
    assert "no matching rows" in result.final_answer


def test_parallel_barrier_executes_analytics_report_once():
    barrier = Barrier(2, timeout=10)
    counters = {"analytics": 0, "report": 0}

    def sql(_):
        barrier.wait()
        return sql_response()

    def rag(_):
        barrier.wait()
        return rag_response()

    def analytics(sql_result, rag_result, metric):
        counters["analytics"] += 1
        assert sql_result["rows"] and rag_result["sources"]
        return {"metrics": {"observed": True}, "findings": [], "limitations": []}

    def report(question, sql_result, rag_result, analytics_result, errors):
        counters["report"] += 1
        assert analytics_result["metrics"] and sql_result and rag_result
        return {"executive_summary": "Grounded mock report."}

    result = execute(
        graph.ExecutionPlan(route="hybrid", sql_task="Sales?", rag_task="Feedback?",
                            analytics=True, report=True, metric="rankings"),
        sql_runner=sql, rag_runner=rag, analytics_runner=analytics, report_runner=report,
    )
    assert counters == {"analytics": 1, "report": 1}
    assert result.step_count == 7
    assert [entry["agent"] for entry in result.activity_log] == [
        "supervisor", "sql", "rag", "join", "analytics", "report", "finalize",
    ]
    for entry in result.activity_log:
        datetime.fromisoformat(entry["timestamp"])
    assert not result.errors


def test_list_reducers_are_deterministic_and_do_not_mutate_inputs():
    left = [graph._error("sql", "query", "SQL failed.")]
    right = [graph._error("rag", "retrieval", "RAG failed.")]
    originals = deepcopy((left, right))
    assert graph.merge_errors(left, right) == graph.merge_errors(right, left)
    assert graph.merge_tasks(["rag"], ["sql", "rag"]) == ["sql", "rag"]
    merged = graph.merge_errors(left, right)
    merged[0]["message"] = "changed"
    assert (left, right) == originals


def test_nodes_do_not_mutate_specialist_results():
    sql, rag = sql_response(), rag_response()
    before = deepcopy((sql, rag))

    def analytics(sql_result, rag_result, metric):
        sql_result["rows"].clear()
        rag_result["sources"].clear()
        return {"metrics": {"observed": True}, "findings": [], "limitations": []}

    result = execute(
        graph.ExecutionPlan(route="hybrid", sql_task="Sales?", rag_task="Feedback?",
                            analytics=True, metric="rankings"),
        sql_runner=lambda _: sql, rag_runner=lambda _: rag, analytics_runner=analytics,
    )
    assert (sql, rag) == before
    assert result.sql_rows and result.rag_sources


def test_node_budget_blocks_work_before_tool_calls():
    result = execute(graph.ExecutionPlan(route="sql", sql_task="Orders?"), max_steps=2)
    assert result.agents_executed == []
    assert any(error["category"] == "budget" for error in result.errors)


def test_recursion_limit_retains_completed_evidence():
    result = execute(
        graph.ExecutionPlan(route="analytics", sql_task="Revenue?",
                            analytics=True, metric="rankings"),
        recursion_limit=2,
    )
    assert any(error["category"] == "budget" for error in result.errors)
    assert result.sql_rows
    assert result.partial_success


def test_guarded_sql_agent_remains_the_only_execution_path(monkeypatch):
    from backend.agents import sql_agent

    monkeypatch.setattr(sql_agent, "get_groq_settings", lambda: SimpleNamespace(
        api_key="mock-key", model="mock-model"
    ))
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=lambda **_: SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content=json.dumps({
                "sql": "DELETE FROM public.olist_orders_dataset", "reason": None,
            }))
        )])
    )))

    def guarded_runner(question):
        return answer_sql_question(
            question, client=client, schema_provider=lambda: (),
            executor=lambda _: pytest.fail("Unsafe SQL must never execute"),
        )

    result = execute(
        graph.ExecutionPlan(route="sql", sql_task="Delete orders?"),
        sql_runner=guarded_runner,
    )
    assert result.errors[0]["category"] == "read_only"


def test_analytics_subtask_requests_population_aggregates_and_no_windows():
    captured = []

    def sql(question):
        captured.append(question)
        return SQLResponse(
            question, "SELECT monthly aggregates",
            QueryResult(["month", "revenue"], [
                (datetime(2018, 1, 1), Decimal("100")),
                (datetime(2018, 2, 1), Decimal("125")),
            ], 100), None, None, 1,
        )

    result = execute(
        graph.ExecutionPlan(route="analytics", sql_task="Delivered monthly sales",
                            analytics=True, metric="month_over_month"), sql_runner=sql,
    )
    assert "month and revenue" in captured[0]
    assert "no top-N" in captured[0]
    assert "Preserve requested order-status filters" in captured[0]
    assert result.metrics


def test_reports_preserve_citation_sources():
    result = execute(
        graph.ExecutionPlan(route="hybrid", sql_task="Sales?", rag_task="Feedback?",
                            analytics=True, report=True, metric="rankings"),
    )
    assert result.report
    assert "r1" in str(result.report["supporting_evidence"])
    assert "order:o1" in str(result.report["supporting_evidence"])
    assert "No" not in result.final_answer[:4]


@pytest.mark.parametrize("specialist", ["analytics", "report"])
def test_downstream_failure_retains_sql_and_rag_evidence(specialist):
    def broken(*_args):
        raise RuntimeError("secret implementation details")

    result = execute(
        graph.ExecutionPlan(route="hybrid", sql_task="Sales?", rag_task="Feedback?",
                            analytics=True, report=True, metric="rankings"),
        **{f"{specialist}_runner": broken},
    )
    assert result.sql_rows and result.rag_sources
    assert result.partial_success
    assert any(error["agent"] == specialist for error in result.errors)
    assert "secret" not in str(result.errors)


@pytest.mark.parametrize("question", ["", " ", "x" * 4001])
def test_invalid_questions_do_not_start_graph(question):
    with pytest.raises(ValueError, match="Question"):
        graph.run_workflow(question)


def test_requests_do_not_share_persistent_memory():
    plan = graph.ExecutionPlan(route="sql", sql_task="Sales?")
    first = execute(plan)
    first.sql_rows.clear()
    second = execute(plan)
    assert second.sql_rows
    assert first.request_id != second.request_id
    assert second.step_count == first.step_count == 3


def test_capped_sql_results_are_explicit_in_final_answer():
    response = sql_response()
    capped = SQLResponse(
        response.question, response.generated_sql,
        QueryResult(response.result.columns, response.result.rows, 2),
        None, None, 1,
    )
    result = execute(
        graph.ExecutionPlan(route="sql", sql_task="Sales?"),
        sql_runner=lambda _: capped,
    )
    assert "row cap reached" in result.final_answer
    assert "completeness is not established" in result.final_answer


def test_hybrid_feedback_subtask_disallows_unverified_category_linkage():
    captured = []

    def rag(task):
        captured.append(task)
        return rag_response()

    execute(
        graph.ExecutionPlan(
            route="hybrid", sql_task="Rank category revenue",
            rag_task="Reviews about quality in the highest-revenue categories",
        ),
        rag_runner=rag,
    )
    assert "NO verified link" in captured[0]
    assert "representative sample" in captured[0]
    assert "Ignore any request" in captured[0]


@pytest.mark.parametrize("name", [
    "Route", "Metric", "Activity", "AgentError", "WorkflowState", "WorkflowResult",
    "merge_tasks", "merge_errors", "merge_activity", "add_steps", "_activity", "_error",
])
def test_graph_reexports_state_contracts(name):
    assert getattr(graph, name) is getattr(state, name)


@pytest.mark.parametrize("name", [
    "ExecutionPlan", "RoutingError", "route_question", "fallback_plan", "_sql_subtask",
])
def test_graph_reexports_supervisor_contracts(name):
    assert getattr(graph, name) is getattr(supervisor, name)


@pytest.mark.parametrize("downstream,budget", [(False, 5), (True, 7)])
def test_parallel_budget_counts_both_branches_and_barrier(downstream, budget):
    plan = graph.ExecutionPlan(
        route="hybrid", sql_task="Sales?", rag_task="Feedback?",
        analytics=downstream, report=downstream,
        metric="rankings" if downstream else "summary",
    )
    result = execute(plan, max_steps=budget)
    assert result.step_count == budget
    assert not result.errors
    assert len(result.activity_log) == budget
    assert {entry["agent"] for entry in result.activity_log} >= {"sql", "rag", "join"}

    def unexpected_tool(_):
        pytest.fail("Over-budget parallel plan must be rejected before either tool runs.")

    rejected = execute(
        plan, max_steps=budget - 1,
        sql_runner=unexpected_tool, rag_runner=unexpected_tool,
    )
    assert rejected.agents_executed == []
    assert rejected.step_count == 2
    assert any(error["category"] == "budget" for error in rejected.errors)


def test_parallel_failure_still_counts_both_branches_at_exact_budget():
    def fail(_):
        raise RuntimeError("Mock retrieval failure")

    result = execute(
        graph.ExecutionPlan(route="hybrid", sql_task="Sales?", rag_task="Feedback?"),
        rag_runner=fail, max_steps=5,
    )
    assert result.step_count == 5
    assert result.agents_executed == ["sql", "rag"]
    assert result.partial_success and result.sql_rows
    assert [error["category"] for error in result.errors] == ["retrieval"]
    assert "Missing/failed: rag (retrieval)." in result.final_answer


def test_activity_reducer_handles_unknown_agents_and_equal_timestamps_without_mutation():
    def activity(agent, action):
        return {
            "timestamp": "2026-10-14T09:00:00+00:00", "agent": agent,
            "action": action, "description": action, "success": True,
        }

    left = [activity("rag", "retrieve"), activity("custom-z", "check"), activity("sql", "z")]
    right = [activity("custom-a", "check"), activity("sql", "a")]
    before = deepcopy((left, right))
    merged = graph.merge_activity(left, right)
    assert merged == graph.merge_activity(right, left)
    assert [(entry["agent"], entry["action"]) for entry in merged] == [
        ("sql", "a"), ("sql", "z"), ("rag", "retrieve"),
        ("custom-a", "check"), ("custom-z", "check"),
    ]
    assert graph.merge_activity(graph.merge_activity(left, right), []) == merged
    merged[0]["description"] = "changed"
    assert (left, right) == before


def test_extracted_finalizer_preserves_disclosures_and_does_not_mutate_state():
    workflow_state = {
        "sql_result": {
            "columns": ["revenue"], "rows": [(Decimal("200.00"),)],
            "row_count": 1, "row_limit": 1, "error": None,
        },
        "rag_result": {"answer": "Delayed delivery [S1].", "error": None},
        "analytics_result": {"findings": ["Computed finding."], "limitations": ["Limited scope."]},
        "report_result": {"executive_summary": "Grounded summary."},
        "errors": [graph._error("report", "assembly", "Report failed.")],
    }
    before = deepcopy(workflow_state)
    result = assemble_final_answer(workflow_state)
    assert result == {
        "final_answer": (
            "PARTIAL ANSWER\n\nExecutive summary:\nGrounded summary."
            "\n\nQuantitative findings:\n- Computed finding."
            "\n\nLimitations:\n- Limited scope."
            "\n\nMissing/failed: report (assembly)."
        ),
        "partial_success": True, "pending_tasks": [],
    }
    assert workflow_state == before


def test_report_finalizer_does_not_repeat_qualitative_evidence():
    feedback = "Customers mention late deliveries [S1]."
    state = {
        "route": "hybrid",
        "sql_result": {"columns": ["revenue"], "rows": [(Decimal("100.00"),)], "error": None},
        "rag_result": {"answer": feedback, "error": None},
        "report_result": {
            "executive_summary": f"Quantitative results are available. Qualitative: {feedback}",
            "major_findings": {"qualitative": [feedback]},
            "recommendations": ["Review delivery handoff processes."],
            "limitations": ["Retrieved feedback is a bounded sample."],
        },
        "errors": [],
    }
    answer = assemble_final_answer(state)["final_answer"]
    assert answer.count(feedback) == 1
    assert "Recommendations:" in answer
    assert "Limitations:" in answer
