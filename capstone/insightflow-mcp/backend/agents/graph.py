"""Bounded, per-request LangGraph coordination of existing SQL and RAG agents."""

from copy import deepcopy
import logging
from typing import Callable
from uuid import uuid4

from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.types import Overwrite
from pydantic import ValidationError

from backend.agents.analytics_agent import calculate_business_metrics
from backend.agents.finalizer import assemble_final_answer
from backend.agents.rag_agent import ABSTENTION, RAGResponse, answer_question
from backend.agents.report_agent import assemble_business_report
from backend.agents.sql_agent import SQLResponse, answer_sql_question
# Re-export the original workflow API for existing graph importers.
from backend.agents.state import (
    Activity, AgentError, Metric, Route, WorkflowResult, WorkflowState,
    _activity, _error, add_steps, merge_activity, merge_errors, merge_tasks,
)
from backend.agents.supervisor import (
    ExecutionPlan, RoutingError, _sql_subtask, fallback_plan, route_question,
)
from backend.security.pii import redact_pii


logger = logging.getLogger(__name__)


class WorkflowBudgetError(RuntimeError):
    """Requested workflow exceeds the finite execution budget."""


def build_graph(
    *,
    router: Callable[..., ExecutionPlan] = route_question,
    sql_runner: Callable[[str], SQLResponse] = answer_sql_question,
    rag_runner: Callable[[str], RAGResponse] = answer_question,
    analytics_runner: Callable = calculate_business_metrics,
    report_runner: Callable = assemble_business_report,
    max_steps: int = 10,
    checkpointer=None,
):
    """Build an acyclic graph; hybrid branches join through an explicit barrier."""
    if max_steps < 2:
        raise ValueError("max_steps must be at least 2.")

    def record(state: WorkflowState, agent: str, action: str, success: bool = True) -> dict:
        if state.get("step_count", 0) >= max_steps:
            raise WorkflowBudgetError("Workflow node budget exhausted.")
        return {
            "step_count": 1,
            "activity_log": [_activity(agent, action, f"{agent} {action}", success)],
            "completed_tasks": [agent],
        }

    def supervisor(state: WorkflowState) -> dict:
        errors = []
        try:
            if state.get("conversation_context"):
                plan = ExecutionPlan.model_validate(router(
                    state["question"], conversation_context=state["conversation_context"],
                ))
            else:
                plan = ExecutionPlan.model_validate(router(state["question"]))
        except RoutingError as exc:
            plan = fallback_plan(state["question"])
            errors.append(_error(
                "supervisor", exc.category,
                "Structured routing failed; safe clarification fallback used.",
            ))
        except ValidationError:
            plan = fallback_plan(state["question"])
            errors.append(_error(
                "supervisor", "invalid_plan",
                "Structured routing returned a plan that failed schema validation.",
            ))
        except Exception:
            plan = fallback_plan(state["question"])
            errors.append(_error(
                "supervisor", "internal",
                "An internal routing component failed; safe clarification fallback used.",
            ))
        required_steps = 2 + len(plan.tasks()) + (
            1 if plan.sql_task and plan.rag_task else 0
        )
        logger.info("agent=supervisor route=%s planned_specialists=%s", plan.route, ",".join(plan.tasks()))
        if required_steps > max_steps:
            errors.append(_error("supervisor", "budget", "Plan exceeds the configured node budget."))
            plan = ExecutionPlan(
                route="clarification",
                clarification_question=(
                    "This request exceeds the configured workflow limit. Please narrow its "
                    "scope or ask for fewer analysis steps."
                ),
            )
        if plan.route == "unsupported" and not errors:
            errors.append(_error(
                "supervisor", "unsupported", "Question is unsupported or no safe plan is available."
            ))
        if plan.route == "refusal" and not errors:
            errors.append(_error(
                "supervisor", plan.refusal_kind or "policy",
                "Request was refused by the configured privacy/read-only policy.",
            ))
        return {
            **record(state, "supervisor", "plan", not errors),
            "plan": plan.model_dump(), "route": plan.route,
            "pending_tasks": plan.tasks(), "errors": errors,
        }

    def sql_node(state: WorkflowState) -> dict:
        result = None
        errors = []
        try:
            response = sql_runner(_sql_subtask(ExecutionPlan.model_validate(state["plan"])))
            rows = response.result.rows if response.result else []
            result = {
                "sql": response.generated_sql,
                "columns": response.result.columns if response.result else [],
                "rows": deepcopy(rows), "row_count": len(rows),
                "row_limit": response.result.row_limit if response.result else 0,
                "attempts": response.attempts, "error": response.error,
                "error_category": response.error_category,
            }
            if response.error or response.result is None:
                errors.append(_error("sql", response.error_category or "empty", (
                    "SQL agent failed; no database results are available."
                )))
        except Exception:
            errors.append(_error("sql", "execution", "SQL agent could not complete its guarded query."))
        return {
            **record(state, "sql", "query", not errors),
            "sql_result": result, "errors": errors,
        }

    def rag_node(state: WorkflowState) -> dict:
        result = None
        errors = []
        try:
            subtask = state["plan"]["rag_task"]
            if state["plan"]["sql_task"]:
                subtask = (
                    f"Qualitative topic: {subtask}\n"
                    "Use only overall themes in retrieved evidence. Ignore any request "
                    "to select reviews based on another branch's results. "
                    "These reviews have NO verified link to the SQL "
                    "ranking or product categories. Do not claim category-specific evidence, "
                    "a representative sample, population frequencies or causal relationships. "
                    "State that this is only retrieved qualitative evidence."
                )
            response = rag_runner(subtask)
            insufficient = (
                not response.sources or not any(source.get("text") for source in response.sources)
                or response.answer.startswith(ABSTENTION)
            )
            result = {
                "answer": response.answer, "sources": deepcopy(response.sources),
                "citations": deepcopy(response.citations),
                "error": "Insufficient retrieved evidence." if insufficient else None,
            }
            if insufficient:
                errors.append(_error("rag", "insufficient", "Retrieved evidence is insufficient."))
        except Exception:
            errors.append(_error("rag", "retrieval", "RAG agent could not retrieve or generate evidence."))
        return {
            **record(state, "rag", "retrieve", not errors),
            "rag_result": result, "errors": errors,
        }

    def join(state: WorkflowState) -> dict:
        return record(state, "join", "synchronize")

    def analytics_node(state: WorkflowState) -> dict:
        try:
            result = analytics_runner(
                deepcopy(state.get("sql_result")), deepcopy(state.get("rag_result")),
                state["plan"]["metric"],
            )
            sufficient = bool(result.get("metrics"))
            errors = [] if sufficient else [_error(
                "analytics", "insufficient", "Required data for deterministic metrics is unavailable."
            )]
        except Exception:
            result = None
            errors = [_error("analytics", "calculation", "Deterministic analytics could not complete.")]
        return {
            **record(state, "analytics", "calculate", not errors),
            "analytics_result": result, "errors": errors,
        }

    def report_node(state: WorkflowState) -> dict:
        try:
            result = report_runner(
                state["question"], deepcopy(state.get("sql_result")),
                deepcopy(state.get("rag_result")), deepcopy(state.get("analytics_result")),
                deepcopy(state.get("errors", [])),
            )
            errors = []
        except Exception:
            result = None
            errors = [_error("report", "assembly", "Report could not be assembled from the evidence.")]
        return {
            **record(state, "report", "assemble", not errors),
            "report_result": result, "errors": errors,
        }

    def finalize(state: WorkflowState) -> dict:
        answer = assemble_final_answer(state)
        sql, rag = state.get("sql_result"), state.get("rag_result")
        evidence_success = any(item and not item.get("error") for item in (sql, rag))
        return {
            **record(state, "finalize", "summarize", evidence_success and not state.get("errors", [])),
            **answer,
        }

    def choose_evidence(state: WorkflowState):
        plan = state["plan"]
        if plan["sql_task"] and plan["rag_task"]:
            return "parallel"
        if plan["sql_task"]:
            return "sql"
        if plan["rag_task"]:
            return "rag"
        return "finalize"

    def choose_downstream(state: WorkflowState):
        if state["plan"]["analytics"]:
            return "analytics"
        return "report" if state["plan"]["report"] else "finalize"

    graph = StateGraph(WorkflowState)
    for name, node in (
        ("supervisor", supervisor), ("sql", sql_node), ("rag", rag_node),
        ("hybrid_sql", sql_node), ("hybrid_rag", rag_node), ("join", join),
        ("analytics", analytics_node), ("report", report_node), ("finalize", finalize),
    ):
        graph.add_node(name, node)
    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges("supervisor", choose_evidence, {
        "parallel": "fan_out", "sql": "sql", "rag": "rag", "finalize": "finalize",
    })
    # A no-work dispatch node makes the parallel synchronization barrier explicit.
    graph.add_node("fan_out", lambda state: {})
    graph.add_edge("fan_out", "hybrid_sql")
    graph.add_edge("fan_out", "hybrid_rag")
    graph.add_edge(["hybrid_sql", "hybrid_rag"], "join")
    for name in ("sql", "rag", "join"):
        graph.add_conditional_edges(name, choose_downstream, {
            "analytics": "analytics", "report": "report", "finalize": "finalize",
        })
    graph.add_conditional_edges(
        "analytics", lambda state: "report" if state["plan"]["report"] else "finalize",
        {"report": "report", "finalize": "finalize"},
    )
    graph.add_edge("report", "finalize")
    graph.add_edge("finalize", END)
    return graph.compile(checkpointer=checkpointer)


def run_workflow(
    question: str, *, request_id: str | None = None, max_steps: int = 10,
    recursion_limit: int = 12, router: Callable = route_question,
    sql_runner: Callable = answer_sql_question, rag_runner: Callable = answer_question,
    analytics_runner: Callable = calculate_business_metrics,
    report_runner: Callable = assemble_business_report,
    conversation_context: str = "",
    checkpointer=None,
    thread_id: str | None = None,
) -> WorkflowResult:
    """Run one isolated workflow turn, optionally resuming a durable conversation thread."""
    if not isinstance(question, str) or not question.strip() or len(question) > 4000:
        raise ValueError("Question must be non-empty and at most 4,000 characters.")
    question = redact_pii(question)
    conversation_context = redact_pii(conversation_context)
    if recursion_limit <= 0:
        raise ValueError("recursion_limit must be positive.")
    if bool(thread_id) != bool(checkpointer):
        raise ValueError("A thread_id and checkpointer must be supplied together.")
    initial: WorkflowState = {
        "question": question, "conversation_context": conversation_context,
        "request_id": request_id or str(uuid4()), "plan": {}, "route": "unsupported",
        "completed_tasks": [], "sql_result": None, "rag_result": None,
        "analytics_result": None, "report_result": None, "final_answer": "",
        "errors": [], "activity_log": [],
        "step_count": 0, "pending_tasks": [], "partial_success": False,
    }
    latest = deepcopy(initial)
    if checkpointer is not None:
        initial["completed_tasks"] = Overwrite([])
        initial["errors"] = Overwrite([])
        initial["activity_log"] = Overwrite([])
        initial["step_count"] = Overwrite(0)
    graph = build_graph(
        router=router, sql_runner=sql_runner, rag_runner=rag_runner,
        analytics_runner=analytics_runner, report_runner=report_runner,
        max_steps=max_steps, checkpointer=checkpointer,
    )
    graph_config = {"recursion_limit": recursion_limit}
    if thread_id is not None:
        graph_config["configurable"] = {"thread_id": thread_id}
    try:
        for state in graph.stream(initial, graph_config, stream_mode="values"):
            latest = state
    except (GraphRecursionError, WorkflowBudgetError):
        latest = {
            **latest,
            "errors": merge_errors(latest.get("errors", []), [
                _error("supervisor", "budget", "Workflow step or recursion budget exhausted.")
            ]),
        }
        sql, rag = latest.get("sql_result"), latest.get("rag_result")
        latest["partial_success"] = bool(any(item and not item.get("error") for item in (sql, rag)))
        latest["final_answer"] = (
            "PARTIAL ANSWER: execution budget exhausted; completed evidence is retained."
            if latest["partial_success"] else "Execution budget exhausted before an answer was available."
        )
        latest["pending_tasks"] = [
            task for task in latest.get("pending_tasks", [])
            if task not in latest.get("completed_tasks", [])
        ]
    sql = latest.get("sql_result") or {}
    rag = latest.get("rag_result") or {}
    analytics = latest.get("analytics_result") or {}
    return WorkflowResult(
        question=question, request_id=initial["request_id"],
        route=latest.get("route", "unsupported"), plan=latest.get("plan", {}),
        final_answer=latest.get("final_answer", "No answer available."),
        sql=sql.get("sql"), sql_columns=sql.get("columns", []), sql_rows=sql.get("rows", []),
        sql_row_limit=sql.get("row_limit"),
        rag_sources=rag.get("sources", []), metrics=analytics.get("metrics", {}),
        report=latest.get("report_result"), errors=latest.get("errors", []),
        activity_log=latest.get("activity_log", []),
        partial_success=latest.get("partial_success", False),
        agents_executed=[task for task in latest.get("completed_tasks", [])
                         if task in ("sql", "rag", "analytics", "report")],
        pending_tasks=latest.get("pending_tasks", []), step_count=latest.get("step_count", 0),
    )
