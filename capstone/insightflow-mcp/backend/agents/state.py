"""Transient workflow contracts, deterministic reducers and activity utilities."""

from copy import deepcopy
from datetime import datetime, timezone
import logging
from typing import Annotated, Any, Literal, TypedDict

from pydantic import BaseModel, ConfigDict


logger = logging.getLogger(__name__)
Route = Literal[
    "sql", "rag", "analytics", "report", "hybrid", "clarification",
    "refusal", "unsupported",
]
Metric = Literal[
    "summary", "revenue_total", "average_order_value", "month_over_month",
    "category_contribution", "rankings",
]
_AGENT_ORDER = ["supervisor", "sql", "rag", "join", "analytics", "report", "finalize"]


class Activity(TypedDict):
    timestamp: str
    agent: str
    action: str
    description: str
    success: bool


class AgentError(TypedDict):
    agent: str
    category: str
    message: str


def merge_tasks(left: list[str], right: list[str]) -> list[str]:
    return sorted(set(left + right), key=lambda task: (
        _AGENT_ORDER.index(task) if task in _AGENT_ORDER else len(_AGENT_ORDER), task
    ))


def merge_errors(left: list[AgentError], right: list[AgentError]) -> list[AgentError]:
    combined = {tuple(sorted(item.items())): deepcopy(item) for item in left + right}
    return sorted(combined.values(), key=lambda item: (item["agent"], item["category"]))


def merge_activity(left: list[Activity], right: list[Activity]) -> list[Activity]:
    def sort_key(item: Activity) -> tuple:
        agent = item["agent"]
        return (
            _AGENT_ORDER.index(agent) if agent in _AGENT_ORDER else len(_AGENT_ORDER),
            item["timestamp"], agent, item["action"], item["description"], item["success"],
        )

    return sorted(deepcopy(left + right), key=sort_key)


def add_steps(left: int, right: int) -> int:
    return left + right


class WorkflowState(TypedDict, total=False):
    question: str
    conversation_context: str
    request_id: str
    plan: dict[str, Any]
    route: Route
    completed_tasks: Annotated[list[str], merge_tasks]
    sql_result: dict[str, Any] | None
    rag_result: dict[str, Any] | None
    analytics_result: dict[str, Any] | None
    report_result: dict[str, Any] | None
    final_answer: str
    errors: Annotated[list[AgentError], merge_errors]
    activity_log: Annotated[list[Activity], merge_activity]
    step_count: Annotated[int, add_steps]
    pending_tasks: list[str]
    partial_success: bool


class WorkflowResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str
    request_id: str
    route: Route
    plan: dict[str, Any]
    final_answer: str
    sql: str | None
    sql_columns: list[str]
    sql_rows: list[tuple[Any, ...]]
    sql_row_limit: int | None = None
    rag_sources: list[dict[str, Any]]
    metrics: dict[str, Any]
    report: dict[str, Any] | None
    activity_log: list[Activity]
    errors: list[AgentError]
    partial_success: bool
    agents_executed: list[str]
    pending_tasks: list[str]
    step_count: int


def _activity(agent: str, action: str, description: str, success: bool = True) -> Activity:
    logger.info("agent=%s action=%s success=%s", agent, action, success)
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "agent": agent, "action": action, "description": description, "success": success,
    }


def _error(agent: str, category: str, message: str) -> AgentError:
    return {"agent": agent, "category": category, "message": message}
