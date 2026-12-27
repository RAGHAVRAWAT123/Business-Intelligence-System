"""Frontend validation of existing wire contracts without importing backend agents."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class WireModel(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True, allow_inf_nan=False)


class Health(WireModel):
    status: Literal["ok"]
    service: str


class Ready(WireModel):
    status: Literal["ready", "unavailable"]
    checks: dict[str, bool]
    memory_enabled: bool = False


class ConversationSummary(WireModel):
    conversation_id: str
    created_at: str
    updated_at: str
    expires_at: str
    turn_count: int = Field(ge=0)


class ConversationTurn(WireModel):
    request_id: str
    question: str
    answer: str
    route: str
    citations: list[dict[str, str]]
    evidence: dict[str, Any]
    created_at: str


class ConversationHistory(ConversationSummary):
    turns: list[ConversationTurn]


class ConversationList(WireModel):
    conversations: list[ConversationSummary]


class ConversationDeleted(WireModel):
    deleted: bool


class Citation(WireModel):
    citation_id: str
    citation: str


class Source(Citation):
    id: str
    text: str
    metadata: dict[str, Any]
    score: float | int | None = None
    english_text: str | None = None


class AgentError(WireModel):
    agent: str
    category: str
    message: str


class Activity(WireModel):
    timestamp: str
    agent: str
    action: str
    description: str
    success: bool


class SQLResult(WireModel):
    request_id: str
    question: str
    generated_sql: str | None
    columns: list[str]
    rows: list[list[Any]]
    row_limit: int | None
    attempts: int
    error: str | None
    error_category: str | None

    @model_validator(mode="after")
    def table_shape(self):
        validate_table(self.columns, self.rows)
        return self


def validate_table(columns: list[str], rows: list[list[Any]]) -> None:
    if len(set(columns)) != len(columns) or any(len(row) != len(columns) for row in rows):
        raise ValueError("SQL rows do not match distinct result columns.")
    if any(isinstance(cell, (dict, list)) for row in rows for cell in row):
        raise ValueError("SQL cells must be scalar values.")


class RAGResult(WireModel):
    request_id: str
    question: str
    answer: str
    sources: list[Source]
    citations: list[Citation]
    insufficient_evidence: bool


class Report(WireModel):
    title: str
    executive_summary: str
    key_metrics: dict[str, Any]
    major_findings: dict[str, list[str]]
    supporting_evidence: dict[str, Any]
    recommendations: list[str]
    limitations: list[str]


class Workflow(WireModel):
    request_id: str
    question: str
    route: Literal[
        "sql", "rag", "analytics", "report", "hybrid", "clarification",
        "refusal", "unsupported",
    ]
    plan: dict[str, Any]
    final_answer: str
    agents_executed: list[str]
    sql: str | None
    sql_columns: list[str]
    sql_rows: list[list[Any]]
    sql_row_limit: int | None = None
    rag_sources: list[Source]
    citations: list[Citation]
    metrics: dict[str, Any]
    report: Report | None
    activity_log: list[Activity]
    errors: list[AgentError]
    partial_success: bool
    pending_tasks: list[str]
    step_count: int = Field(ge=0)
    conversation_id: str | None = None

    @model_validator(mode="after")
    def table_shape(self):
        validate_table(self.sql_columns, self.sql_rows)
        return self
