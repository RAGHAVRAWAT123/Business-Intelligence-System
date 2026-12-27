"""Validated transport models; workflow output remains authoritative."""

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_serializer

from backend.agents.state import WorkflowResult


class QuestionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    question: str = Field(min_length=1, max_length=4000)

    @field_validator("question")
    @classmethod
    def meaningful_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Question must contain meaningful text.")
        return value


class QueryResponse(WorkflowResult):
    citations: list[dict[str, Any]] = Field(default_factory=list)
    conversation_id: UUID | None = None

    @model_serializer(mode="wrap")
    def omit_empty_conversation_id(self, handler):
        body = handler(self)
        if self.conversation_id is None:
            body.pop("conversation_id", None)
        return body


class TransportModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class QueryRequest(QuestionRequest):
    conversation_id: str | None = None

    @field_validator("conversation_id")
    @classmethod
    def valid_conversation_id(cls, value: str | None) -> str | None:
        if value is None:
            return value
        try:
            return str(UUID(value))
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("Conversation ID must be a UUID.") from exc


class ConversationSummary(TransportModel):
    conversation_id: UUID
    created_at: datetime
    updated_at: datetime
    expires_at: datetime
    turn_count: int = Field(ge=0)


class ConversationTurn(TransportModel):
    request_id: UUID
    question: str
    answer: str
    route: str
    citations: list[dict[str, str]]
    evidence: dict[str, Any]
    created_at: datetime


class ConversationHistory(ConversationSummary):
    turns: list[ConversationTurn]


class ConversationList(TransportModel):
    conversations: list[ConversationSummary]


class ConversationDeleted(TransportModel):
    deleted: bool = True


class SQLAPIResponse(TransportModel):
    request_id: str
    question: str
    generated_sql: str | None
    columns: list[str]
    rows: list[tuple[Any, ...]]
    row_limit: int | None
    attempts: int
    error: str | None
    error_category: str | None


class RAGAPIResponse(TransportModel):
    request_id: str
    question: str
    answer: str
    sources: list[dict[str, Any]]
    citations: list[dict[str, Any]]
    insufficient_evidence: bool


class ErrorDetail(TransportModel):
    category: str
    message: str


class ErrorResponse(TransportModel):
    request_id: str
    error: ErrorDetail


class HealthResponse(TransportModel):
    status: str = "ok"
    service: str = "insightflow-api"


class ReadyResponse(TransportModel):
    status: str
    checks: dict[str, bool]
    memory_enabled: bool = False
