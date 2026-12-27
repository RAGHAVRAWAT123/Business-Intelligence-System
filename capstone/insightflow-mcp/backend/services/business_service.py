"""Thin transport adapters around the existing workflow and guarded agents."""

import logging
from uuid import UUID

import psycopg

from backend.agents.graph import run_workflow
from backend.agents.mcp_client import MCPAgentClient, MCPClientError
from backend.agents.rag_agent import ABSTENTION, RAGError, answer_question
from backend.agents.sql_agent import answer_sql_question
from backend.config import APISettings, get_groq_settings, get_pinecone_settings, get_sql_settings
from backend.database import DatabaseConnectionError
from backend.api.models import QuestionRequest, QueryRequest, QueryResponse, RAGAPIResponse, SQLAPIResponse
from backend.rag.pinecone_store import PineconeStoreError
from backend.rag.embeddings import EmbeddingError
from backend.services.conversation_memory import (
    ConversationLimitReached,
    ConversationMemory,
    ConversationMemoryError,
    ConversationNotFound,
    LOCAL_OWNER_ID,
    MemoryUnavailable,
)


logger = logging.getLogger(__name__)


class ServiceError(RuntimeError):
    """Public transport error with a safe message, never a raw provider exception."""

    def __init__(self, status_code: int, category: str, message: str):
        super().__init__(message)
        self.status_code = status_code
        self.category = category
        self.message = message


class _ResponseError(ConversationMemoryError):
    """Carry a response failure through the memory lock without relabeling it."""

    def __init__(self, error: ServiceError):
        super().__init__(error.message)
        self.error = error


def _configuration(*providers) -> None:
    try:
        for provider in providers:
            provider()
    except ValueError as exc:
        raise ServiceError(
            503, "configuration", "Required service configuration is unavailable."
        ) from exc


class BusinessService:
    def __init__(
        self,
        settings: APISettings,
        memory_store: ConversationMemory | None = None,
        mcp_client: MCPAgentClient | None = None,
    ):
        self.settings = settings
        self.memory_store = memory_store
        self.mcp_client = (
            mcp_client
            if mcp_client is not None
            else MCPAgentClient(settings.request_timeout_seconds)
            if settings.agent_tool_mode == "mcp"
            else None
        )

    def _workflow_runners(self) -> dict:
        if self.mcp_client is None:
            return {}
        return {
            "sql_runner": self.mcp_client.mcp_sql_runner,
            "rag_runner": self.mcp_client.mcp_rag_runner,
        }

    def close(self) -> None:
        if self.mcp_client is not None:
            self.mcp_client.close()

    def query(
        self, request: QuestionRequest | QueryRequest, request_id: str,
    ) -> QueryResponse:
        _configuration(get_groq_settings)
        conversation_id = getattr(request, "conversation_id", None)
        if self.memory_store is None:
            if conversation_id is not None:
                raise ServiceError(
                    503, "configuration", "Conversation memory is not enabled."
                )
            result = run_workflow(
                request.question, request_id=request_id, max_steps=self.settings.max_steps,
                recursion_limit=self.settings.recursion_limit,
                **self._workflow_runners(),
            )
            return self._query_response(result, None)
        else:
            conversation_id = conversation_id or self._create_conversation()
            if isinstance(conversation_id, str):
                conversation_id = UUID(conversation_id)
            try:
                with self.memory_store.lock(conversation_id):
                    conversation = self.memory_store.require_conversation(
                        conversation_id, LOCAL_OWNER_ID,
                    )
                    if conversation["turn_count"] >= self.memory_store.settings.max_turns:
                        raise ConversationLimitReached(
                            "This conversation reached its turn limit; start a new conversation."
                        )
                    context = self.memory_store.format_context(conversation["history"])
                    result = run_workflow(
                        request.question,
                        request_id=request_id,
                        max_steps=self.settings.max_steps,
                        recursion_limit=self.settings.recursion_limit,
                        conversation_context=context,
                        checkpointer=self.memory_store.checkpointer,
                        thread_id=str(conversation_id),
                        **self._workflow_runners(),
                    )
                    try:
                        response = self._query_response(result, conversation_id)
                    except ServiceError as exc:
                        raise _ResponseError(exc) from exc
                    self.memory_store.append_turn(
                        conversation_id, request.question, response, LOCAL_OWNER_ID,
                    )
                    return response
            except _ResponseError as exc:
                raise exc.error from None
            except ConversationNotFound as exc:
                raise ServiceError(404, "conversation", exc.args[0]) from exc
            except ConversationLimitReached as exc:
                raise ServiceError(409, "conversation_limit", exc.args[0]) from exc
            except (ConversationMemoryError, psycopg.Error) as exc:
                logger.warning("request_id=%s memory_status=unavailable", request_id)
                raise ServiceError(
                    503, "dependency", "Conversation memory is unavailable."
                ) from exc

    def _query_response(self, result, conversation_id) -> QueryResponse:
        # Valid partial answers and unsupported questions retain workflow semantics.
        if not result.sql_rows and not result.rag_sources and result.errors:
            categories = {error["category"] for error in result.errors}
            if "invalid_plan" in categories:
                raise ServiceError(
                    502, "invalid_plan",
                    "The Supervisor could not produce a valid workflow plan. Please retry "
                    "or restate the business scope; this does not mean the request is unsupported.",
                )
            if "configuration" in categories:
                raise ServiceError(
                    503, "configuration", "Supervisor provider configuration is unavailable."
                )
            provider_temporary = {
                "provider", "provider_rate_limit", "provider_outage",
                "provider_timeout", "provider_network",
            } & categories
            if provider_temporary:
                category = sorted(provider_temporary)[0]
                message = {
                    "provider_rate_limit": "The Supervisor provider is rate limiting requests. Please retry shortly.",
                    "provider_outage": "The Supervisor provider is temporarily unavailable.",
                    "provider_timeout": "The Supervisor provider did not respond before its timeout.",
                    "provider_network": "The application could not connect to the Supervisor provider.",
                    "provider": "The Supervisor provider is temporarily unavailable.",
                }[category]
                raise ServiceError(
                    503, category, message,
                )
            provider_permanent = {
                "provider_authentication", "provider_request",
            } & categories
            if provider_permanent:
                category = sorted(provider_permanent)[0]
                message = (
                    "The Supervisor provider rejected the application credentials."
                    if category == "provider_authentication"
                    else "The Supervisor provider rejected the planning request."
                )
                raise ServiceError(502, category, message)
            if "internal" in categories or "routing" in categories:
                raise ServiceError(
                    500, "internal", "An internal workflow component could not complete."
                )
            if any(error["category"] in {
                "connection", "configuration", "generation", "role", "schema", "retrieval",
            } for error in result.errors):
                raise ServiceError(503, "dependency", "A required business service is unavailable.")
            if any(error["category"] in {"execution", "calculation", "assembly"} for error in result.errors):
                raise ServiceError(500, "internal", "A business component could not complete.")
        citations = [
            {"citation_id": source["citation_id"], "citation": source["citation"]}
            for source in result.rag_sources
        ]
        return QueryResponse(
            **result.model_dump(), citations=citations,
            conversation_id=conversation_id if self.memory_store is not None else None,
        )

    def _create_conversation(self) -> UUID:
        return self.create_conversation()["conversation_id"]

    def create_conversation(self) -> dict:
        row = self._conversation_operation(
            lambda store: store.create_conversation(LOCAL_OWNER_ID)
        )
        return {key: value for key, value in row.items() if key != "history"}

    def list_conversations(self) -> list[dict]:
        return self._conversation_operation(
            lambda store: [
                {key: value for key, value in row.items() if key != "history"}
                for row in store.list_conversations(LOCAL_OWNER_ID)
            ]
        )

    def get_conversation(self, conversation_id: UUID) -> dict:
        def get(store):
            with store.lock(conversation_id):
                return store.get_conversation(conversation_id, LOCAL_OWNER_ID)

        return self._conversation_operation(get)

    def delete_conversation(self, conversation_id: UUID) -> None:
        self._conversation_operation(
            lambda store: store.delete_conversation(conversation_id, LOCAL_OWNER_ID)
        )

    def _conversation_operation(self, operation):
        if self.memory_store is None:
            raise ServiceError(503, "configuration", "Conversation memory is not enabled.")
        try:
            return operation(self.memory_store)
        except ConversationNotFound as exc:
            raise ServiceError(404, "conversation", exc.args[0]) from exc
        except ConversationLimitReached as exc:
            raise ServiceError(409, "conversation_limit", exc.args[0]) from exc
        except ConversationMemoryError as exc:
            logger.warning("memory_status=unavailable operation=conversation")
            raise ServiceError(
                503, "dependency", "Conversation memory is unavailable."
            ) from exc

    def sql(self, request: QuestionRequest, request_id: str) -> SQLAPIResponse:
        _configuration(get_groq_settings, get_sql_settings)
        try:
            response = (
                self.mcp_client.mcp_sql_runner(request.question)
                if self.mcp_client is not None else answer_sql_question(request.question)
            )
        except MCPClientError as exc:
            raise ServiceError(503, "mcp", "The guarded SQL MCP service is unavailable.") from exc
        if response.error_category in {"connection", "configuration", "generation", "role", "schema"}:
            raise ServiceError(503, "dependency", "The guarded SQL service is unavailable.")
        safe_error = response.error if response.error_category == "privacy" else (
            f"SQL request could not complete ({response.error_category or 'query'})."
            if response.error else None
        )
        return SQLAPIResponse(
            request_id=request_id, question=response.question, generated_sql=response.generated_sql,
            columns=response.result.columns if response.result else [],
            rows=response.result.rows if response.result else [],
            row_limit=response.result.row_limit if response.result else None,
            attempts=response.attempts, error=safe_error, error_category=response.error_category,
        )

    def rag(self, request: QuestionRequest, request_id: str) -> RAGAPIResponse:
        _configuration(get_groq_settings, get_pinecone_settings)
        try:
            response = (
                self.mcp_client.mcp_rag_runner(request.question)
                if self.mcp_client is not None else answer_question(request.question)
            )
        except MCPClientError as exc:
            raise ServiceError(
                503, "mcp", "The feedback MCP service is unavailable."
            ) from exc
        except (RAGError, PineconeStoreError, EmbeddingError, DatabaseConnectionError) as exc:
            raise ServiceError(503, "dependency", "The feedback service is unavailable.") from exc
        return RAGAPIResponse(
            request_id=request_id, question=request.question, answer=response.answer,
            sources=response.sources, citations=response.citations,
            insufficient_evidence=(
                not response.sources or response.answer.startswith(ABSTENTION)
            ),
        )
