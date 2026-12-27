"""Local MCP stdio adapter for InsightFlow business questions.

The stdio transport is intended for a trusted, same-user local process boundary.
It does not expose HTTP endpoints or authenticate MCP calls with API headers or
command-line secrets; deployments requiring remote access should use the
authenticated API instead.
"""

from contextlib import asynccontextmanager, redirect_stdout
from dataclasses import replace
from importlib import import_module
import json
import logging
import sys
from typing import Annotated, Any
from uuid import uuid4

from mcp.server.fastmcp import FastMCP
from mcp.types import CallToolResult, TextContent
from pydantic import Field, ValidationError

from backend.config import APISettings, get_api_settings
from backend.api.models import QuestionRequest
from backend.services.business_service import BusinessService, ServiceError
from backend.services.request_executor import RequestExecutor


logger = logging.getLogger(__name__)
_TOOLS = {"ask_business_question", "ask_safe_sql_question", "search_customer_feedback"}
QuestionArgument = Annotated[
    str, Field(strict=True, min_length=1, max_length=4000,
               description="A natural-language business question, not executable SQL."),
]


def _result(body: dict[str, Any], *, is_error: bool = False) -> CallToolResult:
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(body, ensure_ascii=True))],
        structuredContent=body, isError=is_error,
    )


def _error(category: str, message: str, request_id: str | None = None) -> CallToolResult:
    body: dict[str, Any] = {"error": {"category": category, "message": message}}
    if request_id is not None:
        body["request_id"] = request_id
    return _result(body, is_error=True)


class _ValidatedMCP(FastMCP):
    """Validate before SDK argument coercion or diagnostics can echo user input."""

    async def call_tool(self, name: str, arguments: dict[str, Any]):
        if name not in _TOOLS:
            return _error("unsupported", "This tool is not available.")
        try:
            QuestionRequest.model_validate(arguments)
        except ValidationError:
            return _error(
                "validation",
                "Provide only a nonempty question string of at most 4,000 characters.",
            )
        try:
            return await super().call_tool(name, arguments)
        except Exception:
            logger.error("mcp_tool=%s category=internal", name)
            return _error("internal", "The request could not be completed.")


def create_mcp(
    settings: APISettings | None = None,
    service: BusinessService | None = None,
) -> FastMCP:
    """Create the stdio MCP server and its bounded shared-service executor."""
    resolved_settings = settings if settings is not None else get_api_settings()
    owns_service = service is None
    business_service = service if service is not None else BusinessService(
        replace(resolved_settings, agent_tool_mode="direct")
    )
    executor = RequestExecutor(resolved_settings)

    @asynccontextmanager
    async def lifespan(_server: FastMCP):
        try:
            yield {}
        finally:
            executor.close()
            if owns_service:
                business_service.close()

    server = _ValidatedMCP(
        name="InsightFlow",
        instructions=(
            "Answer business questions, run guarded SQL questions, and search customer "
            "feedback. Each tool accepts one question and returns JSON."
        ),
        lifespan=lifespan,
    )

    async def invoke(method_name: str, question: str) -> CallToolResult:
        request = QuestionRequest(question=question)
        request_id = str(uuid4())
        try:
            method = getattr(business_service, method_name)
            response = await executor.execute(
                lambda: method(request, request_id)
            )
            return _result(response.model_dump(mode="json"))
        except ServiceError as exc:
            logger.warning("request_id=%s mcp_tool=%s category=%s", request_id, method_name, exc.category)
            return _error(exc.category, exc.message, request_id)
        except Exception:
            logger.error("request_id=%s mcp_tool=%s category=internal", request_id, method_name)
            return _error("internal", "The request could not be completed.", request_id)

    @server.tool(
        description="Ask a natural-language business question via the existing guarded workflow.",
        structured_output=False,
    )
    async def ask_business_question(question: QuestionArgument) -> CallToolResult:
        return await invoke("query", question)

    @server.tool(
        description="Ask a natural-language analytics question via the guarded SQL agent. "
                    "This is not a raw SQL execution tool.",
        structured_output=False,
    )
    async def ask_safe_sql_question(question: QuestionArgument) -> CallToolResult:
        return await invoke("sql", question)

    @server.tool(
        description="Ask a natural-language feedback question and retrieve cited RAG evidence.",
        structured_output=False,
    )
    async def search_customer_feedback(question: QuestionArgument) -> CallToolResult:
        return await invoke("rag", question)

    return server


def _initialize_native_dependencies() -> None:
    if sys.platform == "win32":
        # First NumPy/SciPy DLL imports can stall in workers after stdio readers start.
        # Import the package on the main thread; model loading stays lazy.
        with redirect_stdout(sys.stderr):
            import_module("sentence_transformers")


def main() -> None:
    server = create_mcp()
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        _initialize_native_dependencies()
    except ImportError:
        raise SystemExit("MCP embedding dependencies unavailable. Install requirements.txt.") from None
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
