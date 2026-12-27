"""Synchronous LangGraph adapters backed by one persistent stdio MCP session."""

import asyncio
from contextlib import AsyncExitStack
from concurrent.futures import TimeoutError as FutureTimeoutError
from datetime import timedelta
import logging
import math
import os
from pathlib import Path
import re
import sys
from threading import Event, Lock, Thread
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import CallToolResult

from backend.agents.rag_agent import ABSTENTION, RAGResponse
from backend.agents.sql_agent import SQLResponse
from backend.security.pii import redact_pii
from backend.services.sql_service import QueryResult


logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
_STARTUP_TIMEOUT_SECONDS = 60
_SHUTDOWN_TIMEOUT_SECONDS = 5
_ERROR_CATEGORY = re.compile(r"^[a-z][a-z0-9_]{0,39}$")


class MCPClientError(RuntimeError):
    """A safe MCP transport, protocol, or response validation failure."""


class MCPToolError(MCPClientError):
    """The MCP server returned an error result for a tool call."""

    def __init__(self, category: str):
        self.category = category
        super().__init__(f"MCP tool call failed ({category}).")


def _validate_result(result: Any, tool_name: str) -> dict[str, Any]:
    if not isinstance(result, CallToolResult):
        raise MCPClientError("MCP server returned an invalid tool result.")
    if result.isError:
        body = result.structuredContent
        error = body.get("error") if isinstance(body, dict) else None
        category = error.get("category") if isinstance(error, dict) else None
        if not isinstance(category, str) or not _ERROR_CATEGORY.fullmatch(category):
            category = "tool_error"
        raise MCPToolError(category)
    body = result.structuredContent
    if not isinstance(body, dict):
        raise MCPClientError(f"MCP tool {tool_name} returned no structured response.")
    return body


def _expect_question(body: dict[str, Any], question: str, tool_name: str) -> None:
    if body.get("question") != question:
        raise MCPClientError(f"MCP tool {tool_name} returned an invalid question.")


def _parse_sql_response(result: Any, question: str) -> SQLResponse:
    body = _validate_result(result, "ask_safe_sql_question")
    response_question = redact_pii(question)
    _expect_question(body, response_question, "ask_safe_sql_question")
    sql = body.get("generated_sql")
    columns = body.get("columns")
    rows = body.get("rows")
    row_limit = body.get("row_limit")
    attempts = body.get("attempts")
    error = body.get("error")
    error_category = body.get("error_category")

    if sql is not None and not isinstance(sql, str):
        raise MCPClientError("MCP SQL response contains an invalid query.")
    if (
        not isinstance(columns, list) or not all(isinstance(column, str) for column in columns)
        or not isinstance(rows, list)
    ):
        raise MCPClientError("MCP SQL response contains invalid result columns or rows.")
    if (
        not isinstance(attempts, int) or isinstance(attempts, bool) or attempts < 0
        or (row_limit is not None and (
            not isinstance(row_limit, int) or isinstance(row_limit, bool) or row_limit < 0
        ))
    ):
        raise MCPClientError("MCP SQL response contains invalid execution limits.")
    if error is not None and (not isinstance(error, str) or not error.strip()):
        raise MCPClientError("MCP SQL response contains an invalid error.")
    if error_category is not None and (
        not isinstance(error_category, str) or not _ERROR_CATEGORY.fullmatch(error_category)
    ):
        raise MCPClientError("MCP SQL response contains an invalid error category.")
    if (error is None) != (error_category is None):
        raise MCPClientError("MCP SQL response contains inconsistent error details.")

    converted_rows: list[tuple[Any, ...]] = []
    for row in rows:
        if not isinstance(row, list) or len(row) != len(columns):
            raise MCPClientError("MCP SQL response contains a malformed result row.")
        if any(
            value is not None
            and not isinstance(value, (str, int, float, bool))
            for value in row
        ):
            raise MCPClientError("MCP SQL response contains an unsupported result value.")
        if any(isinstance(value, float) and not math.isfinite(value) for value in row):
            raise MCPClientError("MCP SQL response contains a non-finite result value.")
        converted_rows.append(tuple(row))

    if error is not None:
        if rows or columns or row_limit is not None:
            raise MCPClientError("MCP SQL error response unexpectedly contains results.")
        return SQLResponse(response_question, sql, None, error, error_category, attempts)
    if sql is None or row_limit is None or attempts < 1:
        raise MCPClientError("MCP SQL response is missing required query results.")
    return SQLResponse(
        response_question,
        sql,
        QueryResult(columns, converted_rows, row_limit),
        None,
        None,
        attempts,
    )


def _parse_rag_response(result: Any, question: str) -> RAGResponse:
    body = _validate_result(result, "search_customer_feedback")
    _expect_question(body, question, "search_customer_feedback")
    answer = body.get("answer")
    sources = body.get("sources")
    citations = body.get("citations")
    insufficient = body.get("insufficient_evidence")
    if (
        not isinstance(answer, str) or not answer.strip()
        or not isinstance(sources, list) or not isinstance(citations, list)
        or not isinstance(insufficient, bool)
    ):
        raise MCPClientError("MCP RAG response contains invalid evidence.")

    source_citations: set[tuple[str, str]] = set()
    for source in sources:
        if not isinstance(source, dict):
            raise MCPClientError("MCP RAG response contains a malformed source.")
        label, citation, text = (
            source.get("citation_id"), source.get("citation"), source.get("text")
        )
        if not all(isinstance(value, str) and value for value in (label, citation)):
            raise MCPClientError("MCP RAG source is missing its citation.")
        if not isinstance(text, str):
            raise MCPClientError("MCP RAG source is missing its evidence text.")
        pair = (label, citation)
        if pair in source_citations:
            raise MCPClientError("MCP RAG response contains duplicate citations.")
        source_citations.add(pair)

    response_citations: set[tuple[str, str]] = set()
    for citation in citations:
        if not isinstance(citation, dict):
            raise MCPClientError("MCP RAG response contains a malformed citation.")
        label, reference = citation.get("citation_id"), citation.get("citation")
        if not all(isinstance(value, str) and value for value in (label, reference)):
            raise MCPClientError("MCP RAG response contains an invalid citation.")
        pair = (label, reference)
        if pair in response_citations or pair not in source_citations:
            raise MCPClientError("MCP RAG response contains an unsupported citation.")
        response_citations.add(pair)
    if response_citations != source_citations:
        raise MCPClientError("MCP RAG response omitted source citations.")

    if insufficient != (not sources or answer.startswith(ABSTENTION)):
        raise MCPClientError("MCP RAG response contains inconsistent evidence status.")
    return RAGResponse(answer, citations, sources)


class MCPAgentClient:
    """Own an MCP stdio subprocess and session on a dedicated asyncio event loop."""

    def __init__(
        self,
        timeout_seconds: int = 120,
        *,
        server_command: str | None = None,
        server_args: list[str] | None = None,
        server_cwd: str | Path = PROJECT_ROOT,
    ):
        if timeout_seconds <= 0:
            raise ValueError("MCP timeout must be positive.")
        self.timeout_seconds = timeout_seconds
        environment = os.environ.copy()
        # The child serves guarded SQL/RAG tools; its business workflow must stay direct.
        environment["AGENT_TOOL_MODE"] = "direct"
        self._parameters = StdioServerParameters(
            command=server_command or sys.executable,
            args=server_args if server_args is not None else ["-m", "backend.mcp.server"],
            env=environment,
            cwd=str(server_cwd),
        )
        self._state_lock = Lock()
        self._loop_ready = Event()
        self._thread: Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._exit_stack: AsyncExitStack | None = None
        self._session: ClientSession | None = None
        self._closed = False

    def _run_loop(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        self._loop_ready.set()
        try:
            loop.run_forever()
        finally:
            pending = asyncio.all_tasks(loop)
            for task in pending:
                task.cancel()
            if pending:
                loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            loop.close()

    async def _open_session(self) -> None:
        stack = AsyncExitStack()
        try:
            read_stream, write_stream = await stack.enter_async_context(
                stdio_client(self._parameters)
            )
            session = ClientSession(
                read_stream,
                write_stream,
                read_timeout_seconds=timedelta(seconds=30),
            )
            await stack.enter_async_context(session)
            await session.initialize()
        except BaseException:
            await stack.aclose()
            raise
        self._exit_stack = stack
        self._session = session

    async def _close_session(self) -> None:
        stack, self._exit_stack = self._exit_stack, None
        self._session = None
        if stack is not None:
            await stack.aclose()

    def _ensure_session(self) -> asyncio.AbstractEventLoop:
        with self._state_lock:
            if self._closed:
                raise MCPClientError("MCP client has been closed.")
            if self._thread is None:
                self._loop_ready.clear()
                self._thread = Thread(
                    target=self._run_loop, name="insightflow-mcp-client", daemon=True
                )
                self._thread.start()
                if not self._loop_ready.wait(_STARTUP_TIMEOUT_SECONDS):
                    self._closed = True
                    raise MCPClientError("MCP client event loop did not start.")
            loop = self._loop
            if loop is None or not loop.is_running():
                self._stop_locked()
                raise MCPClientError("MCP client event loop is unavailable.")
            if self._session is None:
                try:
                    future = asyncio.run_coroutine_threadsafe(self._open_session(), loop)
                    future.result(timeout=_STARTUP_TIMEOUT_SECONDS)
                except Exception:
                    self._stop_locked()
                    logger.warning("mcp_client status=connection_failed")
                    raise MCPClientError("Could not connect to the MCP server.") from None
            return loop

    async def _invoke(self, name: str, question: str) -> CallToolResult:
        session = self._session
        if session is None:
            raise MCPClientError("MCP session is unavailable.")
        return await session.call_tool(
            name,
            {"question": question},
            read_timeout_seconds=timedelta(seconds=self.timeout_seconds),
        )

    def _call_tool(self, name: str, question: str) -> CallToolResult:
        if not isinstance(question, str) or not question.strip() or len(question) > 4000:
            raise ValueError("Question must be nonempty and at most 4,000 characters.")
        loop = self._ensure_session()
        future = asyncio.run_coroutine_threadsafe(self._invoke(name, question), loop)
        try:
            result = future.result(timeout=self.timeout_seconds + 5)
        except FutureTimeoutError:
            future.cancel()
            self._reset_after_failure()
            logger.warning("mcp_client status=timeout")
            raise MCPClientError("MCP tool call timed out.") from None
        except Exception:
            self._reset_after_failure()
            logger.warning("mcp_client status=transport_failed")
            raise MCPClientError("MCP tool call failed.") from None
        if not isinstance(result, CallToolResult):
            raise MCPClientError("MCP server returned an invalid tool result.")
        return result

    def _reset_after_failure(self) -> None:
        with self._state_lock:
            self._stop_locked()
            if not self._closed:
                self._thread = None
                self._loop = None
                self._loop_ready.clear()

    def _stop_locked(self) -> None:
        loop, thread = self._loop, self._thread
        if loop is not None and loop.is_running():
            try:
                future = asyncio.run_coroutine_threadsafe(self._close_session(), loop)
                future.result(timeout=_SHUTDOWN_TIMEOUT_SECONDS)
            except Exception:
                logger.warning("mcp_client status=cleanup_failed")
            finally:
                loop.call_soon_threadsafe(loop.stop)
                if thread is not None:
                    thread.join(timeout=_SHUTDOWN_TIMEOUT_SECONDS)
                    if thread.is_alive():
                        logger.error("mcp_client status=event_loop_shutdown_timeout")
                        self._thread = thread
                        self._loop = loop
                        raise MCPClientError("MCP client event loop did not shut down.")
        self._session = None
        self._exit_stack = None
        self._loop = None
        self._thread = None

    def mcp_sql_runner(self, question: str) -> SQLResponse:
        """Call the guarded SQL tool and restore the LangGraph SQL response type."""
        return _parse_sql_response(
            self._call_tool("ask_safe_sql_question", question), question
        )

    def mcp_rag_runner(self, question: str) -> RAGResponse:
        """Call the feedback search tool and restore the LangGraph RAG response type."""
        return _parse_rag_response(
            self._call_tool("search_customer_feedback", question), question
        )

    def close(self) -> None:
        """Close the MCP session and its child process, if it was started."""
        with self._state_lock:
            self._closed = True
            self._stop_locked()


def mcp_sql_runner(question: str) -> SQLResponse:
    """Default synchronous SQL adapter for callers that do not own a client."""
    global _default_client
    with _default_client_lock:
        if _default_client is None:
            _default_client = MCPAgentClient()
        client = _default_client
    return client.mcp_sql_runner(question)


def mcp_rag_runner(question: str) -> RAGResponse:
    """Default synchronous RAG adapter for callers that do not own a client."""
    global _default_client
    with _default_client_lock:
        if _default_client is None:
            _default_client = MCPAgentClient()
        client = _default_client
    return client.mcp_rag_runner(question)


_default_client_lock = Lock()
_default_client: MCPAgentClient | None = None
