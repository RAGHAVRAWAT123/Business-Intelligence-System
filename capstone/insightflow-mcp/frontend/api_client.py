"""HTTP transport only: no provider/database calls and no POST retries."""

from dataclasses import dataclass
import re
from time import perf_counter
from typing import TypeVar
from uuid import UUID, uuid4

import httpx
from pydantic import ValidationError

from frontend.config import UISettings
from frontend.contracts import (
    ConversationDeleted, ConversationHistory, ConversationList, ConversationSummary,
    Health, RAGResult, Ready, SQLResult, WireModel, Workflow,
)


class APIClientError(RuntimeError):
    def __init__(self, message: str, category: str, request_id: str | None = None):
        super().__init__(message)
        self.category = category
        self.request_id = request_id


@dataclass(frozen=True)
class BackendStatus:
    ready: bool
    message: str
    checks: dict[str, bool]
    memory_enabled: bool = False


@dataclass
class Reply:
    result: Workflow | SQLResult | RAGResult
    elapsed_seconds: float


_ERRORS = {
    400: "The backend rejected the request. Review your question.",
    401: "API authentication failed. Ask the operator to configure the shared API key.",
    403: "You do not have access to this operation.",
    404: "The conversation was not found or has expired.",
    409: "The conversation reached a configured limit.",
    422: "Use a nonblank question of at most 4,000 characters.",
    429: "The backend is busy. Wait for active work to finish before submitting again.",
    500: "The backend encountered an error. Share the request ID with the operator.",
    503: "A backend dependency is unavailable. Check readiness and try again later.",
    504: "The backend deadline expired. Work may still be running; do not immediately resubmit.",
}
_UNSAFE_ERROR_DETAIL = re.compile(
    r"(?i)private|credential|traceback|exception|"
    r"(api[_ -]?key|password|secret|token)\s*[:=]|"
    r"file\s+\".*\",\s*line\s+\d+"
)
T = TypeVar("T", bound=WireModel)


def _http_error_message(response: httpx.Response, allow_detail: bool = True) -> str:
    message = _ERRORS.get(
        response.status_code, "Unexpected backend HTTP response; check configuration.",
    )
    if response.status_code == 503 and allow_detail:
        try:
            detail = response.json().get("error", {}).get("message")
        except (ValueError, AttributeError):
            detail = None
        if (
            isinstance(detail, str) and 0 < len(detail.strip()) <= 300
            and not any(ord(character) < 32 for character in detail)
            and not _UNSAFE_ERROR_DETAIL.search(detail)
        ):
            return f"Request failed (503): {detail.strip()}"
    return message


class APIClient:
    def __init__(self, settings: UISettings, transport: httpx.BaseTransport | None = None):
        self.settings = settings
        self._client = httpx.Client(
            base_url=settings.backend_url,
            headers={"X-API-Key": settings.api_key} if settings.api_key else {},
            timeout=httpx.Timeout(settings.read_timeout, connect=settings.connect_timeout),
            follow_redirects=False, transport=transport, trust_env=False,
        )

    def close(self):
        self._client.close()

    def _request(
        self, method: str, path: str, model: type[T],
        question: str | None = None, payload: dict | None = None,
    ) -> T:
        attempts = 2 if method == "GET" else 1
        for attempt in range(attempts):
            try:
                headers = {"X-Request-ID": str(uuid4())}
                if method == "GET":
                    response = self._client.get(
                        path, headers=headers,
                        timeout=httpx.Timeout(8, connect=self.settings.connect_timeout),
                    )
                elif method == "DELETE":
                    response = self._client.delete(path, headers=headers)
                else:
                    body = payload if payload is not None else {"question": question}
                    response = self._client.post(path, json=body, headers=headers)
            except httpx.TimeoutException:
                if attempt + 1 < attempts:
                    continue
                raise APIClientError(
                    "Connection deadline expired. The backend may be starting or still working. "
                    "Refresh status before an intentional retry.", "timeout",
                ) from None
            except httpx.RequestError:
                if attempt + 1 < attempts:
                    continue
                raise APIClientError(
                    "Backend is unreachable or starting. Wait for startup, then refresh status.",
                    "connection",
                ) from None
            if response.status_code == 200 or (path == "/ready" and response.status_code == 503):
                try:
                    return model.model_validate(response.json())
                except (ValueError, ValidationError):
                    if path == "/ready" and response.status_code == 503:
                        raise APIClientError(_ERRORS[503], "http_503") from None
                    raise APIClientError(
                        "Backend returned an unexpected response. No result was rendered.", "response",
                    ) from None
            request_id = response.headers.get("X-Request-ID")
            try:
                request_id = str(UUID(request_id)) if request_id else None
            except ValueError:
                request_id = None
            message = _http_error_message(response, allow_detail=path != "/ready")
            raise APIClientError(
                message, f"http_{response.status_code}", request_id,
            )
        raise AssertionError("Request attempts exhausted unexpectedly.")

    def status(self) -> BackendStatus:
        try:
            self._request("GET", "/health", Health)
            ready = self._request("GET", "/ready", Ready)
            healthy = ready.status == "ready" and bool(ready.checks) and all(ready.checks.values())
            return BackendStatus(
                healthy, "Backend ready" if healthy else
                "Backend starting or a dependency is unavailable. Refresh after startup completes.",
                ready.checks, ready.memory_enabled,
            )
        except APIClientError as exc:
            return BackendStatus(False, str(exc), {})

    def ask(
        self, mode: str, question: str, conversation_id: str | None = None,
    ) -> Reply:
        if not isinstance(question, str) or not question.strip() or len(question) > 4000:
            raise APIClientError("Use a nonblank question of at most 4,000 characters.", "input")
        endpoints = {
            "query": ("/api/v1/query", Workflow),
            "sql": ("/api/v1/sql", SQLResult),
            "rag": ("/api/v1/rag", RAGResult),
        }
        if mode not in endpoints:
            raise APIClientError("Unsupported frontend operation.", "input")
        path, model = endpoints[mode]
        started = perf_counter()
        payload = {"question": question}
        if mode == "query" and conversation_id is not None:
            payload["conversation_id"] = conversation_id
        result = self._request("POST", path, model, payload=payload)
        return Reply(result, perf_counter() - started)

    def create_conversation(self) -> ConversationSummary:
        return self._request(
            "POST", "/api/v1/conversations", ConversationSummary, payload={},
        )

    def list_conversations(self) -> ConversationList:
        return self._request("GET", "/api/v1/conversations", ConversationList)

    def get_conversation(self, conversation_id: str) -> ConversationHistory:
        return self._request(
            "GET", f"/api/v1/conversations/{conversation_id}", ConversationHistory,
        )

    def delete_conversation(self, conversation_id: str) -> ConversationDeleted:
        return self._request(
            "DELETE", f"/api/v1/conversations/{conversation_id}", ConversationDeleted,
        )
