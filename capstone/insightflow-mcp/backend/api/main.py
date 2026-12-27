"""REST adapters for the existing InsightFlow workflow and guarded agents."""

from contextlib import asynccontextmanager
from dataclasses import replace
import hmac
from ipaddress import ip_address
import logging
from time import perf_counter
from uuid import UUID, uuid4

from fastapi import Depends, FastAPI, Request, Security
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from starlette.exceptions import HTTPException
from starlette.middleware.cors import CORSMiddleware
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from backend.config import APISettings, get_api_settings, get_memory_settings
from backend.api.models import (
    ConversationDeleted, ConversationHistory, ConversationList, ConversationSummary,
    ErrorDetail, ErrorResponse, HealthResponse, QueryRequest, QueryResponse,
    QuestionRequest, RAGAPIResponse, ReadyResponse, SQLAPIResponse,
)
from backend.services.conversation_memory import ConversationMemory
from backend.services.business_service import BusinessService, ServiceError
from backend.rag.embeddings import EmbeddingError, initialize_embeddings
from backend.services.readiness import check_readiness
from backend.services.request_executor import RequestExecutor


logger = logging.getLogger(__name__)
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


class RequestContextMiddleware:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        supplied = next((
            value.decode("latin-1") for key, value in scope["headers"] if key == b"x-request-id"
        ), "")
        try:
            request_id = str(UUID(supplied))
        except ValueError:
            request_id = str(uuid4())
        scope.setdefault("state", {})["request_id"] = request_id
        started = perf_counter()
        response_started = False

        async def send_with_id(message: Message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
                headers = message.setdefault("headers", [])
                if not any(key.lower() == b"x-request-id" for key, _ in headers):
                    headers.append((b"x-request-id", request_id.encode("ascii")))
                logger.info(
                    "request_id=%s method=%s status=%s elapsed_ms=%.2f",
                    request_id, scope["method"], message["status"], (perf_counter() - started) * 1000,
                )
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        except Exception:
            if response_started:
                raise
            # Handle before ServerErrorMiddleware re-raises to the server logger.
            logger.error("request_id=%s category=internal", request_id)
            response = _error_response(
                Request(scope), 500, "internal", "An unexpected application error occurred."
            )
            await response(scope, receive, send_with_id)


def _error_response(request: Request, status: int, category: str, message: str) -> JSONResponse:
    request_id = request.state.request_id
    body = ErrorResponse(
        request_id=request_id, error=ErrorDetail(category=category, message=message)
    )
    headers = {"X-Request-ID": request_id}
    if status == 401:
        headers["WWW-Authenticate"] = "APIKey"
    return JSONResponse(body.model_dump(mode="json"), status_code=status, headers=headers)


def _readiness_with_memory(settings: APISettings, memory_store) -> ReadyResponse:
    result = check_readiness(settings)
    if settings.memory_enabled:
        try:
            result.checks["memory"] = bool(memory_store and memory_store.ping())
        except Exception:
            logger.warning("readiness dependency=memory status=unavailable")
            result.checks["memory"] = False
        result.status = "ready" if all(result.checks.values()) else "unavailable"
    result.memory_enabled = settings.memory_enabled
    return result


def create_app(
    settings: APISettings | None = None,
    memory_store_factory=None,
) -> FastAPI:
    settings = settings or get_api_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        app_logger = logging.getLogger("app")
        app_logger.setLevel(logging.INFO)
        if not app_logger.hasHandlers():
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter("%(levelname)s %(name)s %(message)s"))
            app_logger.addHandler(handler)
        application.state.embedding_ready = False
        try:
            # Do not offload: Windows native imports must finish before request workers run.
            initialize_embeddings()
        except (EmbeddingError, ValueError):
            logger.error("stage=embedding_startup status=unavailable")
            raise RuntimeError("API embedding initialization failed; startup aborted.") from None
        application.state.embedding_ready = True
        memory_store = None
        if settings.memory_enabled:
            try:
                factory = memory_store_factory or ConversationMemory
                memory_settings = get_memory_settings()
                memory_settings = replace(
                    memory_settings,
                    pool_size=max(
                        memory_settings.pool_size, settings.concurrency_limit * 2 + 2,
                    ),
                )
                memory_store = factory(memory_settings)
            except Exception:
                logger.error("stage=conversation_memory_startup status=unavailable")
                raise RuntimeError(
                    "Conversation memory initialization failed; startup aborted."
                ) from None
        application.state.memory_store = memory_store
        application.state.service = BusinessService(settings, memory_store)
        application.state.executor = RequestExecutor(settings)
        application.state.readiness_executor = RequestExecutor(replace(
            settings, concurrency_limit=1, request_timeout_seconds=settings.readiness_timeout_seconds,
        ))
        try:
            yield
        finally:
            application.state.embedding_ready = False
            application.state.executor.close()
            application.state.readiness_executor.close()
            if memory_store is not None:
                memory_store.close()
            service = getattr(application.state, "service", None)
            close_service = getattr(service, "close", None)
            if callable(close_service):
                close_service()

    application = FastAPI(
        title="InsightFlow AI API", version="0.5.0",
        description="Guarded Olist business intelligence, multilingual evidence and reports.",
        lifespan=lifespan,
    )
    application.state.settings = settings
    application.state.embedding_ready = False
    application.state.memory_store = None
    application.add_middleware(RequestContextMiddleware)
    application.add_middleware(
        CORSMiddleware, allow_origins=list(settings.cors_origins), allow_credentials=False,
        allow_methods=["GET", "POST"], allow_headers=["Content-Type", "X-API-Key", "X-Request-ID"],
        expose_headers=["X-Request-ID"],
    )

    async def authorize(key: str | None = Security(api_key_header)) -> None:
        if settings.api_key and (
            key is None or not hmac.compare_digest(key.encode("utf-8"), settings.api_key.encode("utf-8"))
        ):
            raise ServiceError(401, "authentication", "A valid X-API-Key header is required.")

    def require_local_memory(request: Request) -> None:
        if not settings.memory_enabled or request.app.state.memory_store is None:
            raise ServiceError(503, "configuration", "Conversation memory is not enabled.")
        remote = request.client.host if request.client is not None else ""
        try:
            local = ip_address(remote).is_loopback
        except ValueError:
            local = False
        if not local:
            raise ServiceError(
                403, "authorization",
                "Conversation memory is available only to a local single-user client.",
            )

    @application.exception_handler(ServiceError)
    async def service_error(request: Request, exc: ServiceError):
        logger.warning(
            "request_id=%s category=%s status=%s",
            request.state.request_id, exc.category, exc.status_code,
        )
        return _error_response(request, exc.status_code, exc.category, exc.message)

    @application.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        return _error_response(
            request, 422, "validation",
            "Request must contain only a nonempty question of at most 4,000 characters.",
        )

    @application.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        return _error_response(
            request, exc.status_code, "authorization" if exc.status_code == 403 else "http",
            "Request is not authorized." if exc.status_code == 403 else "HTTP request could not complete.",
        )

    @application.exception_handler(Exception)
    async def unexpected_error(request: Request, exc: Exception):
        logger.error("request_id=%s category=internal", request.state.request_id)
        return _error_response(request, 500, "internal", "An unexpected application error occurred.")

    @application.get("/health", response_model=HealthResponse)
    async def health():
        return HealthResponse()

    @application.get(
        "/ready", response_model=ReadyResponse, dependencies=[Depends(authorize)],
        responses={
            401: {"model": ErrorResponse}, 429: {"model": ErrorResponse},
            503: {"model": ReadyResponse}, 500: {"model": ErrorResponse},
        },
    )
    async def ready(request: Request):
        try:
            result = await request.app.state.readiness_executor.execute(
                lambda: _readiness_with_memory(settings, request.app.state.memory_store)
            )
        except ServiceError as exc:
            if exc.category != "timeout":
                raise
            result = ReadyResponse(
                status="unavailable",
                checks={
                    "configuration": False, "postgresql": False, "pinecone": False,
                    **({"memory": False} if settings.memory_enabled else {}),
                },
                memory_enabled=settings.memory_enabled,
            )
        result.memory_enabled = settings.memory_enabled
        result.checks["embedding_model"] = request.app.state.embedding_ready
        if not all(result.checks.values()):
            result.status = "unavailable"
        return JSONResponse(
            result.model_dump(mode="json"), status_code=200 if result.status == "ready" else 503
        )

    errors = {code: {"model": ErrorResponse} for code in (
        401, 403, 404, 409, 422, 429, 500, 502, 503, 504,
    )}

    @application.post(
        "/api/v1/query", response_model=QueryResponse, dependencies=[Depends(authorize)],
        responses=errors,
    )
    async def query(body: QueryRequest, request: Request):
        if settings.memory_enabled or body.conversation_id is not None:
            require_local_memory(request)
        return await request.app.state.executor.execute(
            lambda: request.app.state.service.query(body, request.state.request_id)
        )

    @application.post(
        "/api/v1/conversations", response_model=ConversationSummary,
        dependencies=[Depends(authorize)], responses=errors,
    )
    async def create_conversation(request: Request):
        require_local_memory(request)
        return await request.app.state.executor.execute(
            lambda: ConversationSummary.model_validate(
                request.app.state.service.create_conversation()
            )
        )

    @application.get(
        "/api/v1/conversations", response_model=ConversationList,
        dependencies=[Depends(authorize)], responses=errors,
    )
    async def list_conversations(request: Request):
        require_local_memory(request)
        rows = await request.app.state.executor.execute(
            request.app.state.service.list_conversations
        )
        return ConversationList(conversations=[
            ConversationSummary.model_validate(row) for row in rows
        ])

    @application.get(
        "/api/v1/conversations/{conversation_id}", response_model=ConversationHistory,
        dependencies=[Depends(authorize)], responses=errors,
    )
    async def get_conversation(conversation_id: UUID, request: Request):
        require_local_memory(request)
        row = await request.app.state.executor.execute(
            lambda: request.app.state.service.get_conversation(conversation_id)
        )
        return ConversationHistory.model_validate(row)

    @application.delete(
        "/api/v1/conversations/{conversation_id}", response_model=ConversationDeleted,
        dependencies=[Depends(authorize)], responses=errors,
    )
    async def delete_conversation(conversation_id: UUID, request: Request):
        require_local_memory(request)
        await request.app.state.executor.execute(
            lambda: request.app.state.service.delete_conversation(conversation_id)
        )
        return ConversationDeleted()

    @application.post(
        "/api/v1/sql", response_model=SQLAPIResponse, dependencies=[Depends(authorize)],
        responses=errors,
    )
    async def sql(body: QuestionRequest, request: Request):
        return await request.app.state.executor.execute(
            lambda: request.app.state.service.sql(body, request.state.request_id)
        )

    @application.post(
        "/api/v1/rag", response_model=RAGAPIResponse, dependencies=[Depends(authorize)],
        responses=errors,
    )
    async def rag(body: QuestionRequest, request: Request):
        return await request.app.state.executor.execute(
            lambda: request.app.state.service.rag(body, request.state.request_id)
        )

    return application


app = create_app()
