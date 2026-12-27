"""PostgreSQL-backed local-single-user conversation registry and LangGraph checkpoints."""

from contextlib import contextmanager
from hashlib import blake2b, sha256
import json
import logging
import re
from typing import Any, Iterator
from uuid import UUID, uuid4

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.conninfo import make_conninfo
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from backend.config import MemorySettings
from backend.security.pii import redact_pii


logger = logging.getLogger(__name__)
LOCAL_OWNER_ID = "local-single-user"
_SECRET_VALUE = re.compile(
    r"(?i)\b(api[_-]?key|password|passwd|token|secret|authorization)\b"
    r"(\s*[=:]\s*|\s+)([^\s,;]+)"
)
_BEARER_TOKEN = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+")
_REGISTRY_TABLE = "public.insightflow_conversations"
_CREATE_ADVISORY_LOCK = -0x49464D45
_CREATE_REGISTRY_TABLE = """
CREATE TABLE IF NOT EXISTS public.insightflow_conversations (
    conversation_id UUID PRIMARY KEY,
    owner_id TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL,
    expires_at TIMESTAMPTZ NOT NULL,
    history JSONB NOT NULL DEFAULT '[]'::jsonb
)
"""
_CREATE_REGISTRY_INDEX = """
CREATE INDEX IF NOT EXISTS insightflow_conversations_owner_updated_idx
    ON public.insightflow_conversations (owner_id, updated_at DESC)
"""


def _redact_sensitive(value: str) -> str:
    redacted = _BEARER_TOKEN.sub("[REDACTED]", value)
    redacted = _SECRET_VALUE.sub(r"\1\2[REDACTED]", redacted)
    return redact_pii(redacted)


class ConversationMemoryError(RuntimeError):
    """Base class for safe, user-facing conversation memory errors."""


class MemoryUnavailable(ConversationMemoryError):
    """The configured checkpoint database or required schema is unavailable."""


class ConversationNotFound(ConversationMemoryError):
    """The conversation is absent, expired, or not owned by the local principal."""


class ConversationLimitReached(ConversationMemoryError):
    """A configured conversation or turn limit has been reached."""


def _connection_pool(settings: MemorySettings) -> ConnectionPool:
    database = settings.database
    conninfo = make_conninfo(
        host=database.host,
        port=database.port,
        dbname=database.name,
        user=database.user,
        password=database.password,
        sslmode=database.sslmode,
        connect_timeout=settings.connection_timeout_seconds,
    )
    pool = ConnectionPool(
        conninfo=conninfo,
        min_size=1,
        max_size=max(3, settings.pool_size),
        kwargs={"autocommit": True, "row_factory": dict_row, "prepare_threshold": 0},
        open=False,
    )
    try:
        pool.open()
        pool.wait(timeout=settings.connection_timeout_seconds)
    except Exception as exc:
        pool.close()
        raise MemoryUnavailable("Conversation memory database is unavailable.") from exc
    return pool


def checkpoint_serializer() -> JsonPlusSerializer:
    """Use LangGraph's built-in safe MsgPack allowlist and disable pickle fallback."""
    return JsonPlusSerializer(allowed_msgpack_modules=None, pickle_fallback=False)


def setup_memory_database(settings: MemorySettings) -> None:
    """Create checkpoint and registry tables when explicitly invoked by an operator."""
    pool = _connection_pool(settings)
    try:
        saver = PostgresSaver(pool, serde=checkpoint_serializer())
        saver.setup()
        with pool.connection() as connection:
            connection.execute(_CREATE_REGISTRY_TABLE)
            connection.execute(_CREATE_REGISTRY_INDEX)
    except Exception as exc:
        raise MemoryUnavailable(
            "Could not initialize the dedicated conversation memory database."
        ) from exc
    finally:
        pool.close()


class ConversationMemory:
    """Own a thread-safe PostgreSQL pool and LangGraph saver for one API process."""

    def __init__(self, settings: MemorySettings):
        self.settings = settings
        self.pool = _connection_pool(settings)
        self.checkpointer = PostgresSaver(
            self.pool, serde=checkpoint_serializer(),
        )
        try:
            self._verify_setup()
            self.purge_expired()
        except Exception:
            self.close()
            raise

    def _verify_setup(self) -> None:
        with self.pool.connection() as connection:
            rows = connection.execute(
                "SELECT "
                "to_regclass('public.checkpoint_migrations') AS migrations, "
                "to_regclass('public.checkpoints') AS checkpoints, "
                "to_regclass('public.checkpoint_blobs') AS blobs, "
                "to_regclass('public.checkpoint_writes') AS writes, "
                "to_regclass(%s) AS registry",
                (_REGISTRY_TABLE,),
            ).fetchone()
        if not rows or any(value is None for value in rows.values()):
            raise MemoryUnavailable(
                "Conversation memory schema is not initialized; run "
                "'python -m scripts.setup_memory'."
            )

    @contextmanager
    def lock(self, conversation_id: UUID) -> Iterator[None]:
        """Serialize all access to one thread across processes using a PG advisory lock."""
        lock_key = int.from_bytes(
            blake2b(conversation_id.bytes, digest_size=8).digest(),
            byteorder="big",
            signed=True,
        )
        try:
            with self.pool.connection() as connection:
                connection.execute("SELECT pg_advisory_lock(%s)", (lock_key,))
                try:
                    yield
                finally:
                    connection.execute("SELECT pg_advisory_unlock(%s)", (lock_key,))
        except ConversationMemoryError:
            raise
        except Exception as exc:
            raise MemoryUnavailable("Conversation memory database is unavailable.") from exc

    def ping(self) -> bool:
        try:
            with self.pool.connection() as connection:
                return connection.execute("SELECT 1 AS ok").fetchone()["ok"] == 1
        except Exception as exc:
            raise MemoryUnavailable("Conversation memory database is unavailable.") from exc

    def create_conversation(self, owner_id: str = LOCAL_OWNER_ID) -> dict[str, Any]:
        self.purge_expired()
        conversation_id = uuid4()
        try:
            with self.pool.connection() as connection:
                with connection.transaction():
                    connection.execute(
                        "SELECT pg_advisory_xact_lock(%s)", (_CREATE_ADVISORY_LOCK,),
                    )
                    existing = connection.execute(
                        "SELECT count(*) AS count FROM public.insightflow_conversations "
                        "WHERE owner_id = %s AND expires_at > now()",
                        (owner_id,),
                    ).fetchone()["count"]
                    if existing >= self.settings.max_conversations:
                        raise ConversationLimitReached(
                            "The local conversation limit is reached; delete an older conversation."
                        )
                    row = connection.execute(
                        "INSERT INTO public.insightflow_conversations "
                        "(conversation_id, owner_id, created_at, updated_at, expires_at, history) "
                        "VALUES (%s, %s, now(), now(), "
                        "now() + (%s * interval '1 day'), '[]'::jsonb) "
                        "RETURNING conversation_id, created_at, updated_at, expires_at, history",
                        (conversation_id, owner_id, self.settings.retention_days),
                    ).fetchone()
            return self._conversation_dict(row)
        except ConversationMemoryError:
            raise
        except Exception as exc:
            raise MemoryUnavailable("Could not create a conversation.") from exc

    def list_conversations(self, owner_id: str = LOCAL_OWNER_ID) -> list[dict[str, Any]]:
        self.purge_expired()
        try:
            with self.pool.connection() as connection:
                rows = connection.execute(
                    "SELECT conversation_id, created_at, updated_at, expires_at, history "
                    "FROM public.insightflow_conversations "
                    "WHERE owner_id = %s AND expires_at > now() "
                    "ORDER BY updated_at DESC LIMIT %s",
                    (owner_id, self.settings.max_conversations),
                ).fetchall()
            return [self._conversation_dict(row) for row in rows]
        except Exception as exc:
            raise MemoryUnavailable("Could not list conversations.") from exc

    def get_conversation(
        self, conversation_id: UUID, owner_id: str = LOCAL_OWNER_ID,
    ) -> dict[str, Any]:
        try:
            with self.pool.connection() as connection:
                row = connection.execute(
                    "SELECT conversation_id, created_at, updated_at, expires_at, history "
                    "FROM public.insightflow_conversations "
                    "WHERE conversation_id = %s AND owner_id = %s",
                    (conversation_id, owner_id),
                ).fetchone()
            if row is None:
                raise ConversationNotFound("Conversation was not found.")
            if row["expires_at"] <= _now():
                self.checkpointer.delete_thread(str(conversation_id))
                with self.pool.connection() as connection:
                    connection.execute(
                        "DELETE FROM public.insightflow_conversations "
                        "WHERE conversation_id = %s AND owner_id = %s",
                        (conversation_id, owner_id),
                    )
                raise ConversationNotFound("Conversation was not found.")
            result = self._conversation_dict(row)
            result["turns"] = result.pop("history")
            return result
        except ConversationMemoryError:
            raise
        except Exception as exc:
            raise MemoryUnavailable("Could not retrieve the conversation.") from exc

    def require_conversation(
        self, conversation_id: UUID, owner_id: str = LOCAL_OWNER_ID,
    ) -> dict[str, Any]:
        try:
            with self.pool.connection() as connection:
                row = connection.execute(
                    "SELECT conversation_id, created_at, updated_at, expires_at, history "
                    "FROM public.insightflow_conversations "
                    "WHERE conversation_id = %s AND owner_id = %s",
                    (conversation_id, owner_id),
                ).fetchone()
            if row is None:
                raise ConversationNotFound("Conversation was not found.")
            if row["expires_at"] <= _now():
                self.checkpointer.delete_thread(str(conversation_id))
                with self.pool.connection() as connection:
                    connection.execute(
                        "DELETE FROM public.insightflow_conversations "
                        "WHERE conversation_id = %s AND owner_id = %s",
                        (conversation_id, owner_id),
                    )
                raise ConversationNotFound("Conversation was not found.")
            return self._conversation_dict(row)
        except ConversationMemoryError:
            raise
        except Exception as exc:
            raise MemoryUnavailable("Could not access the conversation.") from exc

    def append_turn(
        self, conversation_id: UUID, question: str, result: Any,
        owner_id: str = LOCAL_OWNER_ID,
    ) -> dict[str, Any]:
        current = self.require_conversation(conversation_id, owner_id)
        history = current["history"]
        if len(history) >= self.settings.max_turns:
            raise ConversationLimitReached(
                "This conversation reached its turn limit; start a new conversation."
            )
        now_turn = {
            "request_id": str(result.request_id),
            "question": self._redact(question)[:self.settings.max_message_chars],
            "answer": self._redact(result.final_answer)[:self.settings.max_message_chars],
            "route": result.route,
            "created_at": _now_iso(),
            "citations": [
                {
                    "citation_id": str(source.get("citation_id", ""))[:32],
                    "citation": self._redact(str(source.get("citation", "")))[:256],
                }
                for source in result.rag_sources[:10]
            ],
            "evidence": {
                "sql_columns": result.sql_columns[:32],
                "sql_row_count": len(result.sql_rows),
                "sql_row_limit": result.sql_row_limit,
                "sql_query_sha256": (
                    sha256(result.sql.encode("utf-8")).hexdigest() if result.sql else None
                ),
                "rag_source_count": len(result.rag_sources),
                "sql_rows": _json_safe(result.sql_rows[:20]),
                "metrics": _json_safe(result.metrics),
                "report": _history_report(
                    result.report, self.settings.max_message_chars, self._redact,
                ),
            },
        }
        history.append(now_turn)
        try:
            with self.pool.connection() as connection:
                row = connection.execute(
                    "UPDATE public.insightflow_conversations SET "
                    "history = %s::jsonb, updated_at = now(), "
                    "expires_at = now() + (%s * interval '1 day') "
                    "WHERE conversation_id = %s AND owner_id = %s AND expires_at > now() "
                    "RETURNING conversation_id, created_at, updated_at, expires_at, history",
                    (
                        json.dumps(history, ensure_ascii=True),
                        self.settings.retention_days,
                        conversation_id,
                        owner_id,
                    ),
                ).fetchone()
            if row is None:
                raise ConversationNotFound("Conversation was not found.")
            return self._conversation_dict(row)
        except ConversationMemoryError:
            raise
        except Exception as exc:
            raise MemoryUnavailable("Could not persist the conversation turn.") from exc

    def delete_conversation(
        self, conversation_id: UUID, owner_id: str = LOCAL_OWNER_ID,
    ) -> None:
        with self.lock(conversation_id):
            self.require_conversation(conversation_id, owner_id)
            try:
                self.checkpointer.delete_thread(str(conversation_id))
                with self.pool.connection() as connection:
                    deleted = connection.execute(
                        "DELETE FROM public.insightflow_conversations "
                        "WHERE conversation_id = %s AND owner_id = %s RETURNING conversation_id",
                        (conversation_id, owner_id),
                    ).fetchone()
                if deleted is None:
                    raise ConversationNotFound("Conversation was not found.")
            except ConversationMemoryError:
                raise
            except Exception as exc:
                raise MemoryUnavailable("Could not delete the conversation.") from exc

    def purge_expired(self) -> int:
        try:
            with self.pool.connection() as connection:
                identifiers = connection.execute(
                    "SELECT conversation_id FROM public.insightflow_conversations "
                    "WHERE expires_at <= now()"
                ).fetchall()
            removed = 0
            for row in identifiers:
                conversation_id = row["conversation_id"]
                with self.lock(conversation_id):
                    self.checkpointer.delete_thread(str(conversation_id))
                    with self.pool.connection() as connection:
                        deleted = connection.execute(
                            "DELETE FROM public.insightflow_conversations "
                            "WHERE conversation_id = %s AND expires_at <= now() "
                            "RETURNING conversation_id",
                            (conversation_id,),
                        ).fetchone()
                    removed += deleted is not None
            if removed:
                logger.info("conversation_retention=expired removed=%s", removed)
            return removed
        except ConversationMemoryError:
            raise
        except Exception as exc:
            raise MemoryUnavailable("Could not apply conversation retention.") from exc

    def format_context(self, history: list[dict[str, Any]]) -> str:
        selected: list[dict[str, str]] = []
        for turn in reversed(history[-self.settings.context_turns:]):
            item = {
                "question": self._redact(str(turn.get("question", ""))),
                "prior_answer_reference_only": self._redact(str(turn.get("answer", ""))),
            }
            candidate = [item, *selected]
            if len(json.dumps(candidate, ensure_ascii=True)) > self.settings.max_context_chars:
                break
            selected = candidate
        return json.dumps(selected, ensure_ascii=True) if selected else ""

    def close(self) -> None:
        self.pool.close()

    def _redact(self, value: str) -> str:
        redacted = _BEARER_TOKEN.sub("Bearer [REDACTED]", value)
        return redact_pii(_SECRET_VALUE.sub(r"\1\2[REDACTED]", redacted))

    @staticmethod
    def _conversation_dict(row: dict[str, Any]) -> dict[str, Any]:
        history = row["history"]
        if isinstance(history, str):
            history = json.loads(history)
        history = [
            {
                **turn,
                "question": _redact_sensitive(str(turn.get("question", ""))),
                "answer": _redact_sensitive(str(turn.get("answer", ""))),
                "citations": [
                    {
                        **citation,
                        "citation": _redact_sensitive(str(citation.get("citation", ""))),
                    }
                    for citation in turn.get("citations", [])
                ],
            }
            for turn in history
        ]
        return {
            "conversation_id": row["conversation_id"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "expires_at": row["expires_at"],
            "history": history,
            "turn_count": len(history),
        }


def _now_iso() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


def _json_safe(value: Any) -> Any:
    return json.loads(json.dumps(value, ensure_ascii=True, default=str))


def _history_report(report: dict[str, Any] | None, max_chars: int, redact) -> dict[str, Any] | None:
    if not isinstance(report, dict):
        return None
    findings = report.get("major_findings") or {}
    if not isinstance(findings, dict):
        findings = {}

    def bounded_text(items):
        if not isinstance(items, list):
            return []
        return [redact(item)[:max_chars] for item in items if isinstance(item, str)][:10]

    return {
        "title": redact(str(report.get("title", "Business report")))[:200],
        "executive_summary": redact(str(report.get("executive_summary", "")))[:max_chars],
        "key_metrics": _json_safe(report.get("key_metrics") or {}),
        "major_findings": {
            "quantitative": bounded_text(findings.get("quantitative") or []),
            "qualitative": bounded_text(findings.get("qualitative") or []),
        },
        "recommendations": bounded_text(report.get("recommendations") or []),
        "limitations": bounded_text(report.get("limitations") or []),
    }


def _now():
    from datetime import datetime, timezone

    return datetime.now(timezone.utc)
