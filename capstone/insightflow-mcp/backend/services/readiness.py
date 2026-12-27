"""Read-only dependency probes; no index creation, inference or LLM calls."""

import logging
from urllib.parse import quote

import httpx
import psycopg

from backend.config import (
    APISettings, get_groq_settings, get_pinecone_settings, get_rag_settings, get_sql_settings,
)
from backend.api.models import ReadyResponse
from backend.rag.embeddings import EMBEDDING_DIMENSION


logger = logging.getLogger(__name__)


def check_postgres(timeout: int) -> bool:
    settings = get_sql_settings().database
    with psycopg.connect(
        host=settings.host, port=settings.port, dbname=settings.name, user=settings.user,
        password=settings.password, sslmode=settings.sslmode, connect_timeout=timeout,
        options=f"-c default_transaction_read_only=on -c statement_timeout={timeout * 1000}",
    ) as connection:
        with connection.cursor() as cursor:
            cursor.execute("SELECT 1")
            return cursor.fetchone() == (1,)


def check_pinecone(timeout: int) -> bool:
    settings = get_pinecone_settings()
    # SDK v7's describe_index has no request-timeout argument.
    with httpx.Client(timeout=timeout) as client:
        response = client.get(
            f"https://api.pinecone.io/indexes/{quote(settings.index_name, safe='')}",
            headers={"Api-Key": settings.api_key, "X-Pinecone-API-Version": "2025-04"},
        )
        response.raise_for_status()
        index = response.json()
        return (
            index["dimension"] == EMBEDDING_DIMENSION and index["metric"] == "cosine"
            and index["status"]["ready"]
        )


def check_readiness(settings: APISettings) -> ReadyResponse:
    checks = {"configuration": False, "postgresql": False, "pinecone": False}
    try:
        get_groq_settings()
        get_sql_settings()
        get_pinecone_settings()
        get_rag_settings()
        checks["configuration"] = True
    except ValueError:
        logger.warning("readiness dependency=configuration status=unavailable")
    for name, probe in (("postgresql", check_postgres), ("pinecone", check_pinecone)):
        try:
            checks[name] = bool(probe(settings.readiness_timeout_seconds))
        except Exception:
            # Provider exception strings can contain hosts, credentials or headers.
            logger.warning("readiness dependency=%s status=unavailable", name)
    return ReadyResponse(status="ready" if all(checks.values()) else "unavailable", checks=checks)
