"""PostgreSQL connectivity using psycopg 3."""

import psycopg

from backend.config import DatabaseSettings, get_database_settings


class DatabaseConnectionError(RuntimeError):
    """Raised when a PostgreSQL connection cannot be established."""


def connect_database(settings: DatabaseSettings | None = None) -> psycopg.Connection:
    """Open a PostgreSQL connection using the configured environment settings."""
    settings = settings or get_database_settings()
    try:
        return psycopg.connect(
            host=settings.host,
            port=settings.port,
            dbname=settings.name,
            user=settings.user,
            password=settings.password,
            sslmode=settings.sslmode,
        )
    except psycopg.Error as exc:
        raise DatabaseConnectionError(
            f"Could not connect to PostgreSQL database {settings.name!r} "
            f"at {settings.host}:{settings.port} as user {settings.user!r}. "
            "Check that PostgreSQL is running and the DB_* settings are correct."
        ) from exc
