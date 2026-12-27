"""Environment configuration for local PostgreSQL access."""

from dataclasses import dataclass
from dataclasses import replace
from dataclasses import field
from pathlib import Path
import os

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class DatabaseSettings:
    host: str
    port: int
    name: str
    user: str
    password: str
    sslmode: str


@dataclass(frozen=True)
class PineconeSettings:
    api_key: str
    index_name: str
    cloud: str
    region: str
    ready_timeout_seconds: int


@dataclass(frozen=True)
class GroqSettings:
    api_key: str
    model: str


@dataclass(frozen=True)
class RAGSettings:
    embedding_model: str
    top_k: int
    max_review_rows: int


@dataclass(frozen=True)
class SQLSettings:
    database: DatabaseSettings
    statement_timeout_ms: int
    transaction_timeout_ms: int
    max_rows: int


@dataclass(frozen=True)
class APISettings:
    environment: str = "local"
    api_key: str = ""
    cors_origins: tuple[str, ...] = ()
    concurrency_limit: int = 2
    request_timeout_seconds: int = 120
    readiness_timeout_seconds: int = 5
    max_steps: int = 10
    recursion_limit: int = 12
    memory_enabled: bool = False
    memory_mode: str = "local_single_user"
    agent_tool_mode: str = "direct"

    def __post_init__(self) -> None:
        if self.environment not in {"local", "deployed"}:
            raise ValueError("INSIGHTFLOW_ENV must be local or deployed.")
        if self.environment == "deployed" and not self.api_key:
            raise ValueError("INSIGHTFLOW_API_KEY is required in deployed environments.")
        if self.memory_mode != "local_single_user":
            raise ValueError("Only MEMORY_MODE=local_single_user is currently supported.")
        if self.agent_tool_mode not in {"direct", "mcp"}:
            raise ValueError("AGENT_TOOL_MODE must be direct or mcp.")
        if self.memory_enabled and self.environment != "local":
            raise ValueError("Conversation memory is supported only in local mode.")
        if any(origin == "*" for origin in self.cors_origins):
            raise ValueError("API_CORS_ORIGINS must contain explicit origins, not a wildcard.")
        if any(value <= 0 for value in (
            self.concurrency_limit, self.request_timeout_seconds,
            self.readiness_timeout_seconds, self.recursion_limit,
        )) or self.max_steps < 2:
            raise ValueError("API limits must be positive and API_MAX_STEPS must be at least 2.")


@dataclass(frozen=True)
class MemorySettings:
    database: DatabaseSettings = field(repr=False)
    pool_size: int = 8
    retention_days: int = 30
    max_turns: int = 50
    context_turns: int = 8
    max_context_chars: int = 12_000
    max_conversations: int = 100
    max_message_chars: int = 4_000
    connection_timeout_seconds: int = 5


def get_api_settings() -> APISettings:
    """Load transport settings without checking or connecting external services."""
    _load_environment()
    return APISettings(
        environment=os.getenv("INSIGHTFLOW_ENV", "local").strip(),
        api_key=os.getenv("INSIGHTFLOW_API_KEY", "").strip(),
        cors_origins=tuple(
            origin.strip() for origin in os.getenv("API_CORS_ORIGINS", "").split(",")
            if origin.strip()
        ),
        concurrency_limit=_positive_integer("API_CONCURRENCY_LIMIT", 2),
        request_timeout_seconds=_positive_integer("API_REQUEST_TIMEOUT_SECONDS", 120),
        readiness_timeout_seconds=_positive_integer("API_READINESS_TIMEOUT_SECONDS", 5),
        max_steps=_positive_integer("API_MAX_STEPS", 10),
        recursion_limit=_positive_integer("API_RECURSION_LIMIT", 12),
        memory_enabled=_boolean("MEMORY_ENABLED", False),
        memory_mode=os.getenv("MEMORY_MODE", "local_single_user").strip(),
        agent_tool_mode=os.getenv("AGENT_TOOL_MODE", "direct").strip().lower(),
    )


def get_sql_settings() -> SQLSettings:
    """Require separate credentials for the least-privilege query executor."""
    database = get_database_settings()
    user = os.getenv("SQL_DB_USER", "").strip()
    if not user:
        raise ValueError(
            "SQL_DB_USER must name a dedicated read-only PostgreSQL role. "
            "See the Phase 3 setup instructions."
        )
    return SQLSettings(
        database=replace(
            database, user=user, password=os.getenv("SQL_DB_PASSWORD", "")
        ),
        statement_timeout_ms=_positive_integer("SQL_STATEMENT_TIMEOUT_MS", 10_000),
        transaction_timeout_ms=_positive_integer("SQL_TRANSACTION_TIMEOUT_MS", 15_000),
        max_rows=_positive_integer("SQL_MAX_ROWS", 100),
    )


def _load_environment() -> None:
    load_dotenv(PROJECT_ROOT / ".env")


def _positive_integer(name: str, default: int) -> int:
    value = os.getenv(name, str(default))
    try:
        result = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive integer; received {value!r}.") from exc
    if result <= 0:
        raise ValueError(f"{name} must be a positive integer; received {result}.")
    return result


def _boolean(name: str, default: bool) -> bool:
    value = os.getenv(name, str(default)).strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean value.")


def get_memory_settings() -> MemorySettings:
    """Load independent credentials and bounded retention settings for memory storage."""
    _load_environment()
    name = os.getenv("MEMORY_DB_NAME", "").strip()
    user = os.getenv("MEMORY_DB_USER", "").strip()
    password = os.getenv("MEMORY_DB_PASSWORD", "")
    if not name or not user or not password:
        raise ValueError(
            "MEMORY_DB_NAME, MEMORY_DB_USER, and MEMORY_DB_PASSWORD must be configured "
            "when MEMORY_ENABLED=true."
        )
    business_database = os.getenv("DB_NAME", "").strip()
    if not business_database:
        raise ValueError("DB_NAME must be configured to verify memory database isolation.")
    if name == business_database:
        raise ValueError(
            "MEMORY_DB_NAME must identify a separate database from the Olist business database."
        )
    for business_user in (os.getenv("DB_USER", "").strip(), os.getenv("SQL_DB_USER", "").strip()):
        if business_user and user == business_user:
            raise ValueError("MEMORY_DB_USER must be a separate role from business database roles.")
    port_value = os.getenv("MEMORY_DB_PORT", "5432")
    try:
        port = int(port_value)
    except ValueError as exc:
        raise ValueError("MEMORY_DB_PORT must be an integer.") from exc
    if not 1 <= port <= 65535:
        raise ValueError("MEMORY_DB_PORT must be between 1 and 65535.")
    database = DatabaseSettings(
        host=os.getenv("MEMORY_DB_HOST", "localhost").strip(),
        port=port,
        name=name,
        user=user,
        password=password,
        sslmode=os.getenv("MEMORY_DB_SSLMODE", "prefer").strip(),
    )
    return MemorySettings(
        database=database,
        pool_size=_positive_integer("MEMORY_DB_POOL_SIZE", 8),
        retention_days=_positive_integer("MEMORY_RETENTION_DAYS", 30),
        max_turns=_positive_integer("MEMORY_MAX_TURNS", 50),
        context_turns=_positive_integer("MEMORY_CONTEXT_TURNS", 8),
        max_context_chars=_positive_integer("MEMORY_MAX_CONTEXT_CHARS", 12_000),
        max_conversations=_positive_integer("MEMORY_MAX_CONVERSATIONS", 100),
        max_message_chars=_positive_integer("MEMORY_MAX_MESSAGE_CHARS", 4_000),
        connection_timeout_seconds=_positive_integer("MEMORY_DB_CONNECT_TIMEOUT_SECONDS", 5),
    )


def get_database_settings() -> DatabaseSettings:
    """Load PostgreSQL settings from the project .env and process environment."""
    _load_environment()

    name = os.getenv("DB_NAME", "").strip()
    user = os.getenv("DB_USER", "").strip()
    if not name or not user:
        raise ValueError(
            "DB_NAME and DB_USER must be set in the environment or project .env file."
        )

    port_value = os.getenv("DB_PORT", "5432")
    try:
        port = int(port_value)
    except ValueError as exc:
        raise ValueError(f"DB_PORT must be an integer; received {port_value!r}.") from exc
    if not 1 <= port <= 65535:
        raise ValueError(f"DB_PORT must be between 1 and 65535; received {port}.")

    return DatabaseSettings(
        host=os.getenv("DB_HOST", "localhost").strip(),
        port=port,
        name=name,
        user=user,
        password=os.getenv("DB_PASSWORD", ""),
        sslmode=os.getenv("DB_SSLMODE", "prefer").strip(),
    )


def get_pinecone_settings() -> PineconeSettings:
    """Load and validate settings only when Pinecone functionality is requested."""
    _load_environment()
    api_key = os.getenv("PINECONE_API_KEY", "").strip()
    index_name = os.getenv("PINECONE_INDEX_NAME", "").strip()
    if not api_key:
        raise ValueError("PINECONE_API_KEY must be set to use the Pinecone vector store.")
    if not index_name:
        raise ValueError("PINECONE_INDEX_NAME must be set to use the Pinecone vector store.")
    return PineconeSettings(
        api_key=api_key,
        index_name=index_name,
        cloud=os.getenv("PINECONE_CLOUD", "aws").strip(),
        region=os.getenv("PINECONE_REGION", "us-east-1").strip(),
        ready_timeout_seconds=_positive_integer("PINECONE_READY_TIMEOUT_SECONDS", 120),
    )


def get_groq_settings() -> GroqSettings:
    """Load Groq credentials and require an explicitly configured model name."""
    _load_environment()
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    model = os.getenv("GROQ_MODEL", "").strip()
    if not api_key:
        raise ValueError("GROQ_API_KEY must be set to generate RAG answers.")
    if not model:
        raise ValueError(
            "GROQ_MODEL must be set to a Groq model supported by your account."
        )
    return GroqSettings(api_key=api_key, model=model)


def get_rag_settings() -> RAGSettings:
    """Load local embedding and retrieval limits without requiring API credentials."""
    _load_environment()
    return RAGSettings(
        embedding_model=os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        ).strip(),
        top_k=_positive_integer("RAG_TOP_K", 5),
        max_review_rows=_positive_integer("RAG_MAX_REVIEW_ROWS", 1000),
    )
