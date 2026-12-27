"""Initialize the dedicated PostgreSQL database used for LangGraph conversation memory."""

from backend.config import get_api_settings, get_memory_settings
from backend.services.conversation_memory import MemoryUnavailable, setup_memory_database


def main() -> int:
    settings = get_api_settings()
    if not settings.memory_enabled:
        print("Set MEMORY_ENABLED=true before initializing conversation memory.")
        return 1
    try:
        setup_memory_database(get_memory_settings())
    except (MemoryUnavailable, ValueError) as exc:
        print(f"Conversation memory setup failed: {exc}")
        return 1
    print("Conversation memory tables are initialized in the configured memory database.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
