"""Server-controlled frontend settings; keys are never browser input fields."""

from dataclasses import dataclass, field
import math
import os
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv


@dataclass(frozen=True)
class UISettings:
    backend_url: str = "http://127.0.0.1:8000"
    api_key: str = field(default="", repr=False)
    connect_timeout: float = 5
    read_timeout: float = 135

    def __post_init__(self):
        parsed = urlsplit(self.backend_url)
        parsed.port
        if (
            parsed.scheme not in {"http", "https"} or not parsed.hostname
            or parsed.username or parsed.password or parsed.query or parsed.fragment
            or parsed.path not in {"", "/"}
        ):
            raise ValueError("UI_BACKEND_URL must be an HTTP(S) origin without credentials or paths.")
        if parsed.scheme == "http" and parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("Non-local backends require HTTPS to protect the API key.")
        if not all(math.isfinite(value) and value > 0 for value in (
            self.connect_timeout, self.read_timeout,
        )):
            raise ValueError("UI timeouts must be finite and positive.")


def get_ui_settings() -> UISettings:
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    try:
        return UISettings(
            backend_url=os.getenv("UI_BACKEND_URL", "http://127.0.0.1:8000").rstrip("/"),
            api_key=os.getenv("INSIGHTFLOW_API_KEY", ""),
            connect_timeout=float(os.getenv("UI_CONNECT_TIMEOUT_SECONDS", "5")),
            read_timeout=float(os.getenv("UI_READ_TIMEOUT_SECONDS", "135")),
        )
    except (ValueError, OverflowError):
        raise ValueError("Invalid UI configuration; check backend URL and timeouts.") from None
