"""Best-effort deterministic masking for common structured personal identifiers."""

import re


_PATTERNS = (
    re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE),
    re.compile(r"\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b"),
    re.compile(r"\b\d{2}\.?\d{3}\.?\d{3}/?\d{4}-?\d{2}\b"),
    re.compile(r"\b(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,3}\)?[\s.-]?)?\d{4,5}[\s.-]?\d{4}\b"),
    re.compile(r"\b[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}\b", re.IGNORECASE),
    re.compile(r"\b(?:\d[ -]?){13,19}\b"),
    re.compile(r"(?i)\b(?:cep|zip(?:\s*code)?|postal\s*code)\s*[:#]?\s*\d{5,8}(?:-\d{3})?\b"),
)


def redact_pii(text: str) -> str:
    """Mask common structured identifiers; this is not general-purpose PII detection."""
    if not isinstance(text, str):
        raise TypeError("PII redaction requires text.")
    for pattern in _PATTERNS:
        text = pattern.sub("[REDACTED]", text)
    return text
