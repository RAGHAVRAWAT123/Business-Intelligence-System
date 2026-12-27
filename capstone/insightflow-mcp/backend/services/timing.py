"""Sanitized monotonic stage measurements for blocking RAG operations."""

from contextlib import contextmanager
import logging
from time import perf_counter


logger = logging.getLogger(__name__)


@contextmanager
def measure_stage(stage: str):
    started = perf_counter()
    logger.info("stage=%s status=started", stage)
    status = "failed"
    try:
        yield
        status = "completed"
    finally:
        logger.info(
            "stage=%s status=%s elapsed_ms=%.2f",
            stage, status, (perf_counter() - started) * 1000,
        )
