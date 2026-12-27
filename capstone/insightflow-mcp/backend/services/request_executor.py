"""Bounded blocking execution; timed-out work retains its slot until it finishes."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import logging
from threading import BoundedSemaphore
from time import perf_counter
from typing import Callable, TypeVar

from backend.config import APISettings
from backend.services.business_service import ServiceError


logger = logging.getLogger(__name__)
T = TypeVar("T")


class RequestExecutor:
    def __init__(self, settings: APISettings):
        self._pool = ThreadPoolExecutor(
            max_workers=settings.concurrency_limit, thread_name_prefix="insightflow"
        )
        self._slots = BoundedSemaphore(settings.concurrency_limit)
        self._timeout = settings.request_timeout_seconds

    async def execute(self, operation: Callable[[], T]) -> T:
        started = perf_counter()
        if not self._slots.acquire(blocking=False):
            logger.warning("stage=request_execution status=overload elapsed_ms=%.2f",
                           (perf_counter() - started) * 1000)
            raise ServiceError(429, "overload", "All execution slots are busy. Try again later.")
        try:
            future = self._pool.submit(operation)
        except RuntimeError as exc:
            self._slots.release()
            raise ServiceError(503, "unavailable", "Application execution is unavailable.") from exc
        def worker_completed(worker) -> None:
            self._slots.release()
            logger.info(
                "stage=worker_execution status=%s elapsed_ms=%.2f slot=released",
                "failed" if worker.exception() is not None else "completed",
                (perf_counter() - started) * 1000,
            )
        future.add_done_callback(worker_completed)
        wrapped = asyncio.wrap_future(future)
        # Consume eventual failures even if the client disconnects or times out.
        def completed(task: asyncio.Future) -> None:
            if not task.cancelled() and task.exception() is not None:
                logger.warning("execution_completed status=failed")
        wrapped.add_done_callback(completed)
        try:
            result = await asyncio.wait_for(asyncio.shield(wrapped), timeout=self._timeout)
            logger.info("stage=request_execution status=completed elapsed_ms=%.2f",
                        (perf_counter() - started) * 1000)
            return result
        except TimeoutError as exc:
            logger.warning(
                "stage=request_execution status=timeout elapsed_ms=%.2f worker_active=%s",
                (perf_counter() - started) * 1000, not future.done(),
            )
            raise ServiceError(
                504, "timeout",
                "Request deadline exceeded. Work may still be finishing; it was not retried.",
            ) from exc

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=False)
