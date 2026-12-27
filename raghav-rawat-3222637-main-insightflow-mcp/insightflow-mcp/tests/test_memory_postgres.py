"""Opt-in tests against an explicitly configured dedicated memory database."""

from concurrent.futures import ThreadPoolExecutor
import os
from threading import Lock
from uuid import uuid4

import pytest

from backend.agents.graph import ExecutionPlan, run_workflow
from backend.agents.sql_agent import SQLResponse
from backend.config import get_memory_settings
from backend.services.conversation_memory import (
    ConversationNotFound,
    ConversationMemory,
    LOCAL_OWNER_ID,
    setup_memory_database,
)
from backend.services.sql_service import QueryResult


pytestmark = pytest.mark.skipif(
    os.getenv("RUN_MEMORY_DB_TESTS") != "1",
    reason="Set RUN_MEMORY_DB_TESTS=1 to use the dedicated MEMORY_DB_* PostgreSQL database.",
)


def test_checkpoint_resume_retention_deletion_and_thread_locking():
    settings = get_memory_settings()
    business_database = os.getenv("DB_NAME", "").strip()
    assert settings.database.name and settings.database.name != business_database
    setup_memory_database(settings)
    store = ConversationMemory(settings)
    conversation_id = None
    try:
        conversation = store.create_conversation(LOCAL_OWNER_ID)
        conversation_id = conversation["conversation_id"]

        def router(question, conversation_context=""):
            return ExecutionPlan(route="sql", sql_task="Re-query states SP and RJ.")

        def sql_runner(question):
            return SQLResponse(
                question, "SELECT fresh_evidence",
                QueryResult(["state", "customers"], [("SP", 100)], 100),
                None, None, 1,
            )

        request_id = str(uuid4())
        with store.lock(conversation_id):
            result = run_workflow(
                "Which states had the most customers?", request_id=request_id,
                router=router, sql_runner=sql_runner, checkpointer=store.checkpointer,
                thread_id=str(conversation_id),
            )
            store.append_turn(conversation_id, result.question, result, LOCAL_OWNER_ID)
        store.close()
        store = None
        store = ConversationMemory(settings)
        history = store.get_conversation(conversation_id, LOCAL_OWNER_ID)
        assert history["turn_count"] == 1
        assert history["turns"][0]["request_id"] == request_id
        assert list(store.checkpointer.list({
            "configurable": {"thread_id": str(conversation_id)},
        }))

        # Verify a process-independent PostgreSQL advisory lock serializes this thread.
        active, maximum = [0], [0]
        guard = Lock()

        def locked_operation(_):
            with store.lock(conversation_id):
                with guard:
                    active[0] += 1
                    maximum[0] = max(maximum[0], active[0])
                import time
                time.sleep(0.03)
                with guard:
                    active[0] -= 1

        with ThreadPoolExecutor(max_workers=2) as executor:
            list(executor.map(locked_operation, range(2)))
        assert maximum[0] == 1

        store.delete_conversation(conversation_id, LOCAL_OWNER_ID)
        with pytest.raises(ConversationNotFound):
            store.get_conversation(conversation_id, LOCAL_OWNER_ID)
    finally:
        if store is not None and conversation_id is not None:
            try:
                store.delete_conversation(conversation_id, LOCAL_OWNER_ID)
            except ConversationNotFound:
                pass
        if store is not None:
            store.close()
