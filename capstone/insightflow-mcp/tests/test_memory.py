"""Offline conversation memory, checkpoint continuity and API isolation tests."""

from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from uuid import UUID, uuid4

from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
import pytest

from backend.agents.graph import ExecutionPlan, run_workflow
from backend.agents.sql_agent import SQLResponse
from backend.agents.state import WorkflowResult
from backend.config import APISettings, DatabaseSettings, MemorySettings
from backend.api.models import QueryRequest
from backend.services import business_service
from backend.services.conversation_memory import (
    ConversationLimitReached,
    ConversationMemory,
    ConversationNotFound,
    LOCAL_OWNER_ID,
    _history_report,
)
from backend.services.sql_service import QueryResult
from backend.api.main import create_app


def _memory_settings(**changes):
    values = {
        "database": DatabaseSettings(
            host="localhost", port=5432, name="memory_test",
            user="memory_user", password="not-for-printing", sslmode="prefer",
        ),
        "max_turns": 4,
        "context_turns": 2,
        "max_context_chars": 5000,
        "max_message_chars": 4000,
        "max_conversations": 10,
        "retention_days": 30,
    }
    values.update(changes)
    return MemorySettings(**values)


class FakeMemory:
    def __init__(self, settings=None):
        self.settings = settings or _memory_settings()
        self.checkpointer = InMemorySaver()
        self.rows = {}
        self._locks = {}
        self._locks_guard = Lock()
        self._formatter = object.__new__(ConversationMemory)
        self._formatter.settings = self.settings

    def close(self):
        pass

    def ping(self):
        return True

    def _lock_for(self, conversation_id):
        with self._locks_guard:
            return self._locks.setdefault(conversation_id, Lock())

    @contextmanager
    def lock(self, conversation_id):
        with self._lock_for(conversation_id):
            yield

    def create_conversation(self, owner_id=LOCAL_OWNER_ID):
        now = datetime.now(timezone.utc)
        identifier = uuid4()
        row = {
            "conversation_id": identifier,
            "created_at": now,
            "updated_at": now,
            "expires_at": now + timedelta(days=self.settings.retention_days),
            "history": [],
        }
        self.rows[(owner_id, identifier)] = row
        return self._summary(row)

    def list_conversations(self, owner_id=LOCAL_OWNER_ID):
        rows = [
            row for (owner, _), row in self.rows.items()
            if owner == owner_id and row["expires_at"] > datetime.now(timezone.utc)
        ]
        return [self._summary(row) for row in rows]

    def get_conversation(self, conversation_id, owner_id=LOCAL_OWNER_ID):
        row = self._require(conversation_id, owner_id)
        summary = self._summary(row)
        summary["turns"] = summary.pop("history")
        return summary

    def require_conversation(self, conversation_id, owner_id=LOCAL_OWNER_ID):
        return {**self._summary(self._require(conversation_id, owner_id)),
                "history": deepcopy(self._require(conversation_id, owner_id)["history"])}

    def append_turn(self, conversation_id, question, result, owner_id=LOCAL_OWNER_ID):
        row = self._require(conversation_id, owner_id)
        if len(row["history"]) >= self.settings.max_turns:
            raise ConversationLimitReached("turn limit reached")
        row["history"].append({
            "request_id": result.request_id,
            "question": question[:self.settings.max_message_chars],
            "answer": result.final_answer[:self.settings.max_message_chars],
            "route": result.route,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "citations": [
                {"citation_id": item.get("citation_id", ""),
                 "citation": item.get("citation", "")}
                for item in result.rag_sources[:10]
            ],
            "evidence": {
                "sql_columns": result.sql_columns,
                "sql_row_count": len(result.sql_rows),
                "sql_row_limit": result.sql_row_limit,
                "sql_query_sha256": None,
                "rag_source_count": len(result.rag_sources),
                "sql_rows": json.loads(json.dumps(result.sql_rows[:20], default=str)),
                "metrics": json.loads(json.dumps(result.metrics, default=str)),
                "report": _history_report(
                    result.report, self.settings.max_message_chars, self._formatter._redact,
                ),
            },
        })
        row["updated_at"] = datetime.now(timezone.utc)
        row["expires_at"] = row["updated_at"] + timedelta(days=self.settings.retention_days)
        return self._summary(row)

    def delete_conversation(self, conversation_id, owner_id=LOCAL_OWNER_ID):
        with self.lock(conversation_id):
            self._require(conversation_id, owner_id)
            del self.rows[(owner_id, conversation_id)]
            self.checkpointer.delete_thread(str(conversation_id))

    def purge_expired(self):
        return 0

    def format_context(self, history):
        return ConversationMemory.format_context(self._formatter, history)

    def _require(self, conversation_id, owner_id):
        row = self.rows.get((owner_id, conversation_id))
        if row is None or row["expires_at"] <= datetime.now(timezone.utc):
            raise ConversationNotFound("Conversation was not found.")
        return row

    @staticmethod
    def _summary(row):
        return {
            "conversation_id": row["conversation_id"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "expires_at": row["expires_at"],
            "history": deepcopy(row["history"]),
            "turn_count": len(row["history"]),
        }


def _workflow_result(question, request_id, answer="Fresh database evidence."):
    return WorkflowResult(
        question=question, request_id=request_id, route="sql", plan={},
        final_answer=answer, sql="SELECT guarded", sql_columns=["state", "customers"],
        sql_rows=[("SP", 41_746)], sql_row_limit=100, rag_sources=[],
        metrics={"total_revenue": Decimal("123.4500")},
        report={
            "title": "Business report",
            "executive_summary": "Revenue results are available.",
            "key_metrics": {"total_revenue": Decimal("123.4500")},
            "major_findings": {"quantitative": ["Revenue totals 123.4500."], "qualitative": []},
            "recommendations": ["Review the returned revenue result."],
            "limitations": ["Figures cover the returned query scope."],
            "supporting_evidence": {"rag_sources": [{"text": "must not persist"}]},
        },
        activity_log=[], errors=[], partial_success=False, agents_executed=["sql"],
        pending_tasks=[], step_count=3,
    )


def _enabled_api(monkeypatch, memory, settings=None, workflow=None):
    monkeypatch.setattr("backend.api.main.initialize_embeddings", lambda: None)
    monkeypatch.setattr("backend.api.main.get_memory_settings", lambda: memory.settings)
    monkeypatch.setattr(business_service, "_configuration", lambda *_: None)
    monkeypatch.setattr(
        business_service, "run_workflow",
        workflow or (lambda question, request_id, **_: _workflow_result(question, request_id)),
    )
    return create_app(
        settings or APISettings(memory_enabled=True),
        memory_store_factory=lambda _: memory,
    )


def _local_client(application):
    return TestClient(application, client=("127.0.0.1", 53123))


def test_query_request_validates_and_canonicalizes_conversation_uuid():
    identifier = uuid4()
    assert QueryRequest.model_validate({
        "question": "follow-up", "conversation_id": str(identifier).upper(),
    }).conversation_id == str(identifier)
    for value in ("", "not-a-uuid", 42):
        with pytest.raises(ValueError):
            QueryRequest.model_validate({"question": "follow-up", "conversation_id": value})
    with pytest.raises(ValueError):
        QueryRequest.model_validate({"question": "follow-up", "unexpected": True})


def test_memory_configuration_is_independent_bounded_and_local_only(monkeypatch):
    from backend.config import get_memory_settings

    monkeypatch.setattr("backend.config._load_environment", lambda: None)
    for key, value in {
        "DB_NAME": "olist", "DB_USER": "business_owner", "SQL_DB_USER": "readonly",
        "MEMORY_DB_NAME": "insightflow_memory", "MEMORY_DB_USER": "memory_role",
        "MEMORY_DB_PASSWORD": "must-not-appear",
    }.items():
        monkeypatch.setenv(key, value)
    settings = get_memory_settings()
    assert settings.database.name == "insightflow_memory"
    assert settings.max_turns == 50 and settings.context_turns == 8
    assert "must-not-appear" not in repr(settings)
    monkeypatch.setenv("MEMORY_DB_NAME", "olist")
    with pytest.raises(ValueError, match="separate database"):
        get_memory_settings()
    with pytest.raises(ValueError, match="local mode"):
        APISettings(environment="deployed", api_key="key", memory_enabled=True)
    with pytest.raises(ValueError, match="local_single_user"):
        APISettings(memory_mode="multi_user")


def test_history_context_is_bounded_and_prior_text_is_untrusted():
    helper = object.__new__(ConversationMemory)
    helper.settings = _memory_settings(context_turns=2, max_context_chars=500)
    history = [
        {"question": f"q{index}", "answer": f"a{index}"} for index in range(5)
    ]
    encoded = helper.format_context(history)
    assert len(encoded) <= helper.settings.max_context_chars
    parsed = json.loads(encoded)
    assert len(parsed) == 2
    assert parsed[-1]["question"] == "q4"
    assert parsed[-1]["prior_answer_reference_only"] == "a4"
    private = helper.format_context([{
        "question": "Contact person@example.com",
        "answer": "Phone +55 (11) 91234-5678",
    }])
    assert "person@example.com" not in private
    assert "91234-5678" not in private
    stored = ConversationMemory._conversation_dict({
        "conversation_id": uuid4(), "created_at": datetime.now(timezone.utc),
        "updated_at": datetime.now(timezone.utc), "expires_at": datetime.now(timezone.utc),
        "history": [{
            "question": "Contact person@example.com",
            "answer": "Call +55 (11) 91234-5678",
            "citations": [{"citation_id": "S1", "citation": "person@example.com"}],
        }],
    })
    assert "person@example.com" not in str(stored["history"])
    assert "91234-5678" not in str(stored["history"])


def test_checkpointer_continuity_resolves_followup_and_resets_turn_state():
    saver = InMemorySaver()
    observed_context = []

    def router(question, conversation_context=""):
        observed_context.append((question, conversation_context))
        if question.startswith("Which five"):
            return ExecutionPlan(route="sql", sql_task=question)
        if question.startswith("Which of those"):
            assert "SP" in conversation_context
            return ExecutionPlan(
                route="sql",
                sql_task="Calculate current average order value for states SP and RJ.",
            )
        return ExecutionPlan(route="unsupported")

    def sql_runner(question):
        if "average order value" in question:
            return SQLResponse(
                question, "SELECT fresh_aov",
                QueryResult(["state", "average_order_value"], [
                    ("SP", Decimal("125.00")),
                ], 100), None, None, 1,
            )
        return SQLResponse(
            question, "SELECT fresh_customers",
            QueryResult(["state", "customers"], [("SP", 100), ("RJ", 90)], 100),
            None, None, 1,
        )

    first = run_workflow(
        "Which five states have the highest number of customers?",
        request_id=str(uuid4()), router=router, sql_runner=sql_runner,
        checkpointer=saver, thread_id="conversation-one",
    )
    context = json.dumps([{
        "question": first.question,
        "answer": first.final_answer,
    }])
    second = run_workflow(
        "Which of those states has the highest average order value?",
        request_id=str(uuid4()), router=router, sql_runner=sql_runner,
        checkpointer=saver, thread_id="conversation-one",
        conversation_context=context,
    )
    assert second.sql == "SELECT fresh_aov"
    assert second.sql_rows == [("SP", Decimal("125.00"))]
    assert len(second.activity_log) == 3 and second.step_count == 3
    assert "Which five states" in observed_context[1][1]
    isolated = run_workflow(
        "unsupported follow-up", request_id=str(uuid4()), router=router,
        checkpointer=saver, thread_id="conversation-two",
    )
    assert isolated.sql_rows == []
    assert isolated.route == "unsupported"


def test_checkpointed_turn_does_not_inherit_prior_agent_errors():
    saver = InMemorySaver()

    failed = run_workflow(
        "Analyze complaints and compare revenue.",
        request_id=str(uuid4()),
        router=lambda _: ExecutionPlan(
            route="hybrid", sql_task="Revenue", rag_task="Feedback",
        ),
        sql_runner=lambda task: SQLResponse(
            task, "SELECT COUNT(*) AS order_count",
            QueryResult(["order_count"], [(1,)], 100), None, None, 1,
        ),
        rag_runner=lambda _: (_ for _ in ()).throw(RuntimeError("private retrieval failure")),
        checkpointer=saver, thread_id="same-conversation",
    )
    assert failed.errors[0]["agent"] == "rag"

    current_request_id = str(uuid4())
    succeeded = run_workflow(
        "How many orders?",
        request_id=current_request_id,
        router=lambda _: ExecutionPlan(route="sql", sql_task="Count orders"),
        sql_runner=lambda task: SQLResponse(
            task, "SELECT COUNT(*) AS order_count",
            QueryResult(["order_count"], [(1,)], 100), None, None, 1,
        ),
        checkpointer=saver, thread_id="same-conversation",
    )
    assert succeeded.request_id == current_request_id
    assert succeeded.errors == []
    assert [entry["agent"] for entry in succeeded.activity_log] == ["supervisor", "sql", "finalize"]
    assert succeeded.step_count == 3
    assert succeeded.agents_executed == ["sql"]


def test_conversation_api_create_continue_list_resume_and_delete(monkeypatch):
    memory = FakeMemory()
    calls = []

    def workflow(question, request_id, **kwargs):
        calls.append((question, kwargs))
        return _workflow_result(question, request_id)

    application = _enabled_api(monkeypatch, memory, workflow=workflow)
    with _local_client(application) as client:
        created = client.post("/api/v1/conversations")
        assert created.status_code == 200
        conversation_id = created.json()["conversation_id"]
        first = client.post("/api/v1/query", json={
            "question": "Which five states have the most customers?",
            "conversation_id": conversation_id,
        })
        assert first.status_code == 200
        assert first.json()["conversation_id"] == conversation_id
        assert calls[0][1]["thread_id"] == conversation_id
        assert calls[0][1]["checkpointer"] is memory.checkpointer
    restarted_application = _enabled_api(monkeypatch, memory, workflow=workflow)
    with _local_client(restarted_application) as client:
        resumed = client.post("/api/v1/query", json={
            "question": "Which of those has the highest average order value?",
            "conversation_id": conversation_id,
        })
        assert resumed.status_code == 200
        history = client.get(f"/api/v1/conversations/{conversation_id}")
        assert history.status_code == 200
        assert history.json()["turn_count"] == 2
        assert history.json()["turns"][0]["question"].startswith("Which five")
        assert history.json()["turns"][0]["evidence"]["sql_row_count"] == 1
        evidence = history.json()["turns"][0]["evidence"]
        assert evidence["sql_row_limit"] == 100
        assert evidence["sql_rows"] == [["SP", 41746]]
        assert evidence["metrics"]["total_revenue"] == "123.4500"
        assert evidence["report"]["recommendations"] == ["Review the returned revenue result."]
        assert "supporting_evidence" not in evidence["report"]
        assert len(client.get("/api/v1/conversations").json()["conversations"]) == 1
        deleted = client.delete(f"/api/v1/conversations/{conversation_id}")
        assert deleted.status_code == 200 and deleted.json()["deleted"]
        assert client.get(f"/api/v1/conversations/{conversation_id}").status_code == 404


def test_query_without_id_creates_conversation_and_legacy_without_memory_is_stateless(monkeypatch):
    memory = FakeMemory()
    application = _enabled_api(monkeypatch, memory)
    with _local_client(application) as client:
        response = client.post("/api/v1/query", json={"question": "A new question"})
        assert response.status_code == 200
        assert UUID(response.json()["conversation_id"])

    monkeypatch.setattr("backend.api.main.initialize_embeddings", lambda: None)
    monkeypatch.setattr(business_service, "_configuration", lambda *_: None)
    monkeypatch.setattr(business_service, "run_workflow", lambda question, request_id, **_: (
        _workflow_result(question, request_id)
    ))
    with TestClient(create_app(APISettings())) as client:
        response = client.post("/api/v1/query", json={"question": "Legacy question"})
        assert response.status_code == 200
        assert "conversation_id" not in response.json()


def test_conversations_reject_remote_clients_invalid_ids_and_missing_database(monkeypatch):
    memory = FakeMemory()
    application = _enabled_api(monkeypatch, memory)
    with TestClient(application, client=("192.0.2.5", 53123)) as client:
        response = client.post("/api/v1/conversations")
        assert response.status_code == 403
        assert response.json()["error"]["category"] == "authorization"
    with _local_client(application) as client:
        invalid_body = client.post("/api/v1/query", json={
            "question": "Follow up", "conversation_id": "invalid",
        })
        assert invalid_body.status_code == 422
        invalid_path = client.get("/api/v1/conversations/not-a-uuid")
        assert invalid_path.status_code == 422

    monkeypatch.setattr("backend.api.main.initialize_embeddings", lambda: None)
    broken = create_app(
        APISettings(memory_enabled=True),
        memory_store_factory=lambda _: (_ for _ in ()).throw(RuntimeError("db secret")),
    )
    with pytest.raises(RuntimeError, match="Conversation memory initialization failed"):
        with _local_client(broken):
            pass


def test_turn_limit_and_same_thread_concurrency_are_enforced(monkeypatch):
    memory = FakeMemory(_memory_settings(max_turns=1))
    active, maximum = [0], [0]
    stats_lock = Lock()

    def workflow(question, request_id, **kwargs):
        with stats_lock:
            active[0] += 1
            maximum[0] = max(maximum[0], active[0])
        import time
        time.sleep(0.04)
        with stats_lock:
            active[0] -= 1
        return _workflow_result(question, request_id)

    application = _enabled_api(monkeypatch, memory, workflow=workflow)
    with _local_client(application) as client:
        conversation_id = client.post("/api/v1/conversations").json()["conversation_id"]
        first = client.post("/api/v1/query", json={
            "question": "First turn", "conversation_id": conversation_id,
        })
        assert first.status_code == 200
        limited = client.post("/api/v1/query", json={
            "question": "Over limit", "conversation_id": conversation_id,
        })
        assert limited.status_code == 409
        assert len(memory.get_conversation(UUID(conversation_id))["turns"]) == 1

    memory = FakeMemory(_memory_settings(max_turns=4))
    calls = [0]
    barrier_lock = Lock()

    def concurrent_workflow(question, request_id, **kwargs):
        with barrier_lock:
            calls[0] += 1
            active[0] += 1
            maximum[0] = max(maximum[0], active[0])
        import time
        time.sleep(0.05)
        with barrier_lock:
            active[0] -= 1
        return _workflow_result(question, request_id)

    application = _enabled_api(monkeypatch, memory, workflow=concurrent_workflow)
    with _local_client(application) as client:
        conversation_id = client.post("/api/v1/conversations").json()["conversation_id"]
        with ThreadPoolExecutor(max_workers=2) as executor:
            responses = list(executor.map(
                lambda question: client.post("/api/v1/query", json={
                    "question": question, "conversation_id": conversation_id,
                }),
                ("Concurrent A", "Concurrent B"),
            ))
        assert [response.status_code for response in responses] == [200, 200]
        assert calls[0] == 2 and maximum[0] == 1
        assert len(memory.get_conversation(UUID(conversation_id))["turns"]) == 2
