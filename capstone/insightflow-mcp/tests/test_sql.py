"""Offline coverage of schema prompts, fail-closed AST rules and execution/retries."""

import json
from hashlib import sha256
from types import SimpleNamespace

import psycopg
import pytest

from backend import config
from backend.agents import sql_agent
from backend.database import DatabaseConnectionError
from backend.services import sql_service as service


VALID = "SELECT COUNT(*) AS order_count FROM public.olist_orders_dataset"


def sample_schema():
    return tuple(
        service.TableSchema(
            name, (("order_id", "text"),), ("PRIMARY KEY (order_id)",),
            ("FOREIGN KEY (order_id) REFERENCES olist_orders_dataset(order_id)",)
            if name == "olist_order_items_dataset" else (),
        )
        for name in sorted(service.APPROVED_TABLES)
    )


class FakeCursor:
    def __init__(self, connection):
        self.connection = connection
        self.commands = connection.commands
        self.description = [SimpleNamespace(name="order_count")]
        self.last_query = ""

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def execute(self, query, params=None):
        self.commands.append((query, params))
        self.last_query = query
        if query.startswith("SELECT * FROM (") and self.connection.error:
            raise self.connection.error

    def fetchone(self):
        if "rolsuper" in self.last_query:
            return self.connection.role_flags
        return (self.connection.overprivileged,)

    def fetchall(self):
        if "pg_attribute" in self.last_query:
            return self.connection.column_rows
        if "pg_constraint" in self.last_query:
            return self.connection.constraint_rows
        raise AssertionError("Unexpected fetchall")

    def fetchmany(self, count):
        self.connection.fetch_count = count
        return self.connection.rows[:count]


class FakeConnection:
    def __init__(self, error=None):
        self.commands = []
        self.read_only = False
        self.info = SimpleNamespace(server_version=180000)
        self.error = error
        self.role_flags = (False,) * 5
        self.overprivileged = False
        self.rows = [(f"order-{i}",) for i in range(200)]
        self.fetch_count = None
        self.closed = False
        self.rolled_back = False
        self.column_rows = [(name, "order_id", "text") for name in sorted(service.APPROVED_TABLES)]
        self.constraint_rows = [
            ("olist_orders_dataset", "p", "PRIMARY KEY (order_id)"),
            ("olist_order_items_dataset", "f", "FOREIGN KEY (order_id) REFERENCES olist_orders_dataset(order_id)"),
        ]

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_args):
        self.rolled_back = exc_type is not None
        self.close()
        return False

    def cursor(self):
        return FakeCursor(self)

    def close(self):
        self.closed = True


def test_schema_extraction_and_prompt_use_actual_columns_and_constraints():
    connection = FakeConnection()
    schema = service.inspect_schema(connection)
    prompt = service.format_schema(schema)
    assert len(schema) == 9
    assert "public.olist_orders_dataset (order_id text)" in prompt
    assert "PRIMARY KEY (order_id)" in prompt
    assert "FOREIGN KEY (order_id) REFERENCES" in prompt
    assert "SUM(olist_order_items_dataset.price)" in prompt
    assert "freight_value is separate" in prompt
    assert "LEFT JOIN" in prompt
    assert "order_purchase_timestamp" in prompt
    assert "'delivered'" in prompt and "'canceled'" in prompt
    assert all(params == (sorted(service.APPROVED_TABLES),) for _, params in connection.commands)


def test_missing_schema_table_is_an_error():
    connection = FakeConnection()
    connection.column_rows = connection.column_rows[:-1]
    with pytest.raises(service.SQLSchemaError, match="missing"):
        service.inspect_schema(connection)


@pytest.mark.parametrize("query", [
    VALID,
    "SELECT count(*) FROM olist_orders_dataset",
    "SELECT SUM(i.price) FROM olist_order_items_dataset i "
    "JOIN olist_orders_dataset o ON i.order_id=o.order_id "
    "JOIN olist_customers_dataset c ON c.customer_id=o.customer_id "
    "WHERE o.order_status='delivered' "
    "HAVING COUNT(DISTINCT c.customer_unique_id) >= 10",
    "SELECT c.customer_state, COUNT(DISTINCT o.order_id) FROM olist_customers_dataset c "
    "JOIN olist_orders_dataset o USING (customer_id) GROUP BY c.customer_state "
    "HAVING COUNT(DISTINCT c.customer_unique_id) >= 10 ORDER BY 2 DESC LIMIT 5",
    "SELECT date_trunc('month', o.order_purchase_timestamp), COUNT(*) "
    "FROM olist_orders_dataset o JOIN olist_customers_dataset c USING (customer_id) "
    "GROUP BY date_trunc('month', o.order_purchase_timestamp) "
    "HAVING COUNT(DISTINCT c.customer_unique_id) >= 10",
    "SELECT date_trunc('month', o.order_purchase_timestamp) AS month, "
    "SUM(i.price) AS revenue FROM olist_orders_dataset o "
    "JOIN olist_order_items_dataset i USING (order_id) "
    "JOIN olist_customers_dataset c USING (customer_id) "
    "GROUP BY date_trunc('month', o.order_purchase_timestamp) "
    "HAVING COUNT(DISTINCT c.customer_unique_id) >= 10 ORDER BY month",
    "SELECT COALESCE(round(AVG(price)::numeric, 2), 0) FROM olist_order_items_dataset",
    "SELECT COUNT(*) FROM olist_orders_dataset o "
    "JOIN olist_customers_dataset c USING (customer_id) "
    "WHERE o.order_status IN ('delivered','canceled') "
    "HAVING COUNT(DISTINCT c.customer_unique_id) >= 10",
    "SELECT COUNT(*) FROM olist_orders_dataset o "
    "JOIN olist_customers_dataset c USING (customer_id) "
    "WHERE o.order_status LIKE '%cancel%' "
    "HAVING COUNT(DISTINCT c.customer_unique_id) >= 10",
])
def test_valid_analytics_selects(query):
    validated = service.validate_sql(query)
    assert "ONLY public." in validated
    assert service.validate_sql(validated) == validated


@pytest.mark.parametrize("query", [
    "SELECT customer_id FROM olist_customers_dataset",
    "SELECT customer_unique_id FROM olist_customers_dataset",
    "SELECT customer_zip_code_prefix FROM olist_customers_dataset",
    "SELECT customer_city FROM olist_customers_dataset",
    "SELECT review_comment_message FROM olist_order_reviews_dataset",
    "SELECT geolocation_lat FROM olist_geolocation_dataset",
    "SELECT customer_state FROM olist_customers_dataset",
    "SELECT customer_state, COUNT(*) FROM olist_customers_dataset GROUP BY customer_state",
    "SELECT customer_state, COUNT(*) FROM olist_customers_dataset "
    "GROUP BY customer_state HAVING COUNT(DISTINCT customer_unique_id) >= 5",
    "SELECT customer_state, COUNT(*) FROM olist_customers_dataset "
    "GROUP BY customer_state HAVING COUNT(DISTINCT customer_unique_id) >= 10 "
    "OR COUNT(*) > 0",
    "SELECT COUNT(*) FROM olist_orders_dataset WHERE customer_id = 'customer-1'",
    "SELECT COUNT(*) FROM olist_orders_dataset o "
    "JOIN olist_customers_dataset c USING (customer_id) "
    "WHERE o.order_id = 'order-1' "
    "HAVING COUNT(DISTINCT c.customer_unique_id) >= 10",
    "SELECT COUNT(*) FILTER (WHERE customer_id = 'customer-1') "
    "FROM olist_orders_dataset",
])
def test_pii_sensitive_and_unsuppressed_outputs_are_rejected(query):
    with pytest.raises(service.SQLValidationError):
        service.validate_sql(query)


@pytest.mark.parametrize("query", [
    "SELECT o.order_purchase_timestamp, SUM(i.price) "
    "FROM olist_orders_dataset o JOIN olist_order_items_dataset i USING(order_id) "
    "GROUP BY o.order_purchase_timestamp",
    "SELECT c.customer_unique_id, SUM(i.price) "
    "FROM olist_customers_dataset c "
    "JOIN olist_orders_dataset o USING(customer_id) "
    "JOIN olist_order_items_dataset i USING(order_id) "
    "GROUP BY c.customer_unique_id",
])
def test_raw_timestamp_and_customer_identifier_grouping_remain_prohibited(query):
    with pytest.raises(service.SQLPrivacyError):
        service.validate_sql(query)


@pytest.mark.parametrize("query", [
    "DELETE FROM olist_orders_dataset",
    "UPDATE olist_orders_dataset SET order_status='canceled'",
    "DROP TABLE olist_orders_dataset",
    "INSERT INTO olist_orders_dataset(order_id) VALUES('x')",
    "TRUNCATE olist_orders_dataset",
    "COPY olist_orders_dataset TO STDOUT",
    "CALL pg_catalog.pg_sleep(1)",
    "DO $$ BEGIN END $$",
    "ALTER TABLE olist_orders_dataset ADD COLUMN x text",
    "CREATE TABLE x (id integer)",
    "SELECT 1; SELECT 2",
    "SELECT * INTO temp_table FROM olist_orders_dataset",
    "SELECT * FROM olist_orders_dataset FOR UPDATE",
    "SELECT * FROM olist_orders_dataset FOR SHARE",
    "WITH x AS (SELECT * FROM olist_orders_dataset) SELECT * FROM x",
    "WITH RECURSIVE x AS (SELECT 1) SELECT * FROM x",
    "WITH x AS (DELETE FROM olist_orders_dataset RETURNING *) SELECT * FROM x",
    "SELECT pg_sleep(1)",
    "SELECT pg_read_file('file')",
    "SELECT dblink('host=x', 'SELECT 1')",
    "SELECT set_config('search_path','public',false)",
    "SELECT public.sum(price) FROM olist_order_items_dataset",
    "SELECT * FROM pg_catalog.pg_class",
    "SELECT * FROM information_schema.tables",
    "SELECT * FROM private.olist_orders_dataset",
    "SELECT * FROM unapproved_table",
    "SELECT * FROM olist_orders_dataset WHERE order_id IN (SELECT relname FROM pg_class)",
    "SELECT * FROM olist_orders_dataset o JOIN pg_catalog.pg_roles r ON true",
    "SELECT * FROM (SELECT * FROM private.olist_orders_dataset) x",
    "SELECT $1 FROM olist_orders_dataset",
    "SELECT %(column)s FROM olist_orders_dataset",
    "SELECT * FROM generate_series(1, 10)",
    "SELECT price::public.custom_type FROM olist_order_items_dataset",
    "SELECT price::regclass FROM olist_order_items_dataset",
    "SELECT ARRAY[1,2]",
    "SELECT count(*) OVER () FROM olist_orders_dataset",
    "SELECT order_id COLLATE \"C\" FROM olist_orders_dataset",
    "SELECT * FROM olist_orders_dataset TABLESAMPLE SYSTEM(1)",
    "SELECT 1 UNION SELECT 2",
    "SELECT 1 OPERATOR(public.+) 2",
    "SELECT order_id FROM olist_orders_dataset ORDER BY order_id USING ~",
    "SELECT * FROM olist_orders_dataset, LATERAL (SELECT 1) x",
    "SELECT SUM((SELECT pg_sleep(1))) FROM olist_order_items_dataset",
    "SELECT 1 OPERATOR(public.=) ANY (SELECT 1)",
    "SELECT ARRAY(SELECT order_id FROM olist_orders_dataset)",
])
def test_rejects_unsafe_or_unsupported_ast_everywhere(query):
    with pytest.raises(service.SQLValidationError):
        service.validate_sql(query)


@pytest.mark.parametrize("query", ["", "not sql", "SELECT " + "x" * 20_001])
def test_invalid_or_oversized_sql(query):
    with pytest.raises(service.SQLValidationError):
        service.validate_sql(query)


@pytest.fixture
def executor_setup(monkeypatch):
    connection = FakeConnection()
    settings = SimpleNamespace(
        database=object(), statement_timeout_ms=10000,
        transaction_timeout_ms=15000, max_rows=100,
    )
    monkeypatch.setattr(service, "get_sql_settings", lambda: settings)
    monkeypatch.setattr(service, "connect_database", lambda _settings: connection)
    return connection


def test_executor_readonly_timeouts_outer_row_limit_and_cleanup(executor_setup):
    result = service.execute_sql(VALID + " LIMIT 1000000")
    connection = executor_setup
    assert connection.read_only
    assert connection.closed
    assert len(result.rows) == 100 and connection.fetch_count == 100
    assert result.columns == ["order_count"]
    assert connection.commands[0][1] == ("10000",)
    assert "statement_timeout" in connection.commands[0][0]
    assert "search_path', 'pg_catalog'" in connection.commands[0][0]
    assert any("transaction_timeout" in command for command, _ in connection.commands)
    assert connection.commands[-1][0].endswith("AS insightflow_result LIMIT 100")
    assert connection.commands[-1][1] is None


def test_old_server_skips_transaction_timeout(executor_setup):
    executor_setup.info.server_version = 160000
    service.execute_sql(VALID)
    assert not any("transaction_timeout" in command for command, _ in executor_setup.commands)


@pytest.mark.parametrize("superuser,overprivileged", [(True, False), (False, True)])
def test_executor_rejects_privileged_roles(executor_setup, superuser, overprivileged):
    executor_setup.role_flags = (superuser, False, False, False, False)
    executor_setup.overprivileged = overprivileged
    with pytest.raises(service.SQLRoleError):
        service.execute_sql(VALID)
    assert executor_setup.closed and executor_setup.rolled_back
    assert not any(command.startswith("SELECT * FROM (") for command, _ in executor_setup.commands)


def test_executor_validation_happens_before_connection(executor_setup):
    with pytest.raises(service.SQLValidationError):
        service.execute_sql("DELETE FROM olist_orders_dataset")
    assert not executor_setup.commands


def test_missing_token_boundary_never_reaches_database(executor_setup):
    with pytest.raises(service.SQLValidationError, match="could not be parsed"):
        service.execute_sql(
            "SELECT SUM(price) AS revenueFROM public.olist_order_items_dataset"
        )
    assert not executor_setup.commands


def test_serialized_sql_is_reparsed_before_execution(executor_setup, monkeypatch):
    monkeypatch.setattr(
        service, "RawStream",
        lambda: lambda _node: "SELECT SUM(price) AS revenueFROM public.olist_order_items_dataset",
    )
    with pytest.raises(service.SQLValidationError, match="serialization"):
        service.execute_sql(VALID)
    assert not executor_setup.commands


def test_role_verification_wildcards_are_bound_not_literal(executor_setup):
    service.execute_sql(VALID)
    query, params = next(
        (query, params) for query, params in executor_setup.commands
        if "has_table_privilege" in query
    )
    assert query.count("%s") == 4
    assert params == (
        "pg_toast%", sorted(service.APPROVED_TABLES), "pg_temp%", "pg_toast%"
    )
    assert "pg_toast%" not in query and "pg_temp%" not in query


@pytest.mark.parametrize("error", [
    psycopg.ProgrammingError("private parameter binding details"),
    TypeError("private Python-side details"),
])
def test_client_failures_have_no_fake_sqlstate_and_are_sanitized(executor_setup, error):
    executor_setup.error = error
    with pytest.raises(service.SQLExecutionError) as captured:
        service.execute_sql(VALID)
    assert captured.value.stage == "query execution"
    assert type(error).__name__ in str(captured.value)
    assert "SQLSTATE unknown" not in str(captured.value)
    assert "private" not in str(captured.value)
    assert executor_setup.rolled_back and executor_setup.closed


def test_executor_wraps_exact_canonical_statement(executor_setup):
    raw = "SELECT SUM(price) AS revenue\nFROM public.olist_order_items_dataset;"
    canonical = service.validate_sql(raw)
    service.execute_sql(canonical)
    assert executor_setup.commands[-1] == (
        f"SELECT * FROM ({canonical}) AS insightflow_result LIMIT 100", None,
    )
    assert "AS revenue FROM" in canonical


def test_query_error_rolls_back_and_is_sanitized(executor_setup):
    executor_setup.error = psycopg.errors.UndefinedColumn("secret error contents")
    with pytest.raises(service.SQLQueryError) as captured:
        service.execute_sql(VALID)
    assert captured.value.recoverable
    assert captured.value.sqlstate == "42703"
    assert "secret" not in str(captured.value)
    assert executor_setup.rolled_back and executor_setup.closed


def test_percent_literals_execute_without_parameter_interpolation(executor_setup):
    service.execute_sql(
        "SELECT COUNT(*) FROM olist_orders_dataset o "
        "JOIN olist_customers_dataset c USING (customer_id) "
        "WHERE o.order_status LIKE '%cancel%' "
        "HAVING COUNT(DISTINCT c.customer_unique_id) >= 10"
    )
    assert "'%cancel%'" in executor_setup.commands[-1][0]
    assert executor_setup.commands[-1][1] is None


def test_interrupted_connection_is_distinct_from_query_error(executor_setup):
    executor_setup.error = psycopg.OperationalError("private connection details")
    with pytest.raises(DatabaseConnectionError, match="interrupted"):
        service.execute_sql(VALID)
    assert executor_setup.rolled_back and executor_setup.closed


def test_sql_credentials_are_required_and_phase1_is_independent(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    monkeypatch.setenv("DB_NAME", "test_db")
    monkeypatch.setenv("DB_USER", "test_user")
    monkeypatch.delenv("SQL_DB_USER", raising=False)
    assert config.get_database_settings().name == "test_db"
    with pytest.raises(ValueError, match="SQL_DB_USER"):
        config.get_sql_settings()


class FakeGroq:
    def __init__(self, payloads):
        self.payloads = iter(payloads)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls.append(kwargs)
        payload = next(self.payloads)
        if isinstance(payload, Exception):
            raise payload
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))]
        )


@pytest.fixture
def agent_config(monkeypatch):
    monkeypatch.setattr(sql_agent, "get_groq_settings", lambda: SimpleNamespace(
        api_key="not-a-real-key", model="test-model"
    ))


def run_agent(client, executor, question="How many orders?"):
    return sql_agent.answer_sql_question(
        question, client=client, schema_provider=sample_schema, executor=executor,
    )


def test_sql_agent_redacts_identifiers_before_groq(agent_config):
    client = FakeGroq([{"sql": VALID, "reason": None}])
    result = run_agent(
        client, lambda _: service.QueryResult(["order_count"], [(1,)], 100),
        "How many orders for person@example.com?",
    )
    assert result.error is None
    assert "person@example.com" not in client.calls[0]["messages"][-1]["content"]
    assert "person@example.com" not in result.question


@pytest.mark.parametrize("category,code", [
    ("Undefined column", "42703"), ("SQL syntax error", "42601"),
])
def test_correction_retries_and_schema_prompt(agent_config, category, code):
    client = FakeGroq([
        {"sql": "SELECT COUNT(wrong) FROM olist_orders_dataset", "reason": None},
        {"sql": VALID, "reason": None},
    ])
    calls = []

    def executor(sql):
        calls.append(sql)
        if len(calls) == 1:
            raise service.SQLQueryError(category, code, True)
        return service.QueryResult(["order_count"], [(1,)], 100)

    result = run_agent(client, executor)
    assert result.error is None and result.attempts == 2
    assert len(calls) == 2
    assert "Business definitions" in client.calls[0]["messages"][0]["content"]
    assert code in client.calls[1]["messages"][-1]["content"]
    assert all("ONLY public." in sql for sql in calls)
    assert result.generated_sql == calls[-1]


def test_maximum_three_attempts(agent_config):
    client = FakeGroq([{"sql": VALID, "reason": None}] * 3)

    def executor(_sql):
        raise service.SQLQueryError("Invalid aggregation", "42803", True)

    result = run_agent(client, executor)
    assert result.attempts == 3 and len(client.calls) == 3
    assert result.error_category == "query"


def test_unsafe_sql_is_not_retried_or_executed(agent_config):
    client = FakeGroq([{"sql": "DELETE FROM olist_orders_dataset", "reason": None}])

    def executor(_sql):
        raise AssertionError("Unsafe SQL must not execute")

    result = run_agent(client, executor)
    assert result.error_category == "read_only" and result.attempts == 1
    assert len(client.calls) == 1


@pytest.mark.parametrize(("sql", "category"), [
    ("SELECT customer_id FROM olist_customers_dataset", "privacy"),
    ("SELECT customer_zip_code_prefix FROM olist_customers_dataset", "privacy"),
    ("DELETE FROM olist_orders_dataset", "read_only"),
])
def test_sql_policy_refusals_are_categorized_and_never_execute(agent_config, sql, category):
    calls = []
    result = run_agent(
        FakeGroq([{"sql": sql, "reason": None}]),
        lambda query: (calls.append(query), pytest.fail("Prohibited query reached executor.")),
        question="A privacy-sensitive or mutating request.",
    )
    assert result.error_category == category
    assert calls == []


@pytest.mark.parametrize("error,category", [
    (DatabaseConnectionError("private host/password details"), "connection"),
    (service.SQLQueryError("Statement timeout", "57014", False), "query"),
    (service.SQLRoleError("Use a read-only role"), "role"),
    (service.SQLExecutionError("role verification", "ProgrammingError"), "execution"),
])
def test_nonrecoverable_errors_do_not_retry(agent_config, error, category):
    client = FakeGroq([{"sql": VALID, "reason": None}])

    def executor(_sql):
        raise error

    result = run_agent(client, executor)
    assert result.attempts == 1 and result.error_category == category
    assert "private" not in result.error


def test_empty_results_are_success(agent_config):
    result = run_agent(
        FakeGroq([{"sql": VALID, "reason": None}]),
        lambda _: service.QueryResult(["order_count"], [], 100),
    )
    assert result.error is None and result.result.rows == []


def test_unsupported_question_and_groq_failure(agent_config):
    unsupported = run_agent(
        FakeGroq([{
            "sql": None, "reason": "Not an Olist business question",
            "refusal_type": "unsupported",
        }]),
        lambda _: pytest.fail("Refusal must not execute"),
        question="Write a poem",
    )
    assert unsupported.error_category == "unsupported"
    failed = run_agent(
        FakeGroq([RuntimeError("secret API detail")]), lambda _: None,
    )
    assert failed.error_category == "generation"
    assert "secret" not in failed.error


@pytest.mark.parametrize(("kind", "sql", "expected"), [
    ("privacy", "Show individual customers.", "privacy"),
    ("read_only", "Delete business data.", "read_only"),
])
def test_sql_structured_refusal_categories_are_preserved(agent_config, kind, sql, expected):
    result = run_agent(
        FakeGroq([{
            "sql": None, "reason": "Policy refusal.", "refusal_type": kind,
        }]),
        lambda _: pytest.fail("Refused requests must not execute."),
        question=sql,
    )
    assert result.error_category == expected
    assert result.attempts == 1


def test_invalid_groq_response_is_rejected(agent_config):
    result = run_agent(
        FakeGroq([{"sql": VALID, "reason": None, "extra": True}]),
        lambda _: pytest.fail("Invalid output must not execute"),
    )
    assert result.error_category == "generation"


def test_groq_extraction_preserves_internal_whitespace(agent_config):
    raw = " \nSELECT SUM(price) AS revenue\nFROM public.olist_order_items_dataset;\n "
    client = FakeGroq([{"sql": raw, "reason": None}])
    sql, reason = sql_agent._generate(client, "test-model", "Revenue?", "", None, None)
    assert sql == raw.strip()
    assert "revenue\nFROM" in sql
    assert reason is None


def test_malformed_groq_sql_is_retried_but_never_executed(agent_config):
    invalid = {
        "sql": "SELECT SUM(price) AS revenueFROM public.olist_order_items_dataset",
        "reason": None,
    }
    client = FakeGroq([invalid] * sql_agent.MAX_ATTEMPTS)
    result = run_agent(
        client, lambda _: pytest.fail("Malformed SQL must not execute"),
    )
    assert result.error_category == "validation"
    assert result.attempts == sql_agent.MAX_ATTEMPTS
    assert len(client.calls) == sql_agent.MAX_ATTEMPTS


def test_correctable_validator_rejection_is_retried_and_logged_safely(agent_config, caplog):
    rejected_sql = (
        "WITH revenue AS (SELECT SUM(price) AS revenue "
        "FROM olist_order_items_dataset) SELECT SUM(revenue) AS revenue FROM revenue"
    )
    valid_sql = (
        "SELECT SUM(i.price) AS revenue "
        "FROM public.olist_order_items_dataset AS i "
        "JOIN public.olist_orders_dataset AS o ON o.order_id = i.order_id "
        "JOIN public.olist_customers_dataset AS c ON c.customer_id = o.customer_id "
        "HAVING COUNT(DISTINCT c.customer_unique_id) >= 10"
    )
    client = FakeGroq([
        {"sql": rejected_sql, "reason": None},
        {"sql": valid_sql, "reason": None},
    ])
    executed = []
    result = run_agent(
        client,
        lambda sql: (
            executed.append(sql),
            service.QueryResult(["revenue"], [("100.00",)], 100),
        )[1],
    )

    assert result.error is None and result.attempts == 2
    assert len(client.calls) == 2 and executed == [service.validate_sql(valid_sql)]
    correction = client.calls[1]["messages"][-1]["content"]
    assert "SQL validation rejected the generated statement" in correction
    assert "CTEs are not supported" in correction
    assert "category=validation" in caplog.text
    assert "rule=CTEs are not supported." in caplog.text
    assert f"sql_sha256={sha256(rejected_sql.encode()).hexdigest()[:16]}" in caplog.text
    assert rejected_sql not in caplog.text
    system_prompt = client.calls[0]["messages"][0]["content"]
    assert "DATE_TRUNC('month'" in system_prompt
    assert "never group by or return the raw timestamp" in system_prompt


def test_local_debug_log_captures_query_shape_without_literals_or_comments(agent_config, caplog):
    caplog.set_level("DEBUG", logger="backend.agents.sql_agent")
    rejected_sql = (
        "WITH revenue AS (SELECT SUM(price) AS revenue "
        "FROM olist_order_items_dataset) SELECT SUM(revenue) AS revenue "
        "FROM revenue -- private-comment person@example.com\n"
    )
    client = FakeGroq([
        {"sql": rejected_sql, "reason": None},
        {"sql": VALID, "reason": None},
    ])
    result = run_agent(
        client, lambda _: service.QueryResult(["order_count"], [(1,)], 100),
    )
    assert result.error is None
    assert "SQL rejected query shape" in caplog.text
    assert "WITH revenue" in caplog.text
    assert "person@example.com" not in caplog.text
    assert "private-comment" not in caplog.text
    assert "secret-value" not in sql_agent._safe_sql_debug(
        "SELECT * FROM records WHERE value = 'secret-value'"
    )
    assert "[REDACTED]" in sql_agent._safe_sql_debug(
        "SELECT * FROM records WHERE value = 'secret-value'"
    )
    assert "dollar-secret" not in sql_agent._safe_sql_debug(
        "SELECT $private$dollar-secret$private$"
    )


def test_sql_privacy_rejection_is_not_retried_and_logs_safe_rule(agent_config, caplog):
    client = FakeGroq([
        {"sql": "SELECT customer_id FROM olist_customers_dataset", "reason": None},
        {"sql": VALID, "reason": None},
    ])
    executed = []
    result = run_agent(client, lambda sql: executed.append(sql))
    assert result.error_category == "privacy" and result.attempts == 1
    assert result.error == "Only aggregated metrics and privacy-reviewed dimensions may be returned."
    assert len(client.calls) == 1 and executed == []
    assert "category=privacy" in caplog.text
    assert "privacy_rule=Only aggregated metrics and privacy-reviewed dimensions may be returned." in caplog.text
    assert "SELECT customer_id" not in caplog.text


def test_sql_model_privacy_refusal_is_distinguished_from_validator_rule(agent_config, caplog):
    client = FakeGroq([{
        "sql": None, "reason": "Privacy request refused.", "refusal_type": "privacy",
    }])
    executed = []
    result = run_agent(client, lambda sql: executed.append(sql))
    assert result.error_category == "privacy" and result.attempts == 1
    assert executed == []
    assert "privacy_rule=model_refusal" in caplog.text


def test_schema_connection_failure_is_not_retried_or_exposed(agent_config):
    client = FakeGroq([])

    def broken_schema():
        raise DatabaseConnectionError("private connection settings")

    result = sql_agent.answer_sql_question(
        "How many orders?", client=client, schema_provider=broken_schema,
    )
    assert result.error_category == "connection" and result.attempts == 0
    assert "private" not in result.error
    assert not client.calls


def test_statement_timeout_is_not_recoverable(executor_setup):
    executor_setup.error = psycopg.errors.QueryCanceled("sensitive statement")
    with pytest.raises(service.SQLQueryError) as captured:
        service.execute_sql(VALID)
    assert captured.value.sqlstate == "57014"
    assert not captured.value.recoverable
    assert "sensitive" not in str(captured.value)
    assert executor_setup.closed and executor_setup.rolled_back
