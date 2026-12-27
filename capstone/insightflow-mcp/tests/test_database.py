"""Focused tests for Phase 1 configuration, schema and ingestion behavior."""

import csv
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import pandas as pd
import psycopg
import pytest

from backend import config, database
from scripts import download_data, load_database
from backend.olist_dataset import TABLES, DatasetValidationError, count_csv_rows, validate_dataset


def test_database_settings_read_environment(monkeypatch):
    monkeypatch.setenv("DB_HOST", "db.example.test")
    monkeypatch.setenv("DB_PORT", "5544")
    monkeypatch.setenv("DB_NAME", "olist")
    monkeypatch.setenv("DB_USER", "analyst")
    monkeypatch.setenv("DB_PASSWORD", "not-printed")
    monkeypatch.setenv("DB_SSLMODE", "require")

    settings = config.get_database_settings()

    assert settings.host == "db.example.test"
    assert settings.port == 5544
    assert settings.name == "olist"
    assert settings.user == "analyst"
    assert settings.password == "not-printed"
    assert settings.sslmode == "require"


def test_database_settings_reject_invalid_port(monkeypatch):
    monkeypatch.setenv("DB_NAME", "olist")
    monkeypatch.setenv("DB_USER", "analyst")
    monkeypatch.setenv("DB_PORT", "not-a-port")

    with pytest.raises(ValueError, match="DB_PORT must be an integer"):
        config.get_database_settings()


def test_database_settings_require_database_and_user(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    monkeypatch.delenv("DB_NAME", raising=False)
    monkeypatch.delenv("DB_USER", raising=False)

    with pytest.raises(ValueError, match="DB_NAME and DB_USER must be set"):
        config.get_database_settings()


def test_connection_failure_has_actionable_message(monkeypatch):
    monkeypatch.setenv("DB_NAME", "olist")
    monkeypatch.setenv("DB_USER", "analyst")
    monkeypatch.setattr(
        database.psycopg,
        "connect",
        lambda **kwargs: (_ for _ in ()).throw(psycopg.OperationalError("unavailable")),
    )

    with pytest.raises(database.DatabaseConnectionError, match="Check that PostgreSQL is running"):
        database.connect_database()


def _write_valid_dataset(data_dir: Path, rows: int = 0) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for table in TABLES:
        with (data_dir / table.filename).open(
            "w", encoding="utf-8", newline=""
        ) as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(table.columns)
            for row_index in range(rows):
                writer.writerow([f"value-{row_index}" for _ in table.columns])


def test_dataset_validation_checks_all_expected_headers_and_counts(tmp_path):
    _write_valid_dataset(tmp_path, rows=2)

    paths = validate_dataset(tmp_path)

    assert len(paths) == 9
    assert all(count_csv_rows(path) == 2 for path in paths.values())


def test_dataset_validation_rejects_a_header_mismatch(tmp_path):
    _write_valid_dataset(tmp_path)
    first_table = TABLES[0]
    (tmp_path / first_table.filename).write_text("unexpected,column\n", encoding="utf-8")

    with pytest.raises(DatasetValidationError, match="Unexpected CSV header"):
        validate_dataset(tmp_path)


def test_download_skips_kaggle_when_local_dataset_is_complete(tmp_path, monkeypatch):
    _write_valid_dataset(tmp_path, rows=1)

    def unexpected_download(_dataset):
        raise AssertionError("KaggleHub should not be called for a complete local dataset")

    monkeypatch.setitem(
        sys.modules,
        "kagglehub",
        SimpleNamespace(dataset_download=unexpected_download),
    )

    paths = download_data.download_dataset(tmp_path)

    assert len(paths) == 9


class _FakeCopy:
    def __init__(self, copied_rows):
        self.copied_rows = copied_rows

    def __enter__(self):
        return self

    def __exit__(self, *_exc_info):
        return False

    def write_row(self, row):
        self.copied_rows.append(row)


class _FakeCursor:
    def __init__(self, commands, copied_rows):
        self.commands = commands
        self.copied_rows = copied_rows

    def __enter__(self):
        return self

    def __exit__(self, *_exc_info):
        return False

    def execute(self, query, **_kwargs):
        self.commands.append(query)

    def copy(self, _query):
        return _FakeCopy(self.copied_rows)


class _FakeConnection:
    def __init__(self):
        self.commands = []
        self.copied_rows = []

    def cursor(self):
        return _FakeCursor(self.commands, self.copied_rows)


def test_loader_repeated_runs_replace_tables_without_duplicate_inserts(tmp_path):
    _write_valid_dataset(tmp_path, rows=1)
    connection = _FakeConnection()

    first_counts = load_database.load_dataset(connection, tmp_path)
    first_run_rows = len(connection.copied_rows)
    second_counts = load_database.load_dataset(connection, tmp_path)

    truncate_commands = [
        command
        for command in connection.commands
        if command.startswith("TRUNCATE TABLE ")
    ]
    assert len(truncate_commands) == 2
    assert first_counts == second_counts == {table.table_name: 1 for table in TABLES}
    assert first_run_rows == 9
    assert len(connection.copied_rows) == 18


def test_loader_preserves_na_text_values(tmp_path):
    _write_valid_dataset(tmp_path, rows=1)
    seller_csv = tmp_path / "olist_sellers_dataset.csv"
    with seller_csv.open("r", encoding="utf-8", newline="") as source:
        seller_rows = list(csv.reader(source))
    seller_rows[1][-1] = "NA"
    with seller_csv.open("w", encoding="utf-8", newline="") as destination:
        csv.writer(destination).writerows(seller_rows)
    connection = _FakeConnection()

    load_database.load_dataset(connection, tmp_path)

    assert connection.copied_rows[1][-1] == "NA"


def test_schema_has_nine_idempotent_tables_and_expected_types():
    schema = (Path(__file__).parents[1] / "scripts" / "schema.sql").read_text(
        encoding="utf-8"
    )
    table_names = re.findall(
        r"CREATE TABLE IF NOT EXISTS ([a-z_]+)", schema, flags=re.IGNORECASE
    )

    assert set(table_names) == {table.table_name for table in TABLES}
    assert "PRIMARY KEY (order_id, order_item_id)" in schema
    assert "PRIMARY KEY (order_id, payment_sequential)" in schema
    assert "PRIMARY KEY (review_id, order_id)" in schema
    assert "geolocation_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY" in schema
    assert "product_category_name TEXT REFERENCES" not in schema
    assert "TIMESTAMP" in schema
    assert "NUMERIC" in schema
    assert "pgvector" not in schema.lower()
    for table in TABLES:
        body = re.search(
            rf"CREATE TABLE IF NOT EXISTS {table.table_name} \((.*?)\);",
            schema,
            flags=re.IGNORECASE | re.DOTALL,
        )
        assert body is not None
        declared_columns = set(
            re.findall(
                r"^\s+([a-z_]+)\s+(?:TEXT|INTEGER|BIGINT|NUMERIC|TIMESTAMP)",
                body.group(1),
                flags=re.IGNORECASE | re.MULTILINE,
            )
        )
        assert set(table.columns) <= declared_columns


def test_loader_preserves_literal_na_and_maps_missing_values_to_null():
    assert load_database._postgres_value("NA") == "NA"
    assert load_database._postgres_value(pd.NA) is None
