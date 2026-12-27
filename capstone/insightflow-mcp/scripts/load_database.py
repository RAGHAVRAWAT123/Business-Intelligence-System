"""Transactionally replace the Phase 1 Olist tables from local CSV files."""

from pathlib import Path
import sys
from typing import Any

import pandas as pd
import psycopg

from backend.database import DatabaseConnectionError, connect_database
from backend.olist_dataset import TABLES, DatasetValidationError, validate_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
SCHEMA_FILE = Path(__file__).with_name("schema.sql")
CHUNK_SIZE = 10_000


def _postgres_value(value: Any) -> Any:
    if pd.isna(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.to_pydatetime()
    if hasattr(value, "item"):
        return value.item()
    return value


def load_dataset(connection: Any, data_dir: Path = RAW_DATA_DIR) -> dict[str, int]:
    """Replace all Phase 1 tables in one transaction using chunked COPY."""
    paths = validate_dataset(data_dir)
    schema_sql = SCHEMA_FILE.read_text(encoding="utf-8")

    with connection.cursor() as cursor:
        cursor.execute(schema_sql, prepare=False)
        table_names = ", ".join(table.table_name for table in TABLES)
        cursor.execute(f"TRUNCATE TABLE {table_names} RESTART IDENTITY")

        row_counts: dict[str, int] = {}
        for table in TABLES:
            columns = ", ".join(table.columns)
            copy_sql = f"COPY {table.table_name} ({columns}) FROM STDIN"
            loaded = 0
            for chunk in pd.read_csv(
                paths[table.table_name],
                dtype="string",
                chunksize=CHUNK_SIZE,
                encoding="utf-8-sig",
                keep_default_na=False,
                na_values=[""],
            ):
                with cursor.copy(copy_sql) as copy:
                    for row in chunk.itertuples(index=False, name=None):
                        copy.write_row(tuple(_postgres_value(value) for value in row))
                loaded += len(chunk)
            row_counts[table.table_name] = loaded
    return row_counts


def main() -> int:
    try:
        validate_dataset(RAW_DATA_DIR)
        with connect_database() as connection:
            row_counts = load_dataset(connection)
    except (
        DatabaseConnectionError,
        DatasetValidationError,
        OSError,
        ValueError,
        pd.errors.ParserError,
        psycopg.Error,
    ) as exc:
        print(f"Database load failed: {exc}", file=sys.stderr)
        return 1

    print("Olist tables loaded:")
    for table in TABLES:
        print(f"  {table.table_name}: {row_counts[table.table_name]:,} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
