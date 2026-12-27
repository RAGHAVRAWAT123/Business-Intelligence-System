"""Verify Phase 1 PostgreSQL schema, row counts, relationships and sample queries."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psycopg

from backend.database import DatabaseConnectionError, connect_database
from backend.olist_dataset import (
    TABLES,
    DatasetValidationError,
    count_csv_rows,
    validate_dataset,
)
EXPECTED_FOREIGN_KEY_CONSTRAINTS = (
    "olist_orders_dataset_customer_id_fkey",
    "olist_order_items_dataset_order_id_fkey",
    "olist_order_items_dataset_product_id_fkey",
    "olist_order_items_dataset_seller_id_fkey",
    "olist_order_payments_dataset_order_id_fkey",
    "olist_order_reviews_dataset_order_id_fkey",
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
FOREIGN_KEY_CHECKS = (
    (
        "orders.customer_id -> customers.customer_id",
        "olist_orders_dataset",
        "customer_id",
        "olist_customers_dataset",
        "customer_id",
    ),
    (
        "order items.order_id -> orders.order_id",
        "olist_order_items_dataset",
        "order_id",
        "olist_orders_dataset",
        "order_id",
    ),
    (
        "order items.product_id -> products.product_id",
        "olist_order_items_dataset",
        "product_id",
        "olist_products_dataset",
        "product_id",
    ),
    (
        "order items.seller_id -> sellers.seller_id",
        "olist_order_items_dataset",
        "seller_id",
        "olist_sellers_dataset",
        "seller_id",
    ),
    (
        "payments.order_id -> orders.order_id",
        "olist_order_payments_dataset",
        "order_id",
        "olist_orders_dataset",
        "order_id",
    ),
    (
        "reviews.order_id -> orders.order_id",
        "olist_order_reviews_dataset",
        "order_id",
        "olist_orders_dataset",
        "order_id",
    ),
)


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    detail: str


def run_checks(connection: Any, data_dir: Path = RAW_DATA_DIR) -> list[CheckResult]:
    """Execute each verification independently and return explicit outcomes."""
    results = [CheckResult("PostgreSQL connection", True, "connected")]
    expected_paths: dict[str, Path] | None = None
    try:
        expected_paths = validate_dataset(data_dir)
    except DatasetValidationError as exc:
        results.append(CheckResult("Dataset files and headers", False, str(exc)))
    else:
        results.append(
            CheckResult("Dataset files and headers", True, "all nine CSVs valid")
        )

    with connection.cursor() as cursor:
        cursor.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = current_schema() AND table_type = 'BASE TABLE'"
        )
        existing_tables = {row[0] for row in cursor.fetchall()}

        for table in TABLES:
            exists = table.table_name in existing_tables
            results.append(
                CheckResult(
                    f"Table {table.table_name}",
                    exists,
                    "exists" if exists else "table not found in the current schema",
                )
            )
            if not exists:
                results.append(
                    CheckResult(
                        f"Row count {table.table_name}",
                        False,
                        "not executed because the table is missing",
                    )
                )
            elif expected_paths is None:
                results.append(
                    CheckResult(
                        f"Row count {table.table_name}",
                        False,
                        "not executed because expected CSV row counts are unavailable",
                    )
                )
            else:
                try:
                    expected_count = count_csv_rows(expected_paths[table.table_name])
                except DatasetValidationError as exc:
                    results.append(
                        CheckResult(
                            f"Row count {table.table_name}",
                            False,
                            f"could not read expected count: {exc}",
                        )
                    )
                else:
                    cursor.execute(f"SELECT COUNT(*) FROM {table.table_name}")
                    actual_count = cursor.fetchone()[0]
                    results.append(
                        CheckResult(
                            f"Row count {table.table_name}",
                            actual_count == expected_count,
                            f"database={actual_count:,}, CSV={expected_count:,}",
                        )
                    )

        tables_ready = all(table.table_name in existing_tables for table in TABLES)
        if tables_ready:
            cursor.execute(
                "SELECT conname FROM pg_constraint "
                "WHERE contype = 'f' AND convalidated "
                "AND connamespace = current_schema()::regnamespace "
                "AND conname = ANY(%s)",
                (list(EXPECTED_FOREIGN_KEY_CONSTRAINTS),),
            )
            found_constraints = {row[0] for row in cursor.fetchall()}
            for constraint_name in EXPECTED_FOREIGN_KEY_CONSTRAINTS:
                found = constraint_name in found_constraints
                results.append(
                    CheckResult(
                        f"Foreign-key constraint {constraint_name}",
                        found,
                        "present and validated" if found else "missing or not validated",
                    )
                )
            for name, child_table, child_column, parent_table, parent_column in FOREIGN_KEY_CHECKS:
                cursor.execute(
                    f"SELECT COUNT(*) FROM {child_table} child "
                    f"LEFT JOIN {parent_table} parent "
                    f"ON child.{child_column} = parent.{parent_column} "
                    f"WHERE child.{child_column} IS NOT NULL "
                    f"AND parent.{parent_column} IS NULL"
                )
                orphan_count = cursor.fetchone()[0]
                results.append(
                    CheckResult(
                        f"Foreign key {name}",
                        orphan_count == 0,
                        f"{orphan_count:,} orphan rows",
                    )
                )
            cursor.execute(
                "SELECT o.order_id, c.customer_unique_id, i.product_id "
                "FROM olist_orders_dataset o "
                "JOIN olist_customers_dataset c ON c.customer_id = o.customer_id "
                "JOIN olist_order_items_dataset i ON i.order_id = o.order_id "
                "LIMIT 1"
            )
            sample = cursor.fetchone()
            results.append(
                CheckResult(
                    "Sample orders/customers/items join",
                    sample is not None,
                    "returned one joined row" if sample is not None else "query returned no rows",
                )
            )
            cursor.execute(
                "SELECT COUNT(*), COALESCE(SUM(price + freight_value), 0) "
                "FROM olist_order_items_dataset"
            )
            aggregate = cursor.fetchone()
            aggregate_ok = aggregate is not None and aggregate[0] > 0
            results.append(
                CheckResult(
                    "Sample revenue aggregation",
                    aggregate_ok,
                    (
                        f"{aggregate[0]:,} items, revenue={aggregate[1]}"
                        if aggregate is not None
                        else "query returned no aggregate row"
                    ),
                )
            )
        else:
            results.extend(
                (
                    CheckResult(
                        "Foreign-key relationships",
                        False,
                        "not executed because one or more required tables are missing",
                    ),
                    CheckResult(
                        "Sample orders/customers/items join",
                        False,
                        "not executed because one or more required tables are missing",
                    ),
                    CheckResult(
                        "Sample revenue aggregation",
                        False,
                        "not executed because one or more required tables are missing",
                    ),
                )
            )
    return results


def main() -> int:
    try:
        connection = connect_database()
    except (DatabaseConnectionError, OSError, ValueError) as exc:
        results = [CheckResult("PostgreSQL connection", False, str(exc))]
    else:
        try:
            results = run_checks(connection)
        except (DatasetValidationError, OSError, ValueError, psycopg.Error) as exc:
            results = [
                CheckResult("PostgreSQL connection", True, "connected"),
                CheckResult("Database verification queries", False, str(exc)),
            ]
        finally:
            connection.close()

    print("InsightFlow Phase 1 verification")
    for result in results:
        status = "PASS" if result.passed else "FAIL"
        print(f"[{status}] {result.name}: {result.detail}")
    passed = sum(result.passed for result in results)
    print(f"Summary: {passed}/{len(results)} checks passed")
    return 0 if all(result.passed for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
