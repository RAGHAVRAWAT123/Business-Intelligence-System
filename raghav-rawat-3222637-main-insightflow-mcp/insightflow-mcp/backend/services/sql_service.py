"""Actual Olist schema inspection, fail-closed SQL validation and bounded execution."""

from dataclasses import dataclass
from functools import lru_cache
import time
from typing import Any

import psycopg
from pglast import ast, parse_sql
from pglast.enums import A_Expr_Kind, SetOperation, SubLinkType
from pglast.stream import RawStream

from backend.config import get_database_settings, get_sql_settings
from backend.database import DatabaseConnectionError, connect_database
from backend.olist_dataset import TABLES


APPROVED_TABLES = frozenset(table.table_name for table in TABLES)
APPROVED_FUNCTIONS = frozenset(
    {"count", "sum", "avg", "min", "max", "round", "date_trunc", "extract", "lower", "upper"}
)
APPROVED_TYPES = frozenset(
    {
        "text", "varchar", "bpchar", "numeric", "int2", "int4", "int8",
        "float4", "float8", "bool", "date", "timestamp", "timestamptz", "interval",
    }
)
APPROVED_OPERATORS = frozenset(
    {"+", "-", "*", "/", "%", "=", "<>", "!=", "<", ">", "<=", ">=", "~~", "!~~", "~~*", "!~~*"}
)
PRIVACY_MIN_GROUP_CUSTOMERS = 10
SAFE_DIMENSION_COLUMNS = frozenset({
    "customer_state", "seller_state", "order_status", "payment_type", "review_score",
    "product_category_name", "product_category_name_english",
})
SENSITIVE_COLUMNS = frozenset({
    "customer_id", "customer_unique_id", "customer_zip_code_prefix", "customer_city",
    "seller_id", "seller_zip_code_prefix", "seller_city", "product_id", "order_id",
    "review_id", "geolocation_zip_code_prefix", "geolocation_lat", "geolocation_lng",
    "geolocation_city", "order_purchase_timestamp", "order_approved_at",
    "order_delivered_carrier_date", "order_delivered_customer_date",
    "order_estimated_delivery_date", "shipping_limit_date", "review_creation_date",
    "review_answer_timestamp", "review_comment_title", "review_comment_message",
})
FILTER_PROHIBITED_COLUMNS = frozenset({
    "customer_id", "customer_unique_id", "customer_zip_code_prefix", "customer_city",
    "seller_id", "seller_zip_code_prefix", "seller_city", "product_id", "order_id",
    "review_id", "geolocation_zip_code_prefix", "geolocation_lat", "geolocation_lng",
    "geolocation_city", "review_comment_title", "review_comment_message",
})
APPROVED_NODE_TYPES = frozenset(
    {
        ast.SelectStmt, ast.ResTarget, ast.RangeVar, ast.Alias, ast.JoinExpr,
        ast.RangeSubselect, ast.ColumnRef, ast.A_Star, ast.A_Const, ast.String,
        ast.Integer, ast.Float, ast.Boolean, ast.FuncCall, ast.CoalesceExpr,
        ast.A_Expr, ast.BoolExpr, ast.NullTest, ast.BooleanTest, ast.SortBy,
        ast.TypeCast, ast.TypeName, ast.CaseExpr, ast.CaseWhen, ast.SubLink,
    }
)
APPROVED_EXPRESSION_KINDS = frozenset(
    {
        A_Expr_Kind.AEXPR_OP, A_Expr_Kind.AEXPR_IN, A_Expr_Kind.AEXPR_LIKE,
        A_Expr_Kind.AEXPR_ILIKE, A_Expr_Kind.AEXPR_BETWEEN,
        A_Expr_Kind.AEXPR_NOT_BETWEEN, A_Expr_Kind.AEXPR_DISTINCT,
        A_Expr_Kind.AEXPR_NOT_DISTINCT,
    }
)
BUSINESS_DEFINITIONS = (
    "Item revenue = SUM(olist_order_items_dataset.price); freight_value is separate. "
    "Never multiply item revenue by joining multiple payment or review rows: "
    "aggregate each side first in subqueries or use EXISTS. "
    "Monthly sales use olist_orders_dataset.order_purchase_timestamp. "
    "Category translations are optional (LEFT JOIN); missing translations may use "
    "COALESCE(translation.product_category_name_english, products.product_category_name). "
    "Placed orders include all statuses; delivered means order_status = 'delivered'; "
    "canceled means order_status = 'canceled'. State order-status filters explicitly. "
    "Only aggregated metrics and privacy-reviewed dimensions may be returned. Every "
    "Any filtered or grouped query must suppress populations below 10 distinct "
    "customer_unique_id values using HAVING COUNT(DISTINCT customer_unique_id) >= 10."
)


class SQLValidationError(ValueError):
    """Generated SQL violates the supported read-only grammar."""


class SQLPrivacyError(SQLValidationError):
    """Generated SQL violates aggregate-only or cohort privacy policy."""


class SQLReadOnlyError(SQLValidationError):
    """Generated SQL attempts a non-read-only top-level operation."""


class SQLRoleError(RuntimeError):
    """The execution role is not sufficiently restricted."""


class SQLSchemaError(RuntimeError):
    """The approved schema could not be inspected accurately."""


class SQLQueryError(RuntimeError):
    def __init__(self, category: str, sqlstate: str | None, recoverable: bool):
        super().__init__(f"{category} (SQLSTATE {sqlstate or 'unknown'}).")
        self.category = category
        self.sqlstate = sqlstate
        self.recoverable = recoverable


class SQLExecutionError(RuntimeError):
    """A client-side executor failure, not a PostgreSQL SQLSTATE error."""

    def __init__(self, stage: str, exception_type: str):
        super().__init__(
            f"SQL client execution failed during {stage} ({exception_type}); "
            "no PostgreSQL SQLSTATE was supplied. Check executor parameter binding "
            "and result handling."
        )
        self.stage = stage
        self.exception_type = exception_type


@dataclass(frozen=True)
class TableSchema:
    name: str
    columns: tuple[tuple[str, str], ...]
    primary_keys: tuple[str, ...]
    foreign_keys: tuple[str, ...]


@dataclass(frozen=True)
class QueryResult:
    columns: list[str]
    rows: list[tuple[Any, ...]]
    row_limit: int


def inspect_schema(connection: psycopg.Connection) -> tuple[TableSchema, ...]:
    """Read ordered columns and real PK/FK definitions from PostgreSQL catalogs."""
    try:
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT c.relname, a.attname, pg_catalog.format_type(a.atttypid, a.atttypmod) "
                "FROM pg_catalog.pg_class c "
                "JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace "
                "JOIN pg_catalog.pg_attribute a ON a.attrelid = c.oid "
                "WHERE n.nspname = 'public' AND c.relname = ANY(%s) "
                "AND c.relkind = 'r' AND a.attnum > 0 AND NOT a.attisdropped "
                "ORDER BY c.relname, a.attnum",
                (sorted(APPROVED_TABLES),),
            )
            column_rows = cursor.fetchall()
            cursor.execute(
                "SELECT c.relname, k.contype, pg_catalog.pg_get_constraintdef(k.oid) "
                "FROM pg_catalog.pg_constraint k "
                "JOIN pg_catalog.pg_class c ON c.oid = k.conrelid "
                "JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace "
                "WHERE n.nspname = 'public' AND c.relname = ANY(%s) "
                "AND k.contype IN ('p', 'f') ORDER BY c.relname, k.conname",
                (sorted(APPROVED_TABLES),),
            )
            constraint_rows = cursor.fetchall()
    except psycopg.Error as exc:
        raise SQLSchemaError("Could not inspect the approved PostgreSQL schema.") from exc

    columns: dict[str, list[tuple[str, str]]] = {name: [] for name in APPROVED_TABLES}
    primary: dict[str, list[str]] = {name: [] for name in APPROVED_TABLES}
    foreign: dict[str, list[str]] = {name: [] for name in APPROVED_TABLES}
    for table, column, data_type in column_rows:
        if table in columns:
            columns[table].append((column, data_type))
    for table, kind, definition in constraint_rows:
        if table in columns:
            (primary if kind == "p" else foreign)[table].append(definition)
    missing = sorted(name for name, values in columns.items() if not values)
    if missing:
        raise SQLSchemaError(f"Approved tables missing from public schema: {', '.join(missing)}.")
    return tuple(
        TableSchema(name, tuple(columns[name]), tuple(primary[name]), tuple(foreign[name]))
        for name in sorted(APPROVED_TABLES)
    )


@lru_cache(maxsize=4)
def _cached_schema(
    host: str, port: int, name: str, user: str, cache_period: int
) -> tuple[TableSchema, ...]:
    with connect_database() as connection:
        return inspect_schema(connection)


def get_schema() -> tuple[TableSchema, ...]:
    settings = get_database_settings()
    return _cached_schema(
        settings.host, settings.port, settings.name, settings.user,
        int(time.monotonic() // 300),
    )


def format_schema(schema: tuple[TableSchema, ...]) -> str:
    lines = []
    for table in schema:
        lines.append(
            f"public.{table.name} (" +
            ", ".join(f"{column} {data_type}" for column, data_type in table.columns) + ")"
        )
        lines.extend(f"  {definition}" for definition in table.primary_keys + table.foreign_keys)
    return "\n".join(lines) + "\nBusiness definitions:\n" + BUSINESS_DEFINITIONS


def _names(nodes: tuple[ast.String, ...] | None) -> tuple[str, ...]:
    return tuple(node.sval for node in nodes or ())


def _column_name(node: ast.ColumnRef) -> str | None:
    field = node.fields[-1] if node.fields else None
    return field.sval if isinstance(field, ast.String) else None


def _safe_output_expression(node: Any) -> bool:
    if isinstance(node, (tuple, list)):
        return all(_safe_output_expression(child) for child in node)
    if not isinstance(node, ast.Node):
        return True
    if isinstance(node, ast.ColumnRef):
        return _column_name(node) in SAFE_DIMENSION_COLUMNS
    if isinstance(node, ast.A_Star):
        return False
    if isinstance(node, ast.FuncCall):
        if node.agg_filter is not None:
            raise SQLPrivacyError(
                "Filtered aggregates are not supported; use cohort-checked WHERE filters."
            )
        names = _names(node.funcname)
        if not names:
            return False
        function = names[-1]
        if function in {"count", "sum", "avg", "min", "max"}:
            if function == "count":
                return True
            columns = []

            def collect(value: Any) -> None:
                if isinstance(value, ast.ColumnRef):
                    columns.append(_column_name(value))
                elif isinstance(value, (tuple, list)):
                    for child in value:
                        collect(child)
                elif isinstance(value, ast.Node):
                    for field in value:
                        collect(getattr(value, field))

            collect(node.args or ())
            return not any(column in SENSITIVE_COLUMNS for column in columns)
        if function == "date_trunc":
            args = node.args or ()
            if len(args) != 2 or not isinstance(args[0], ast.A_Const):
                return False
            unit = getattr(args[0].val, "sval", "").lower()
            return unit in {"month", "year"} and isinstance(args[1], ast.ColumnRef) and (
                _column_name(args[1]) == "order_purchase_timestamp"
            )
        if function == "extract":
            args = node.args or ()
            if len(args) != 2 or not isinstance(args[0], ast.A_Const):
                return False
            unit = getattr(args[0].val, "sval", "").lower()
            return unit in {"month", "year"} and isinstance(args[1], ast.ColumnRef) and (
                _column_name(args[1]) == "order_purchase_timestamp"
            )
    for field in node:
        if not _safe_output_expression(getattr(node, field)):
            return False
    return True


def _has_customer_threshold(node: Any) -> bool:
    if isinstance(node, ast.BoolExpr):
        if getattr(node.boolop, "name", None) != "AND_EXPR":
            return False
        return any(_has_customer_threshold(child) for child in node.args or ())
    if not isinstance(node, ast.A_Expr) or _names(node.name) != (">=",):
        return False
    if not isinstance(node.lexpr, ast.FuncCall):
        return False
    function = node.lexpr
    args = function.args or ()
    threshold = getattr(getattr(node.rexpr, "val", None), "ival", None)
    return (
        _names(function.funcname)[-1:] == ("count",)
        and function.agg_distinct and len(args) == 1
        and isinstance(args[0], ast.ColumnRef)
        and _column_name(args[0]) == "customer_unique_id"
        and isinstance(node.rexpr, ast.A_Const)
        and threshold is not None and threshold >= PRIVACY_MIN_GROUP_CUSTOMERS
    )


def _has_sensitive_filter(node: Any) -> bool:
    if isinstance(node, ast.A_Expr) and _has_customer_threshold(node):
        return False
    if isinstance(node, ast.ColumnRef):
        return _column_name(node) in FILTER_PROHIBITED_COLUMNS
    if isinstance(node, (tuple, list)):
        return any(_has_sensitive_filter(child) for child in node)
    if isinstance(node, ast.Node):
        return any(_has_sensitive_filter(getattr(node, field)) for field in node)
    return False


def _contains_aggregate(node: Any) -> bool:
    if isinstance(node, ast.FuncCall) and _names(node.funcname)[-1:] in {
        ("count",), ("sum",), ("avg",), ("min",), ("max",),
    }:
        return True
    if isinstance(node, (tuple, list)):
        return any(_contains_aggregate(child) for child in node)
    if isinstance(node, ast.Node):
        return any(_contains_aggregate(getattr(node, field)) for field in node)
    return False


def _validate_aggregate_projection(statement: ast.SelectStmt) -> None:
    if _has_sensitive_filter(statement.whereClause) or _has_sensitive_filter(statement.havingClause):
        raise SQLPrivacyError("Filtering by customer-linked identifiers or free text is prohibited.")
    for target in statement.targetList or ():
        if not _safe_output_expression(target.val):
            raise SQLPrivacyError(
                "Only aggregated metrics and privacy-reviewed dimensions may be returned."
            )
        if statement.fromClause and not statement.groupClause and not _contains_aggregate(target.val):
            raise SQLPrivacyError("Ungrouped queries must return aggregate metrics only.")
    for dimension in statement.groupClause or ():
        if not _safe_output_expression(dimension):
            raise SQLPrivacyError("Grouping by identifying or unapproved fields is prohibited.")
    if (
        statement.groupClause or statement.whereClause or statement.havingClause
    ) and not _has_customer_threshold(
        statement.havingClause
    ):
        raise SQLPrivacyError(
            f"Filtered or grouped results require HAVING COUNT(DISTINCT customer_unique_id) >= "
            f"{PRIVACY_MIN_GROUP_CUSTOMERS}."
        )


def _validate_node(node: Any) -> None:
    if isinstance(node, (tuple, list)):
        for child in node:
            _validate_node(child)
        return
    if not isinstance(node, ast.Node):
        return
    if type(node) not in APPROVED_NODE_TYPES:
        raise SQLValidationError(f"Unsupported SQL construct: {type(node).__name__}.")

    if isinstance(node, ast.SelectStmt):
        if node.withClause:
            raise SQLValidationError("CTEs are not supported.")
        if node.intoClause or node.lockingClause:
            raise SQLValidationError("SELECT INTO and row locking are prohibited.")
        if node.op != SetOperation.SETOP_NONE or node.valuesLists:
            raise SQLValidationError("Set operations and VALUES queries are not supported.")
    elif isinstance(node, ast.RangeVar):
        if node.catalogname or node.schemaname not in (None, "public"):
            raise SQLValidationError("Only approved tables in the public schema are permitted.")
        if node.relname not in APPROVED_TABLES:
            raise SQLValidationError("An unapproved table was referenced.")
        node.schemaname = "public"
        # Do not allow inheritance to expose rows from unapproved child tables.
        node.inh = False
    elif isinstance(node, ast.FuncCall):
        names = _names(node.funcname)
        if len(names) not in (1, 2) or (len(names) == 2 and names[0] != "pg_catalog"):
            raise SQLValidationError("Only allowlisted PostgreSQL built-in functions are permitted.")
        if names[-1] not in APPROVED_FUNCTIONS:
            raise SQLValidationError("A non-allowlisted function was referenced.")
        if node.over or node.agg_within_group or node.func_variadic:
            raise SQLValidationError("Window, ordered-set and variadic functions are unsupported.")
        node.funcname = (ast.String(sval="pg_catalog"), ast.String(sval=names[-1]))
    elif isinstance(node, ast.TypeName):
        names = _names(node.names)
        if (
            len(names) not in (1, 2)
            or (len(names) == 2 and names[0] != "pg_catalog")
            or names[-1] not in APPROVED_TYPES
            or node.arrayBounds or node.setof or node.pct_type
        ):
            raise SQLValidationError("Only approved built-in scalar casts are supported.")
        node.names = (ast.String(sval="pg_catalog"), ast.String(sval=names[-1]))
    elif isinstance(node, ast.A_Expr):
        if node.kind not in APPROVED_EXPRESSION_KINDS:
            raise SQLValidationError("Unsupported SQL operator construct.")
        names = _names(node.name)
        between_name = {
            A_Expr_Kind.AEXPR_BETWEEN: ("BETWEEN",),
            A_Expr_Kind.AEXPR_NOT_BETWEEN: ("NOT BETWEEN",),
        }.get(node.kind)
        if (between_name is not None and names != between_name) or (
            between_name is None and (len(names) != 1 or names[0] not in APPROVED_OPERATORS)
        ):
            raise SQLValidationError("Only approved built-in operators are permitted.")
    elif isinstance(node, ast.SortBy) and node.useOp:
        raise SQLValidationError("Custom sort operators are prohibited.")
    elif isinstance(node, ast.SubLink):
        if node.subLinkType not in {
            SubLinkType.EXISTS_SUBLINK, SubLinkType.ALL_SUBLINK,
            SubLinkType.ANY_SUBLINK, SubLinkType.EXPR_SUBLINK,
        }:
            raise SQLValidationError("Unsupported subquery expression.")
        names = _names(node.operName)
        if names and (len(names) != 1 or names[0] not in APPROVED_OPERATORS):
            raise SQLValidationError("Custom subquery comparison operators are prohibited.")
    elif isinstance(node, ast.ColumnRef):
        if len(node.fields) > 2:
            raise SQLValidationError("Use unqualified or table-alias-qualified columns.")
    elif isinstance(node, ast.RangeSubselect) and node.lateral:
        raise SQLValidationError("LATERAL queries are unsupported.")
    for field in node:
        _validate_node(getattr(node, field))


def validate_sql(sql: str) -> str:
    """Return canonical safe SQL, qualifying tables/functions to prevent shadowing."""
    if not isinstance(sql, str) or not sql.strip() or len(sql) > 20_000:
        raise SQLValidationError("SQL must be non-empty and at most 20,000 characters.")
    try:
        statements = parse_sql(sql)
    except Exception as exc:
        raise SQLValidationError("SQL could not be parsed as PostgreSQL SQL.") from exc
    if len(statements) != 1:
        raise SQLValidationError("Exactly one top-level SELECT statement is required.")
    if not isinstance(statements[0].stmt, ast.SelectStmt):
        raise SQLReadOnlyError("Only read-only SELECT queries are permitted.")
    try:
        _validate_aggregate_projection(statements[0].stmt)
        _validate_node(statements[0].stmt)
        validated = RawStream()(statements[0].stmt)
        # Validate the exact serialized statement the executor will wrap, too.
        try:
            formatted_statements = parse_sql(validated)
        except Exception as exc:
            raise SQLValidationError("SQL serialization produced invalid PostgreSQL SQL.") from exc
        if (
            len(formatted_statements) != 1
            or not isinstance(formatted_statements[0].stmt, ast.SelectStmt)
        ):
            raise SQLValidationError("SQL serialization must preserve one SELECT statement.")
        _validate_aggregate_projection(formatted_statements[0].stmt)
        _validate_node(formatted_statements[0].stmt)
        return validated
    except RecursionError as exc:
        raise SQLValidationError("SQL nesting is too deep.") from exc


def _check_read_only_role(cursor: psycopg.Cursor) -> None:
    cursor.execute(
        "SELECT rolsuper, rolcreaterole, rolcreatedb, rolreplication, rolbypassrls "
        "FROM pg_catalog.pg_roles WHERE rolname = current_user"
    )
    flags = cursor.fetchone()
    if flags is None or any(flags):
        raise SQLRoleError("SQL execution requires a non-administrative read-only role.")
    cursor.execute(
        "SELECT EXISTS ("
        "SELECT 1 FROM pg_catalog.pg_class c JOIN pg_catalog.pg_namespace n "
        "ON n.oid = c.relnamespace "
        "WHERE n.nspname NOT IN ('pg_catalog', 'information_schema') "
        "AND n.nspname NOT LIKE %s AND c.relkind IN ('r','p','v','m','f') "
        "AND (pg_catalog.has_table_privilege(c.oid, 'INSERT,UPDATE,DELETE,TRUNCATE,REFERENCES,TRIGGER') "
        "OR pg_catalog.has_any_column_privilege(c.oid, 'INSERT,UPDATE,REFERENCES') "
        "OR (pg_catalog.has_table_privilege(c.oid, 'SELECT') AND "
        "NOT (n.nspname = 'public' AND c.relname = ANY(%s))))) "
        "OR EXISTS (SELECT 1 FROM pg_catalog.pg_namespace "
        "WHERE nspname NOT LIKE %s AND nspname NOT LIKE %s "
        "AND pg_catalog.has_schema_privilege(oid, 'CREATE')) "
        "OR pg_catalog.has_database_privilege(current_database(), 'CREATE')",
        ("pg_toast%", sorted(APPROVED_TABLES), "pg_temp%", "pg_toast%"),
    )
    if cursor.fetchone()[0]:
        raise SQLRoleError(
            "SQL role has write, schema/database creation, or unrelated table privileges. "
            "Use the dedicated role documented in README."
        )


def execute_sql(sql: str) -> QueryResult:
    """Validate again, enforce a restricted role and cap results in a read-only transaction."""
    validated = validate_sql(sql)
    settings = get_sql_settings()
    stage = "transaction setup"
    try:
        connection = connect_database(settings.database)
    except DatabaseConnectionError as exc:
        raise DatabaseConnectionError("SQL database connection failed. Check SQL_DB_* settings.") from exc
    try:
        connection.read_only = True
        with connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    "SELECT pg_catalog.set_config('statement_timeout', %s, true), "
                    "pg_catalog.set_config('search_path', 'pg_catalog', true)",
                    (str(settings.statement_timeout_ms),),
                )
                if connection.info.server_version >= 170000:
                    cursor.execute(
                        "SELECT pg_catalog.set_config('transaction_timeout', %s, true)",
                        (str(settings.transaction_timeout_ms),),
                    )
                stage = "role verification"
                _check_read_only_role(cursor)
                stage = "query execution"
                cursor.execute(
                    f"SELECT * FROM ({validated}) AS insightflow_result LIMIT {settings.max_rows}"
                )
                stage = "result handling"
                columns = [column.name for column in cursor.description]
                rows = cursor.fetchmany(settings.max_rows)
                return QueryResult(columns, rows, settings.max_rows)
    except psycopg.Error as exc:
        code = exc.sqlstate
        if (code and code.startswith("08")) or (
            isinstance(exc, psycopg.OperationalError) and code is None
        ):
            raise DatabaseConnectionError("SQL database connection was interrupted.") from exc
        if code is None:
            raise SQLExecutionError(stage, type(exc).__name__) from exc
        categories = {
            "42601": "SQL syntax error", "42703": "Undefined column",
            "42P01": "Undefined table or alias", "42803": "Invalid aggregation",
            "42804": "Data type mismatch", "42883": "Unsupported function signature",
            "57014": "Statement timeout or cancellation", "42501": "Insufficient privileges",
        }
        raise SQLQueryError(
            categories.get(code, "Database query error"), code,
            code in {"42601", "42703", "42P01", "42803", "42804", "42883"},
        ) from exc
    except (TypeError, ValueError, AttributeError, IndexError) as exc:
        raise SQLExecutionError(stage, type(exc).__name__) from exc
    finally:
        connection.close()
