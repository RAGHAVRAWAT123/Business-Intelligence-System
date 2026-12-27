"""Validated display transformations, never database metrics or invented values."""

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import math
import re

import pandas as pd
import plotly.express as px

from frontend.contracts import validate_table
from backend.presentation import english_rows


class DisplayDataError(ValueError):
    pass


def numeric(value) -> Decimal:
    if value is None or isinstance(value, bool):
        raise DisplayDataError("Missing or invalid numeric values; chart unavailable.")
    try:
        result = Decimal(str(value))
    except InvalidOperation:
        raise DisplayDataError("Nonnumeric result values; chart unavailable.") from None
    if not result.is_finite():
        raise DisplayDataError("Nonfinite result values; chart unavailable.")
    return result


def result_table(columns, rows) -> pd.DataFrame:
    try:
        validate_table(columns, rows)
    except ValueError:
        raise DisplayDataError("Result rows do not match their columns.") from None
    # Keep decimal strings intact; the chart conversion is separate and approximate.
    return pd.DataFrame(rows, columns=columns)


def csv_bytes(columns, rows) -> bytes:
    table = result_table(columns, rows)

    def safe_cell(value):
        # Spreadsheet formula injection is possible even in generated labels.
        if isinstance(value, str) and (
            value.startswith(("\t", "\r")) or value.lstrip().startswith(("=", "+", "-", "@"))
        ):
            return "'" + value
        return value

    table = table.map(safe_cell)
    table.columns = [safe_cell(name) for name in table.columns]
    return table.to_csv(index=False).encode("utf-8-sig")


@dataclass
class ChartData:
    frame: pd.DataFrame
    x: str
    y: str
    kind: str
    unit: str


def prepare_chart(columns, rows) -> ChartData:
    table = result_table(columns, rows)
    if table.empty:
        raise DisplayDataError("No rows available for a chart.")
    y = next((column for column in (
        "revenue", "order_count", "orders", "payment_value",
        "average_order_value", "growth_pct", "share_pct",
    ) if column in columns), None)
    x = next((column for column in (
        "month", "category", "label", "state", "customer_state", "payment_type",
    ) if column in columns), None)
    if not x or not y:
        raise DisplayDataError("No recognized chart columns. Use the result table instead.")
    if table[x].isna().any():
        raise DisplayDataError("Missing chart labels. Use the result table instead.")
    if table[x].duplicated().any():
        raise DisplayDataError("Duplicate chart labels require backend aggregation; showing table only.")
    values = [numeric(value) for value in table[y]]
    table[y] = [float(value) for value in values]
    if not all(math.isfinite(value) for value in table[y]):
        raise DisplayDataError("Values exceed chart numeric range.")
    table[x] = table[x].map(str)
    table[x] = [
        row[0] for row in english_rows([x], [[value] for value in table[x]])
    ]
    kind = "bar"
    if x == "month":
        if not all(re.fullmatch(r"\d{4}-\d{2}(?:-\d{2}(?:[ T].+)?)?", label) for label in table[x]):
            raise DisplayDataError("Unrecognized month labels; showing table only.")
        try:
            pd.to_datetime(table[x], format="mixed", errors="raise")
        except ValueError:
            raise DisplayDataError("Invalid dates; showing table only.") from None
        table = table.sort_values(x)
        ordered = pd.to_datetime(table[x], format="mixed", errors="raise")
        consecutive = len(ordered) > 1 and all(
            (right.year * 12 + right.month) - (left.year * 12 + left.month) == 1
            for left, right in zip(ordered.iloc[:-1], ordered.iloc[1:])
        )
        kind = "line" if consecutive else "bar"
    unit = (
        "Payment value (BRL)" if y == "payment_value"
        else "Average order value (BRL)" if y == "average_order_value"
        else "Revenue (BRL; see SQL definition)" if y == "revenue"
        else "Percentage" if y in {"growth_pct", "share_pct"}
        else "Order count"
    )
    return ChartData(table, x, y, kind, unit)


def make_chart(data: ChartData):
    chart = px.line if data.kind == "line" else px.bar
    figure = chart(
        data.frame, x=data.x, y=data.y,
        labels={data.y: data.unit, data.x: {
            "category": "Category",
            "label": "Group",
            "customer_state": "Customer state", "state": "State", "month": "Month",
            "payment_type": "Payment type (original values in SQL evidence)",
        }.get(data.x, "Group")},
        template="plotly_white", color_discrete_sequence=["#2563EB"],
    )
    figure.update_layout(margin=dict(l=20, r=20, t=30, b=20), height=380)
    return figure
