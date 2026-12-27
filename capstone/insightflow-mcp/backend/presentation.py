"""Pure English display helpers; raw SQL values and evidence remain unchanged."""

from decimal import Decimal, InvalidOperation
import re
from typing import Any


EXCERPT_UNAVAILABLE = "An English translation of this source excerpt is unavailable."
TEXT_UNAVAILABLE = "Text value available in original data"


def english_cell(column: str, value: Any, row_number: int) -> Any:
    """Use neutral English labels instead of guessing a translation of database text."""
    if not isinstance(value, str):
        return value
    if (
        column == "id" or column.endswith(("_id", "_state", "_zip_code_prefix"))
        or column in {"state", "citation_id", "citation", "request_id"}
    ):
        return value
    if re.fullmatch(r"\d{4}-\d{2}(?:-\d{2}(?:[ T].+)?)?", value):
        return value
    try:
        if Decimal(value).is_finite():
            return value
    except InvalidOperation:
        pass
    if column in {
        "category", "label", "product_category_name", "product_category_name_english",
        "payment_type", "order_status", "review_score",
    }:
        return value
    return f"{TEXT_UNAVAILABLE} (row {row_number})"


def english_rows(columns, rows):
    return [
        [english_cell(column, value, index) for column, value in zip(columns, row)]
        for index, row in enumerate(rows, 1)
    ]


def english_metrics(value: Any, key: str = "", row_number: int = 1) -> Any:
    """Display numeric metrics, retaining raw labels only in explicit audit views."""
    if isinstance(value, dict):
        return {name: english_metrics(item, name, row_number) for name, item in value.items()}
    if isinstance(value, list):
        return [english_metrics(item, key, index) for index, item in enumerate(value, 1)]
    if key in {"label", "category"} and isinstance(value, str):
        return english_cell(key, value, row_number)
    return value
