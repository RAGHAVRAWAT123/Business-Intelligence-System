"""Shared metadata for the nine public Olist CSV files."""

from dataclasses import dataclass
import csv
from pathlib import Path


@dataclass(frozen=True)
class DatasetTable:
    table_name: str
    filename: str
    columns: tuple[str, ...]


# This order respects the Phase 1 foreign keys for inserts.
TABLES = (
    DatasetTable(
        "olist_customers_dataset",
        "olist_customers_dataset.csv",
        (
            "customer_id",
            "customer_unique_id",
            "customer_zip_code_prefix",
            "customer_city",
            "customer_state",
        ),
    ),
    DatasetTable(
        "olist_sellers_dataset",
        "olist_sellers_dataset.csv",
        (
            "seller_id",
            "seller_zip_code_prefix",
            "seller_city",
            "seller_state",
        ),
    ),
    DatasetTable(
        "product_category_name_translation",
        "product_category_name_translation.csv",
        ("product_category_name", "product_category_name_english"),
    ),
    DatasetTable(
        "olist_products_dataset",
        "olist_products_dataset.csv",
        (
            "product_id",
            "product_category_name",
            "product_name_lenght",
            "product_description_lenght",
            "product_photos_qty",
            "product_weight_g",
            "product_length_cm",
            "product_height_cm",
            "product_width_cm",
        ),
    ),
    DatasetTable(
        "olist_orders_dataset",
        "olist_orders_dataset.csv",
        (
            "order_id",
            "customer_id",
            "order_status",
            "order_purchase_timestamp",
            "order_approved_at",
            "order_delivered_carrier_date",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ),
    ),
    DatasetTable(
        "olist_order_items_dataset",
        "olist_order_items_dataset.csv",
        (
            "order_id",
            "order_item_id",
            "product_id",
            "seller_id",
            "shipping_limit_date",
            "price",
            "freight_value",
        ),
    ),
    DatasetTable(
        "olist_order_payments_dataset",
        "olist_order_payments_dataset.csv",
        (
            "order_id",
            "payment_sequential",
            "payment_type",
            "payment_installments",
            "payment_value",
        ),
    ),
    DatasetTable(
        "olist_order_reviews_dataset",
        "olist_order_reviews_dataset.csv",
        (
            "review_id",
            "order_id",
            "review_score",
            "review_comment_title",
            "review_comment_message",
            "review_creation_date",
            "review_answer_timestamp",
        ),
    ),
    DatasetTable(
        "olist_geolocation_dataset",
        "olist_geolocation_dataset.csv",
        (
            "geolocation_zip_code_prefix",
            "geolocation_lat",
            "geolocation_lng",
            "geolocation_city",
            "geolocation_state",
        ),
    ),
)

EXPECTED_FILES = tuple(table.filename for table in TABLES)


class DatasetValidationError(ValueError):
    """Raised when required Olist files or headers are missing or invalid."""


def validate_dataset(data_dir: Path) -> dict[str, Path]:
    """Check that every expected CSV exists and has its source header."""
    paths: dict[str, Path] = {}
    for table in TABLES:
        path = data_dir / table.filename
        if not path.is_file():
            raise DatasetValidationError(f"Required dataset file is missing: {path}")
        try:
            with path.open("r", encoding="utf-8-sig", newline="") as csv_file:
                header = next(csv.reader(csv_file), None)
        except (OSError, UnicodeError, csv.Error) as exc:
            raise DatasetValidationError(
                f"Could not read CSV header from {path}: {exc}"
            ) from exc
        if tuple(header or ()) != table.columns:
            raise DatasetValidationError(
                f"Unexpected CSV header in {path.name}. "
                f"Expected {table.columns!r}, found {tuple(header or ())!r}."
            )
        paths[table.table_name] = path
    return paths


def count_csv_rows(path: Path) -> int:
    """Count CSV data records without loading the file into memory."""
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as csv_file:
            rows = csv.reader(csv_file)
            next(rows, None)
            return sum(1 for _ in rows)
    except (OSError, UnicodeError, csv.Error) as exc:
        raise DatasetValidationError(f"Could not count rows in {path}: {exc}") from exc
