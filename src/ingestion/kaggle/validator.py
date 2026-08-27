from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


EXPECTED_FILES = frozenset(
    {
        "olist_customers_dataset.csv",
        "olist_geolocation_dataset.csv",
        "olist_order_items_dataset.csv",
        "olist_order_payments_dataset.csv",
        "olist_order_reviews_dataset.csv",
        "olist_orders_dataset.csv",
        "olist_products_dataset.csv",
        "olist_sellers_dataset.csv",
        "product_category_name_translation.csv",
    }
)


@dataclass(frozen=True)
class ValidationResult:
    """Result of validating the source dataset."""

    valid: bool
    missing_files: tuple[str, ...]
    unexpected_files: tuple[str, ...]


def validate_source_files(
    files: Iterable,
) -> ValidationResult:
    """Validate that the expected Olist source files exist."""

    actual_files = {
        file.name
        for file in files
    }

    missing = tuple(
        sorted(EXPECTED_FILES - actual_files)
    )

    unexpected = tuple(
        sorted(actual_files - EXPECTED_FILES)
    )

    return ValidationResult(
        valid=not missing and not unexpected,
        missing_files=missing,
        unexpected_files=unexpected,
    )
