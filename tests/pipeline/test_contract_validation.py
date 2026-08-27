"""Tests for the contract-driven validation rules used in
notebooks/11_data_contracts_and_quarantine.py — the nullability, allowed-values and range checks
reimplemented here as plain functions so they're testable without loading a real contract YAML
file or writing to a real quarantine table.
"""
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType, IntegerType


def check_not_null(df, column):
    return df.filter(F.col(column).isNull())


def check_allowed_values(df, column, allowed):
    return df.filter(~F.col(column).isin(allowed) & F.col(column).isNotNull())


def check_range(df, column, min_value=None, max_value=None):
    condition = F.lit(True)
    if min_value is not None:
        condition = condition & (F.col(column) >= min_value)
    if max_value is not None:
        condition = condition & (F.col(column) <= max_value)
    return df.filter(~condition & F.col(column).isNotNull())


REVIEW_SCHEMA = StructType([
    StructField("review_id", StringType()),
    StructField("order_id", StringType()),
    StructField("review_score", IntegerType()),
])


def test_not_null_check_catches_null_order_id(spark):
    df = spark.createDataFrame(
        [("r1", "o1", 5), ("r2", None, 3)],
        REVIEW_SCHEMA,
    )

    failures = check_not_null(df, "order_id")

    assert failures.count() == 1
    assert failures.collect()[0]["review_id"] == "r2"


def test_not_null_check_passes_when_all_present(spark):
    df = spark.createDataFrame([("r1", "o1", 5)], REVIEW_SCHEMA)

    failures = check_not_null(df, "order_id")

    assert failures.count() == 0


def test_range_check_catches_review_score_above_5(spark):
    df = spark.createDataFrame(
        [("r1", "o1", 5), ("r2", "o2", 8), ("r3", "o3", 0)],
        REVIEW_SCHEMA,
    )

    failures = check_range(df, "review_score", min_value=1, max_value=5)

    assert failures.count() == 2
    failed_ids = {row["review_id"] for row in failures.collect()}
    assert failed_ids == {"r2", "r3"}


def test_range_check_ignores_nulls(spark):
    """A NULL review_score should be caught by the not_null check, not the range check —
    confirms these two checks stay independent and don't double-count the same bad row."""
    df = spark.createDataFrame(
        [("r1", "o1", None)],
        REVIEW_SCHEMA,
    )

    failures = check_range(df, "review_score", min_value=1, max_value=5)

    assert failures.count() == 0


ORDER_STATUS_SCHEMA = StructType([
    StructField("order_id", StringType()),
    StructField("order_status", StringType()),
])


def test_allowed_values_catches_invalid_status(spark):
    df = spark.createDataFrame(
        [("o1", "delivered"), ("o2", "bogus_status")],
        ORDER_STATUS_SCHEMA,
    )

    failures = check_allowed_values(df, "order_status", ["delivered", "shipped", "canceled"])

    assert failures.count() == 1
    assert failures.collect()[0]["order_id"] == "o2"
