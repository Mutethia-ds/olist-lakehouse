"""Integration-style tests for the delivery-performance transformation logic used in
notebooks/03_silver_transformation.py and notebooks/20_performance_and_backfill.py.

The transformation itself lives inline in those notebooks today (see the project README's
scaffolding notes on src/pipelines/silver/) — this test reimplements just the delivery-metrics
logic against a small, controlled DataFrame, both as a regression guard on that logic and as the
template to follow once it's actually extracted into src/pipelines/silver/orders.py.
"""
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType, TimestampType
from datetime import datetime


def compute_delivery_metrics(df):
    """Mirrors the delivery-metric columns built in notebooks/03_silver_transformation.py."""
    return (
        df
        .withColumn(
            "delivery_delay_days",
            F.when(
                F.col("order_delivered_customer_date").isNotNull()
                & F.col("order_estimated_delivery_date").isNotNull(),
                F.datediff(
                    F.to_date("order_delivered_customer_date"),
                    F.to_date("order_estimated_delivery_date")
                )
            )
        )
        .withColumn(
            "is_late",
            F.when(F.col("delivery_delay_days") > 0, True)
             .when(F.col("delivery_delay_days").isNotNull(), False)
        )
    )


ORDER_SCHEMA = StructType([
    StructField("order_id", StringType()),
    StructField("order_delivered_customer_date", TimestampType()),
    StructField("order_estimated_delivery_date", TimestampType()),
])


def test_late_order_is_flagged_true(spark):
    df = spark.createDataFrame(
        [("order_1", datetime(2018, 1, 10), datetime(2018, 1, 5))],  # delivered 5 days late
        ORDER_SCHEMA,
    )

    result = compute_delivery_metrics(df).collect()[0]

    assert result["delivery_delay_days"] == 5
    assert result["is_late"] is True


def test_on_time_order_is_flagged_false(spark):
    df = spark.createDataFrame(
        [("order_1", datetime(2018, 1, 3), datetime(2018, 1, 5))],  # delivered 2 days early
        ORDER_SCHEMA,
    )

    result = compute_delivery_metrics(df).collect()[0]

    assert result["delivery_delay_days"] == -2
    assert result["is_late"] is False


def test_undelivered_order_has_null_delay_and_null_is_late(spark):
    df = spark.createDataFrame(
        [("order_1", None, datetime(2018, 1, 5))],  # never delivered
        ORDER_SCHEMA,
    )

    result = compute_delivery_metrics(df).collect()[0]

    assert result["delivery_delay_days"] is None
    # Deliberately NOT False — an unknown delivery status must not be silently treated as "on time"
    assert result["is_late"] is None


def test_missing_estimate_has_null_delay(spark):
    df = spark.createDataFrame(
        [("order_1", datetime(2018, 1, 10), None)],
        ORDER_SCHEMA,
    )

    result = compute_delivery_metrics(df).collect()[0]

    assert result["delivery_delay_days"] is None
    assert result["is_late"] is None
