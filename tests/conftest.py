"""Shared pytest fixtures for the Olist Lakeflow project's test suite.

Most tests here are pure-Python (no Spark session needed) — see tests/ingestion/ for the
fastest-running examples. tests/pipeline/ and tests/ml/ use a local Spark session via the
`spark` fixture below, which is intentionally lightweight (local[1], no Delta) so it starts in
a couple of seconds and works inside GitHub Actions without a real Databricks cluster.
"""
import pytest


@pytest.fixture(scope="session")
def spark():
    """A local, non-Delta Spark session for testing plain PySpark transformation logic.

    Deliberately does not configure Delta Lake — tests that need to read/write actual Delta
    tables belong in an integration test run against a real Databricks cluster (see
    resources/smoke_test.yml), not this fast local unit-test session.
    """
    from pyspark.sql import SparkSession

    session = (
        SparkSession.builder
        .master("local[1]")
        .appName("olist-lakeflow-tests")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    yield session
    session.stop()
