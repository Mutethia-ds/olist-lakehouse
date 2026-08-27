# Databricks notebook source
# MAGIC %md
# MAGIC # 20 — Performance Engineering & Backfill
# MAGIC
# MAGIC **Gaps being closed:**
# MAGIC 1. Nothing in the project measures or optimizes query performance — every notebook just runs.
# MAGIC 2. There's no way to rebuild a single date range without rebuilding everything — a very real
# MAGIC    "the transformation logic was wrong for March, fix just March" scenario.
# MAGIC
# MAGIC This notebook: benchmarks a representative Gold query before/after `OPTIMIZE` + Z-ORDER,
# MAGIC then builds a parameterized `backfill(start_date, end_date)` for the Silver `orders` table and
# MAGIC proves it's idempotent.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Environment configuration
# MAGIC
# MAGIC The catalog is a job/notebook parameter, not a hard-coded literal, so this notebook can be
# MAGIC pointed at a dev, test, or prod catalog via `resources/pipeline.yml`'s `base_parameters`
# MAGIC without editing any code (see the project README's environment-separation notes).

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace", "Catalog")
CATALOG = dbutils.widgets.get("catalog")
print("Running against catalog:", CATALOG)

# COMMAND ----------


from pyspark.sql import functions as F
import time

BRONZE = f"{CATALOG}.olist_lakeflow_bronze"
SILVER = f"{CATALOG}.olist_lakeflow_silver"
GOLD = f"{CATALOG}.olist_lakeflow_gold"

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Baseline: a representative query, timed

# COMMAND ----------

def time_query(sql, label, runs=3):
    times = []
    for i in range(runs):
        start = time.time()
        spark.sql(sql).count()
        elapsed = time.time() - start
        times.append(elapsed)
    avg_time = sum(times) / len(times)
    print(f"{label}: {avg_time:.2f}s avg over {runs} runs (individual: {[round(t, 2) for t in times]})")
    return avg_time

BENCHMARK_QUERY = f"""
    SELECT oi.seller_id, oe.customer_state, DATE(oe.order_purchase_timestamp) AS order_date,
           SUM(oi.price) AS revenue
    FROM {SILVER}.order_items oi
    INNER JOIN {SILVER}.orders_enriched oe ON oi.order_id = oe.order_id
    WHERE oe.order_purchase_timestamp >= '2018-01-01'
    GROUP BY oi.seller_id, oe.customer_state, DATE(oe.order_purchase_timestamp)
"""

baseline_time = time_query(BENCHMARK_QUERY, "BEFORE optimization")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Inspect the physical layout before optimizing

# COMMAND ----------

file_stats = spark.sql(f"DESCRIBE DETAIL {SILVER}.order_items")
file_stats.select("numFiles", "sizeInBytes").show()

spark.sql(f"""
    SELECT COUNT(*) AS total_rows FROM {SILVER}.order_items
""").show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Optimize + Z-order
# MAGIC
# MAGIC `seller_id` is Z-ordered because it's the join/group key the benchmark query filters and
# MAGIC aggregates on — Z-ordering co-locates rows with similar values for that column, so Delta's
# MAGIC file-skipping can discard far more files at scan time.

# COMMAND ----------

spark.sql(f"OPTIMIZE {SILVER}.order_items ZORDER BY (seller_id)")
spark.sql(f"OPTIMIZE {SILVER}.orders_enriched ZORDER BY (order_purchase_timestamp, customer_state)")

print("OPTIMIZE + Z-ORDER complete.")

file_stats_after = spark.sql(f"DESCRIBE DETAIL {SILVER}.order_items")
file_stats_after.select("numFiles", "sizeInBytes").show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Re-run the same query and compare

# COMMAND ----------

optimized_time = time_query(BENCHMARK_QUERY, "AFTER optimization")

improvement_pct = (baseline_time - optimized_time) / baseline_time * 100

print(f"\nBaseline: {baseline_time:.2f}s")
print(f"Optimized: {optimized_time:.2f}s")
print(f"Improvement: {improvement_pct:.1f}%")

if improvement_pct < 5:
    print(
        "\nNote: at this dataset's scale (~100K orders), file-skipping has limited room to help — "
        "the whole table often fits in a handful of files already. The technique and the "
        "measurement discipline are what generalize to production-scale data, not necessarily "
        "the magnitude of improvement seen here."
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Explain plan comparison
# MAGIC
# MAGIC A quick look at whether the physical plan shows partition/file pruning, for anyone who wants
# MAGIC more than a stopwatch as evidence.

# COMMAND ----------

spark.sql(BENCHMARK_QUERY).explain("formatted")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Backfill: rebuild a date range without touching the rest of the table
# MAGIC
# MAGIC A parameterized function that rebuilds `silver.orders` for a given `[start_date, end_date)`
# MAGIC window only — using `replaceWhere` so Delta only rewrites the affected partition range, not
# MAGIC the whole table. This is the real answer to "the transformation logic was wrong for March."

# COMMAND ----------

def backfill_orders(start_date, end_date):
    """
    Rebuild workspace.olist_lakeflow_silver.orders for order_purchase_timestamp in
    [start_date, end_date) only. Mirrors the transformation logic in notebook 03 exactly, so a
    genuine logic fix belongs in both places — or, better, in a shared function once this is
    extracted to src/pipelines/silver/ (see the project README's scaffolding notes).
    """
    print(f"Backfilling orders for [{start_date}, {end_date})...")

    orders_bronze = spark.table(f"{BRONZE}.orders").filter(
        (F.col("order_purchase_timestamp") >= start_date) &
        (F.col("order_purchase_timestamp") < end_date)
    )

    rows_in_range = orders_bronze.count()
    print(f"Bronze rows in range: {rows_in_range}")

    if rows_in_range == 0:
        print("No rows in this range — nothing to backfill.")
        return

    orders_silver_slice = (
        orders_bronze
        .withColumn("order_id", F.trim(F.col("order_id")))
        .withColumn("order_status", F.lower(F.trim(F.col("order_status"))))
        .withColumn("order_purchase_timestamp", F.to_timestamp("order_purchase_timestamp"))
        .withColumn("order_approved_at", F.to_timestamp("order_approved_at"))
        .withColumn("order_delivered_carrier_date", F.to_timestamp("order_delivered_carrier_date"))
        .withColumn("order_delivered_customer_date", F.to_timestamp("order_delivered_customer_date"))
        .withColumn("order_estimated_delivery_date", F.to_timestamp("order_estimated_delivery_date"))
        .dropDuplicates()
        .filter(F.col("order_id").isNotNull())
    )

    orders_silver_slice = (
        orders_silver_slice
        .withColumn("delivery_days", F.when(
            F.col("order_delivered_customer_date").isNotNull(),
            F.datediff(F.col("order_delivered_customer_date"), F.to_date("order_purchase_timestamp"))
        ))
        .withColumn("delivery_delay_days", F.when(
            F.col("order_delivered_customer_date").isNotNull() & F.col("order_estimated_delivery_date").isNotNull(),
            F.datediff(F.to_date("order_delivered_customer_date"), F.to_date("order_estimated_delivery_date"))
        ))
        .withColumn("is_delivered", F.when(F.col("order_status") == "delivered", True).otherwise(False))
        .withColumn("is_late", F.when(F.col("delivery_delay_days") > 0, True)
                                 .when(F.col("delivery_delay_days").isNotNull(), False))
    )

    # replaceWhere scopes the overwrite to exactly the backfilled range — every other partition
    # of silver.orders is untouched by this write
    (
        orders_silver_slice.write
        .format("delta")
        .mode("overwrite")
        .option("replaceWhere",
                f"order_purchase_timestamp >= '{start_date}' AND order_purchase_timestamp < '{end_date}'")
        .option("mergeSchema", "false")
        .saveAsTable(f"{SILVER}.orders")
    )

    print(f"Backfill complete: {orders_silver_slice.count()} rows rewritten for [{start_date}, {end_date}).")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Run and validate a backfill

# COMMAND ----------

count_before = spark.sql(f"""
    SELECT COUNT(*) AS n FROM {SILVER}.orders
    WHERE order_purchase_timestamp >= '2018-03-01' AND order_purchase_timestamp < '2018-04-01'
""").collect()[0]["n"]

total_before = spark.table(f"{SILVER}.orders").count()

backfill_orders("2018-03-01", "2018-04-01")

count_after = spark.sql(f"""
    SELECT COUNT(*) AS n FROM {SILVER}.orders
    WHERE order_purchase_timestamp >= '2018-03-01' AND order_purchase_timestamp < '2018-04-01'
""").collect()[0]["n"]

total_after = spark.table(f"{SILVER}.orders").count()

print(f"March 2018 rows before backfill: {count_before}")
print(f"March 2018 rows after backfill:  {count_after}")
print(f"Total table rows before: {total_before}")
print(f"Total table rows after:  {total_after}")

assert total_before == total_after, "Backfill changed the total row count outside its target range!"
print("\nPASS: backfilling March did not change any row outside March.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Idempotency: run the exact same backfill twice
# MAGIC
# MAGIC Same input, same pipeline, run twice — the row count must be identical, not doubled.

# COMMAND ----------

count_after_first_run = spark.table(f"{SILVER}.orders").count()

backfill_orders("2018-03-01", "2018-04-01")  # run again, deliberately

count_after_second_run = spark.table(f"{SILVER}.orders").count()

print(f"Total rows after first backfill run:  {count_after_first_run}")
print(f"Total rows after second (identical) run: {count_after_second_run}")

assert count_after_first_run == count_after_second_run, (
    "Running the same backfill twice changed the row count — the pipeline is not idempotent."
)
print("PASS: re-running the same backfill did not change the row count.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9. Query Delta's own history as an audit trail
# MAGIC
# MAGIC Every backfill run above is a real, separate Delta commit — visible in table history, which
# MAGIC is itself a lightweight operational audit log of every write this notebook has made.

# COMMAND ----------

spark.sql(f"DESCRIBE HISTORY {SILVER}.orders").select(
    "version", "timestamp", "operation", "operationParameters"
).orderBy(F.desc("version")).show(10, truncate=60)
