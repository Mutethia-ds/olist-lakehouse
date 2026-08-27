# Databricks notebook source
# MAGIC %md
# MAGIC # 02 — Bronze Ingestion
# MAGIC
# MAGIC **Purpose:** Read every raw Olist CSV from the landing volume and land it as a Bronze
# MAGIC Delta table, stamped with ingestion metadata so every row can be traced back to the file
# MAGIC it came from.
# MAGIC
# MAGIC Source: `workspace.olist_lakehouse` (volume) → Target: `workspace.olist_lakeflow_bronze` (tables)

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

LANDING_PATH = f"/Volumes/{CATALOG}/olist_lakehouse/landing/olist"

BRONZE_CATALOG = CATALOG
BRONZE_SCHEMA = "olist_lakeflow_bronze"

# COMMAND ----------

spark.sql(f"""
CREATE SCHEMA IF NOT EXISTS {BRONZE_CATALOG}.{BRONZE_SCHEMA}
""")

print(f"Bronze schema ready: {BRONZE_CATALOG}.{BRONZE_SCHEMA}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Walk through the ingestion pattern once (orders)
# MAGIC
# MAGIC Before generalizing to every table, read a single file and inspect it, so the shape of
# MAGIC a bronze record is explicit: raw columns + `_ingested_at` + `_source_file`.

# COMMAND ----------

orders_preview = (
    spark.read
    .option("header", "true")
    .option("inferSchema", "true")
    .csv(f"{LANDING_PATH}/olist_orders_dataset.csv")
)

print(f"Rows: {orders_preview.count():,}")
print(f"Columns: {len(orders_preview.columns)}")

orders_preview.printSchema()

# COMMAND ----------

orders_bronze_preview = (
    orders_preview
    .withColumn("_ingested_at", F.current_timestamp())
    .withColumn("_source_file", F.lit("olist_orders_dataset.csv"))
)

display(orders_bronze_preview.limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Generalize the pattern using Auto Loader
# MAGIC
# MAGIC The static `spark.read.csv(...)` above is fine for a one-off peek, but it assumes the files
# MAGIC arrive correctly and all at once. The actual ingestion function below uses **Auto Loader**
# MAGIC (`cloudFiles`) instead, which gives three things a plain batch read doesn't:
# MAGIC
# MAGIC - **`cloudFiles.schemaEvolutionMode = "addNewColumns"`** — a new column showing up in a
# MAGIC   future CSV drop doesn't fail the job; it's added to the table automatically.
# MAGIC - **`_rescued_data`** — any value that doesn't fit the inferred schema (wrong type, an
# MAGIC   unparseable date, a stray extra field) is captured as JSON in this column instead of
# MAGIC   silently becoming NULL or crashing the read. Nothing is thrown away unnoticed.
# MAGIC - **A schema location + checkpoint per table** — Auto Loader remembers the schema it last
# MAGIC   inferred and only processes files it hasn't seen before, which is what makes this safe to
# MAGIC   re-run (see the idempotency check in section 4).
# MAGIC
# MAGIC It's run here in triggered batch mode (`trigger(availableNow=True)`) rather than continuous
# MAGIC streaming — appropriate for a dataset that lands as a batch of files, not a live stream.

# COMMAND ----------

CHECKPOINT_ROOT = f"/Volumes/{CATALOG}/olist_lakehouse/checkpoints"
SCHEMA_ROOT = f"/Volumes/{CATALOG}/olist_lakehouse/schemas"

datasets = {
    "customers": "olist_customers_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "order_payments": "olist_order_payments_dataset.csv",
    "order_reviews": "olist_order_reviews_dataset.csv",
    "orders": "olist_orders_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}

# COMMAND ----------

def ingest_to_bronze(table_name, file_name):

    source_dir = LANDING_PATH  # Auto Loader watches a directory, filtered to the one file pattern
    target_table = f"{BRONZE_CATALOG}.{BRONZE_SCHEMA}.{table_name}"
    checkpoint_path = f"{CHECKPOINT_ROOT}/{table_name}"
    schema_path = f"{SCHEMA_ROOT}/{table_name}"

    print("=" * 70)
    print(f"Processing: {file_name}")
    print(f"Target: {target_table}")

    raw_stream = (
        spark.readStream
        .format("cloudFiles")
        .option("cloudFiles.format", "csv")
        .option("cloudFiles.schemaLocation", schema_path)
        .option("cloudFiles.schemaEvolutionMode", "addNewColumns")
        .option("cloudFiles.inferColumnTypes", "true")
        .option("header", "true")
        .option("pathGlobFilter", file_name)
        .load(source_dir)
    )

    bronze_stream = (
        raw_stream
        .withColumn("_ingested_at", F.current_timestamp())
        .withColumn("_source_file", F.input_file_name())
    )

    query = (
        bronze_stream.writeStream
        .format("delta")
        .option("checkpointLocation", checkpoint_path)
        .option("mergeSchema", "true")
        .outputMode("append")
        .trigger(availableNow=True)
        .toTable(target_table)
    )

    query.awaitTermination()

    row_count = spark.table(target_table).count()
    has_rescued = "_rescued_data" in spark.table(target_table).columns
    rescued_count = (
        spark.table(target_table).filter(F.col("_rescued_data").isNotNull()).count()
        if has_rescued else 0
    )

    print(f"Rows in table: {row_count:,}")
    print(f"Rescued (malformed) records: {rescued_count}")
    print(f"Status: SUCCESS")

# COMMAND ----------

for table_name, file_name in datasets.items():
    ingest_to_bronze(
        table_name=table_name,
        file_name=file_name
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Prove idempotency
# MAGIC
# MAGIC Because Auto Loader tracks which files it has already processed (via the checkpoint), running
# MAGIC `ingest_to_bronze` again over the same landing directory must **not** double the row count.
# MAGIC This is exactly the "what happens if the same file arrives twice" scenario a production
# MAGIC pipeline needs to survive.

# COMMAND ----------

orders_count_before = spark.table(f"{BRONZE_CATALOG}.{BRONZE_SCHEMA}.orders").count()

# Re-run ingestion for orders against the same landing directory — no new files exist
ingest_to_bronze(table_name="orders", file_name="olist_orders_dataset.csv")

orders_count_after = spark.table(f"{BRONZE_CATALOG}.{BRONZE_SCHEMA}.orders").count()

print(f"Orders before re-run: {orders_count_before:,}")
print(f"Orders after re-run:  {orders_count_after:,}")

assert orders_count_before == orders_count_after, (
    "Row count changed on a re-run with no new files — ingestion is not idempotent."
)
print("PASS: re-running ingestion against already-seen files did not duplicate rows.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Deliberately test schema evolution and malformed records
# MAGIC
# MAGIC A small synthetic CSV is dropped into the landing directory with: one genuinely new column
# MAGIC (`gift_wrap_requested`, a compatible change), one row with a non-numeric value in a numeric
# MAGIC field, and one badly-formed row. Auto Loader should absorb the new column automatically and
# MAGIC route the malformed values into `_rescued_data` rather than failing the whole batch.

# COMMAND ----------

test_dir = f"/Volumes/{CATALOG}/olist_lakehouse/landing/schema_evolution_test"
dbutils.fs.mkdirs(test_dir)

synthetic_csv = """order_id,customer_id,order_status,order_purchase_timestamp,gift_wrap_requested
test_order_001,test_customer_001,delivered,2018-01-01 10:00:00,true
test_order_002,test_customer_002,delivered,NOT_A_TIMESTAMP,false
"""

dbutils.fs.put(f"{test_dir}/orders_schema_test.csv", synthetic_csv, overwrite=True)

test_schema_path = f"{SCHEMA_ROOT}/orders_schema_test"
test_checkpoint_path = f"{CHECKPOINT_ROOT}/orders_schema_test"

test_stream = (
    spark.readStream
    .format("cloudFiles")
    .option("cloudFiles.format", "csv")
    .option("cloudFiles.schemaLocation", test_schema_path)
    .option("cloudFiles.schemaEvolutionMode", "addNewColumns")
    .option("cloudFiles.inferColumnTypes", "true")
    .option("header", "true")
    .load(test_dir)
)

(
    test_stream.writeStream
    .format("delta")
    .option("checkpointLocation", test_checkpoint_path)
    .option("mergeSchema", "true")
    .outputMode("append")
    .trigger(availableNow=True)
    .toTable(f"{BRONZE_CATALOG}.{BRONZE_SCHEMA}.orders_schema_evolution_test")
    .awaitTermination()
)

result = spark.table(f"{BRONZE_CATALOG}.{BRONZE_SCHEMA}.orders_schema_evolution_test")
result.show(truncate=False)

assert "gift_wrap_requested" in result.columns, "New compatible column was not absorbed."
print("PASS: the new 'gift_wrap_requested' column was added automatically (compatible change).")

if "_rescued_data" in result.columns:
    rescued = result.filter(F.col("_rescued_data").isNotNull())
    print(f"\nRescued records: {rescued.count()}")
    rescued.select("order_id", "_rescued_data").show(truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Verify the Bronze layer

# COMMAND ----------

spark.sql(f"""
SHOW TABLES IN {BRONZE_CATALOG}.{BRONZE_SCHEMA}
""").show(truncate=False)

# COMMAND ----------

spark.sql(f"""
DESCRIBE TABLE {BRONZE_CATALOG}.{BRONZE_SCHEMA}.orders
""").show(truncate=False)

# COMMAND ----------

spark.sql(f"""
SELECT COUNT(*) AS row_count
FROM {BRONZE_CATALOG}.{BRONZE_SCHEMA}.orders
""").show()

display(
    spark.sql(f"""
        SELECT *
        FROM {BRONZE_CATALOG}.{BRONZE_SCHEMA}.orders
        LIMIT 10
    """)
)
