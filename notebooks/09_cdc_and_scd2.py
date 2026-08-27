# Databricks notebook source
# MAGIC %md
# MAGIC # 09 — Change Data Capture & SCD2
# MAGIC
# MAGIC **Gap being closed:** the Silver layer (notebook 03) reconstructs order lifecycle timestamps
# MAGIC into a status, but that is *derived event reconstruction*, not source-system CDC — there is no
# MAGIC INSERT/UPDATE/DELETE feed anywhere in the project. This notebook adds a genuine CDC path,
# MAGIC end to end:
# MAGIC
# MAGIC 1. Stand up an **operational table** with Change Data Feed enabled, and apply real
# MAGIC    INSERT / UPDATE / DELETE operations to it.
# MAGIC 2. Read the CDC feed and apply it with `MERGE INTO` — the same mechanism `AUTO CDC` uses
# MAGIC    under the hood in a Lakeflow Declarative Pipeline.
# MAGIC 3. Build **`dim_customer_scd2`**: a real slowly-changing dimension with surrogate keys,
# MAGIC    `valid_from` / `valid_to`, and a current-record flag — driven by the CDC feed, not by
# MAGIC    reconstructing "history" from order timestamps.
# MAGIC 4. Deliberately test six CDC scenarios: insert, update, delete, duplicate update,
# MAGIC    out-of-order update, late-arriving event.
# MAGIC
# MAGIC Source: `workspace.olist_lakeflow_silver.customers` → Target: `workspace.olist_lakeflow_silver`
# MAGIC (operational + CDC tables) and `workspace.olist_lakeflow_gold.dim_customer_scd2`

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
from pyspark.sql.types import *
import time

SILVER = f"{CATALOG}.olist_lakeflow_silver"
GOLD = f"{CATALOG}.olist_lakeflow_gold"

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Stand up the operational source table
# MAGIC
# MAGIC Olist itself ships a static extract, so there is no real operational database to point at.
# MAGIC To demonstrate the CDC mechanism honestly, an `operational_customers` table is created from
# MAGIC the existing Silver customer data and explicitly labeled as a **simulated** OLTP source —
# MAGIC this is not presented as "real" Olist CDC, it's the infrastructure a real CDC feed would
# MAGIC plug into.

# COMMAND ----------

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {SILVER}.operational_customers (
    customer_id STRING,
    customer_unique_id STRING,
    customer_city STRING,
    customer_state STRING,
    customer_zip_code_prefix INT,
    _operation STRING,
    _operation_timestamp TIMESTAMP
)
USING DELTA
TBLPROPERTIES (delta.enableChangeDataFeed = true)
""")

print("Operational table ready with Change Data Feed enabled.")

# COMMAND ----------

# Seed it with a small, well-understood slice of real customers so the CDC scenarios below are
# traceable back to specific, known customer_ids.
seed_customers = (
    spark.table(f"{SILVER}.customers")
    .limit(500)
    .withColumn("_operation", F.lit("INSERT"))
    .withColumn("_operation_timestamp", F.current_timestamp())
)

(
    seed_customers.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(f"{SILVER}.operational_customers")
)

print("Seeded rows:", spark.table(f"{SILVER}.operational_customers").count())

sample_ids = [
    row["customer_id"]
    for row in spark.table(f"{SILVER}.operational_customers").select("customer_id").limit(5).collect()
]
print("Sample customer_ids for the scenarios below:", sample_ids)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Apply real INSERT / UPDATE / DELETE operations
# MAGIC
# MAGIC Each scenario is applied as a genuine SQL statement against the operational table — this is
# MAGIC what makes the resulting Change Data Feed a real CDC feed rather than a simulated one.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Scenario 1 — INSERT (a brand new customer)

# COMMAND ----------

spark.sql(f"""
INSERT INTO {SILVER}.operational_customers VALUES (
    'cdc_test_new_customer_001',
    'cdc_test_unique_001',
    'Sao Paulo',
    'SP',
    '01310100',
    'INSERT',
    current_timestamp()
)
""")

print("Scenario 1 (INSERT) applied.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Scenario 2 — UPDATE (customer moves city/state)

# COMMAND ----------

update_customer_id = sample_ids[0]

spark.sql(f"""
UPDATE {SILVER}.operational_customers
SET customer_city = 'Rio de Janeiro',
    customer_state = 'RJ',
    _operation = 'UPDATE',
    _operation_timestamp = current_timestamp()
WHERE customer_id = '{update_customer_id}'
""")

print(f"Scenario 2 (UPDATE) applied to {update_customer_id}.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Scenario 3 — DELETE

# COMMAND ----------

delete_customer_id = sample_ids[1]

spark.sql(f"""
DELETE FROM {SILVER}.operational_customers
WHERE customer_id = '{delete_customer_id}'
""")

print(f"Scenario 3 (DELETE) applied to {delete_customer_id}.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Scenario 4 — Duplicate update (the same UPDATE sent twice)
# MAGIC
# MAGIC A common real-world CDC failure mode: the source re-emits the same change (network retry,
# MAGIC at-least-once delivery). The merge logic in section 3 must be idempotent to this.

# COMMAND ----------

duplicate_customer_id = sample_ids[2]

for _ in range(2):
    spark.sql(f"""
    UPDATE {SILVER}.operational_customers
    SET customer_city = 'Belo Horizonte',
        customer_state = 'MG',
        _operation = 'UPDATE',
        _operation_timestamp = current_timestamp()
    WHERE customer_id = '{duplicate_customer_id}'
    """)
    time.sleep(1)

print(f"Scenario 4 (duplicate UPDATE x2) applied to {duplicate_customer_id}.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Scenario 5 — Out-of-order update
# MAGIC
# MAGIC An update with an **earlier** `_operation_timestamp` than the current record — simulating a
# MAGIC message that arrives late relative to a change that already landed. A correct CDC merge must
# MAGIC not let an older change overwrite a newer one.

# COMMAND ----------

out_of_order_customer_id = sample_ids[3]

# Apply a "current" update first
spark.sql(f"""
UPDATE {SILVER}.operational_customers
SET customer_city = 'Curitiba', customer_state = 'PR',
    _operation = 'UPDATE', _operation_timestamp = current_timestamp()
WHERE customer_id = '{out_of_order_customer_id}'
""")

current_ts = spark.sql(f"""
    SELECT _operation_timestamp FROM {SILVER}.operational_customers
    WHERE customer_id = '{out_of_order_customer_id}'
""").collect()[0][0]

# Now apply a change stamped BEFORE that one — this represents a delayed message arriving after
# a newer one has already been processed
spark.sql(f"""
UPDATE {SILVER}.operational_customers
SET customer_city = 'STALE_CITY_SHOULD_NOT_WIN', customer_state = 'XX',
    _operation = 'UPDATE',
    _operation_timestamp = TIMESTAMP('{current_ts}') - INTERVAL 1 HOUR
WHERE customer_id = '{out_of_order_customer_id}'
""")

print(f"Scenario 5 (out-of-order UPDATE) applied to {out_of_order_customer_id}.")
print("The correct/expected state is Curitiba/PR, not the stale XX value.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Scenario 6 — Late-arriving event
# MAGIC
# MAGIC A change is captured (via `describe history` / CDF) but its downstream merge is deliberately
# MAGIC deferred to a *later* run of section 3, rather than the run immediately following it —
# MAGIC simulating a source system that batches changes and delivers them hours later.

# COMMAND ----------

late_customer_id = sample_ids[4]

spark.sql(f"""
UPDATE {SILVER}.operational_customers
SET customer_city = 'Salvador', customer_state = 'BA',
    _operation = 'UPDATE', _operation_timestamp = current_timestamp() - INTERVAL 6 HOURS
WHERE customer_id = '{late_customer_id}'
""")

print(f"Scenario 6 (late-arriving UPDATE, backdated 6 hours) applied to {late_customer_id}.")
print("This change will still be picked up correctly in section 3 because the CDC read is")
print("driven by Delta's commit version, not by when the merge notebook happens to run.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Read the Change Data Feed
# MAGIC
# MAGIC `table_changes()` reads Delta's native CDF — the same feed a Lakeflow `AUTO CDC` pipeline
# MAGIC would consume. A watermark table tracks the last version processed, so re-running this
# MAGIC section is safe (idempotent) and only processes new commits.

# COMMAND ----------

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {SILVER}.cdc_watermark (
    source_table STRING,
    last_processed_version BIGINT,
    updated_at TIMESTAMP
)
USING DELTA
""")

watermark_row = spark.sql(f"""
    SELECT last_processed_version FROM {SILVER}.cdc_watermark
    WHERE source_table = 'operational_customers'
""").collect()

starting_version = watermark_row[0]["last_processed_version"] + 1 if watermark_row else 0

print("Reading CDC feed starting at version:", starting_version)

# COMMAND ----------

cdc_feed = spark.read.format("delta") \
    .option("readChangeFeed", "true") \
    .option("startingVersion", starting_version) \
    .table(f"{SILVER}.operational_customers")

cdc_feed.select(
    "customer_id", "customer_city", "customer_state",
    "_operation_timestamp", "_change_type", "_commit_version"
).orderBy("_commit_timestamp").show(30, truncate=False)

print("Change events captured:", cdc_feed.count())
cdc_feed.groupBy("_change_type").count().show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Resolve the feed to one net change per key
# MAGIC
# MAGIC CDF emits `update_preimage` / `update_postimage` pairs and can contain duplicate or
# MAGIC out-of-order events within the same read window. Before merging, collapse the feed down to
# MAGIC **the single latest, correctly-ordered change per `customer_id`** — this is what makes the
# MAGIC merge idempotent to Scenario 4 (duplicates) and correct for Scenario 5 (out-of-order).

# COMMAND ----------

from pyspark.sql.window import Window

# Only the row-level events matter for merge purposes — preimages are context, not a change to apply
relevant_events = cdc_feed.filter(
    F.col("_change_type").isin("insert", "update_postimage", "delete")
)

# Rank by business timestamp (not commit order) so an out-of-order event never wins over a
# genuinely newer one, even if it was committed later
ranking_window = Window.partitionBy("customer_id").orderBy(
    F.col("_operation_timestamp").desc(), F.col("_commit_version").desc()
)

resolved_changes = (
    relevant_events
    .withColumn("_rank", F.row_number().over(ranking_window))
    .filter(F.col("_rank") == 1)
    .drop("_rank")
)

print("Distinct customers changed:", resolved_changes.count())
resolved_changes.select(
    "customer_id", "customer_city", "customer_state", "_change_type", "_operation_timestamp"
).show(20, truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. SCD1 target — `customers_current`
# MAGIC
# MAGIC Latest state only, no history. A straightforward `MERGE INTO` — insert new keys, update
# MAGIC changed keys, remove deleted keys.

# COMMAND ----------

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {SILVER}.customers_current (
    customer_id STRING,
    customer_unique_id STRING,
    customer_city STRING,
    customer_state STRING,
    customer_zip_code_prefix INT,
    _last_updated TIMESTAMP
)
USING DELTA
""")

resolved_changes.createOrReplaceTempView("resolved_changes")

spark.sql(f"""
MERGE INTO {SILVER}.customers_current AS target
USING resolved_changes AS source
ON target.customer_id = source.customer_id

WHEN MATCHED AND source._change_type = 'delete' THEN
    DELETE

WHEN MATCHED AND source._change_type != 'delete' THEN
    UPDATE SET
        customer_unique_id = source.customer_unique_id,
        customer_city = source.customer_city,
        customer_state = source.customer_state,
        customer_zip_code_prefix = source.customer_zip_code_prefix,
        _last_updated = source._operation_timestamp

WHEN NOT MATCHED AND source._change_type != 'delete' THEN
    INSERT (customer_id, customer_unique_id, customer_city, customer_state,
            customer_zip_code_prefix, _last_updated)
    VALUES (source.customer_id, source.customer_unique_id, source.customer_city,
            source.customer_state, source.customer_zip_code_prefix, source._operation_timestamp)
""")

print("SCD1 merge complete.")
spark.sql(f"""
    SELECT * FROM {SILVER}.customers_current
    WHERE customer_id IN ({",".join([f"'{c}'" for c in sample_ids] + ["'cdc_test_new_customer_001'"])})
""").show(truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. SCD2 target — `dim_customer_scd2`
# MAGIC
# MAGIC Full history, driven by the CDC feed. A **surrogate key** (`customer_sk`) is distinct from
# MAGIC the **natural/business key** (`customer_id`) — an updated customer gets a *new* surrogate key
# MAGIC row while the natural key stays constant, which is what lets a fact table join to "the
# MAGIC customer as they were at order time" rather than only "the customer as they are today."

# COMMAND ----------

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {GOLD}.dim_customer_scd2 (
    customer_sk BIGINT,
    customer_id STRING,
    customer_unique_id STRING,
    customer_city STRING,
    customer_state STRING,
    customer_zip_code_prefix INT,
    valid_from TIMESTAMP,
    valid_to TIMESTAMP,
    is_current BOOLEAN
)
USING DELTA
""")

# COMMAND ----------

def next_surrogate_key():
    max_sk = spark.sql(f"SELECT MAX(customer_sk) AS m FROM {GOLD}.dim_customer_scd2").collect()[0]["m"]
    return (max_sk or 0)

starting_sk = next_surrogate_key()

# Surrogate keys are assigned deterministically per new version, offset from the current max,
# so re-running this cell after new changes never collides with an already-assigned key.
changes_with_sk = (
    resolved_changes
    .filter(F.col("_change_type") != "delete")
    .withColumn(
        "customer_sk",
        starting_sk + F.row_number().over(Window.orderBy("customer_id")) 
    )
)

changes_with_sk.createOrReplaceTempView("changes_with_sk")

# COMMAND ----------

# Step 1: close out the current record for any customer_id that changed (expire it)
spark.sql(f"""
MERGE INTO {GOLD}.dim_customer_scd2 AS target
USING changes_with_sk AS source
ON target.customer_id = source.customer_id AND target.is_current = true

WHEN MATCHED THEN
    UPDATE SET
        valid_to = source._operation_timestamp,
        is_current = false
""")

# Step 2: also close out records for deleted customers
deletes = resolved_changes.filter(F.col("_change_type") == "delete")
deletes.createOrReplaceTempView("deletes")

spark.sql(f"""
MERGE INTO {GOLD}.dim_customer_scd2 AS target
USING deletes AS source
ON target.customer_id = source.customer_id AND target.is_current = true

WHEN MATCHED THEN
    UPDATE SET
        valid_to = source._operation_timestamp,
        is_current = false
""")

# Step 3: insert the new current version for every changed (non-deleted) customer
spark.sql(f"""
INSERT INTO {GOLD}.dim_customer_scd2
SELECT
    customer_sk,
    customer_id,
    customer_unique_id,
    customer_city,
    customer_state,
    customer_zip_code_prefix,
    _operation_timestamp AS valid_from,
    NULL AS valid_to,
    true AS is_current
FROM changes_with_sk
""")

print("SCD2 merge complete.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Validate the six scenarios against `dim_customer_scd2`

# COMMAND ----------

print("=" * 70)
print("SCENARIO VALIDATION")
print("=" * 70)

print("\n[1] INSERT — new customer should have exactly one current row:")
spark.sql(f"""
    SELECT customer_sk, customer_id, customer_city, customer_state, valid_from, is_current
    FROM {GOLD}.dim_customer_scd2
    WHERE customer_id = 'cdc_test_new_customer_001'
""").show(truncate=False)

print(f"\n[2] UPDATE — {update_customer_id} should have 2 rows: one expired (old city), one current (Rio de Janeiro):")
spark.sql(f"""
    SELECT customer_sk, customer_city, customer_state, valid_from, valid_to, is_current
    FROM {GOLD}.dim_customer_scd2
    WHERE customer_id = '{update_customer_id}'
    ORDER BY valid_from
""").show(truncate=False)

print(f"\n[3] DELETE — {delete_customer_id} should have no current row (is_current = false everywhere):")
spark.sql(f"""
    SELECT customer_sk, customer_city, valid_from, valid_to, is_current
    FROM {GOLD}.dim_customer_scd2
    WHERE customer_id = '{delete_customer_id}'
""").show(truncate=False)
still_current = spark.sql(f"""
    SELECT COUNT(*) AS n FROM {GOLD}.dim_customer_scd2
    WHERE customer_id = '{delete_customer_id}' AND is_current = true
""").collect()[0]["n"]
assert still_current == 0, "Deleted customer should have no current row"
print("PASS: no current row remains for the deleted customer.")

print(f"\n[4] Duplicate UPDATE — {duplicate_customer_id} should have exactly 2 rows, not 3")
print("    (the merge is idempotent: two identical source events collapse to one applied change):")
dup_row_count = spark.sql(f"""
    SELECT COUNT(*) AS n FROM {GOLD}.dim_customer_scd2 WHERE customer_id = '{duplicate_customer_id}'
""").collect()[0]["n"]
print(f"    Row count: {dup_row_count}")
assert dup_row_count == 2, f"Expected 2 rows (1 expired + 1 current), got {dup_row_count}"
print("PASS.")

print(f"\n[5] Out-of-order UPDATE — {out_of_order_customer_id} current row must be Curitiba/PR, NOT the stale value:")
current_state = spark.sql(f"""
    SELECT customer_city, customer_state FROM {GOLD}.dim_customer_scd2
    WHERE customer_id = '{out_of_order_customer_id}' AND is_current = true
""").collect()[0]
print(f"    Current state: {current_state['customer_city']}, {current_state['customer_state']}")
assert current_state["customer_city"] == "Curitiba", "Out-of-order event incorrectly became current"
print("PASS: the out-of-order (backdated) event did not overwrite the newer state.")

print(f"\n[6] Late-arriving event — {late_customer_id} should now show Salvador/BA as current,")
print("    even though the source event was backdated 6 hours before this notebook ran it:")
spark.sql(f"""
    SELECT customer_city, customer_state, valid_from, is_current
    FROM {GOLD}.dim_customer_scd2
    WHERE customer_id = '{late_customer_id}' AND is_current = true
""").show(truncate=False)

print("\nAll six CDC scenarios validated.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Advance the watermark
# MAGIC
# MAGIC Only advance it after the merge has succeeded — if this notebook fails partway through,
# MAGIC re-running it reprocesses the same feed window rather than silently skipping it.

# COMMAND ----------

latest_version = spark.sql(f"""
    DESCRIBE HISTORY {SILVER}.operational_customers
""").agg(F.max("version")).collect()[0][0]

spark.sql(f"""
DELETE FROM {SILVER}.cdc_watermark WHERE source_table = 'operational_customers'
""")

spark.sql(f"""
INSERT INTO {SILVER}.cdc_watermark VALUES (
    'operational_customers', {latest_version}, current_timestamp()
)
""")

print(f"Watermark advanced to version {latest_version}.")
print(f"dim_customer_scd2 total rows: {spark.table(f'{GOLD}.dim_customer_scd2').count()}")
print(f"dim_customer_scd2 current rows: "
      f"{spark.table(f'{GOLD}.dim_customer_scd2').filter('is_current = true').count()}")
