# Databricks notebook source
# MAGIC %md
# MAGIC # 21 — Pipeline Observability
# MAGIC
# MAGIC **Gap being closed:** none of notebooks 01–20 record their own execution — there's no answer
# MAGIC to "is the pipeline running, is it late, did row volume collapse" without manually opening
# MAGIC each notebook's output. This notebook adds a small, reusable run-logging pattern and a health
# MAGIC dashboard query on top of it.
# MAGIC
# MAGIC This notebook is self-contained (it doesn't require editing 01–20), but section 4 shows
# MAGIC exactly how a real notebook would call `log_pipeline_run` around its own logic — treat that
# MAGIC as the pattern to actually adopt inside the pipeline notebooks, once `resources/pipeline.yml`
# MAGIC chains them together as scheduled Job tasks (see the project README).
# MAGIC
# MAGIC Target: `workspace.olist_lakeflow_silver.pipeline_run_log`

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
from datetime import datetime
import uuid

SILVER = f"{CATALOG}.olist_lakeflow_silver"
GOLD = f"{CATALOG}.olist_lakeflow_gold"
ML = f"{CATALOG}.olist_lakeflow_ml"

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {SILVER}.pipeline_run_log (
    run_id STRING,
    pipeline_name STRING,
    task_name STRING,
    status STRING,
    rows_processed BIGINT,
    started_at TIMESTAMP,
    completed_at TIMESTAMP,
    duration_seconds DOUBLE,
    error_message STRING
)
USING DELTA
""")

print("Pipeline run log ready.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. `log_pipeline_run` — the pattern every notebook should wrap itself in

# COMMAND ----------

import time
from contextlib import contextmanager

@contextmanager
def log_pipeline_run(pipeline_name, task_name, row_count_fn=None):
    """
    Usage inside any notebook:

        with log_pipeline_run("olist_lakeflow_pipeline", "silver_transformation",
                               row_count_fn=lambda: spark.table(f"{SILVER}.orders_enriched").count()):
            # ... the notebook's actual transformation logic ...

    Logs one row to pipeline_run_log on success OR failure — a failure still gets logged (with
    the error message captured) rather than silently leaving no record that the task even ran.
    """
    run_id = str(uuid.uuid4())
    started_at = datetime.now()
    start_time = time.time()
    status = "SUCCESS"
    error_message = None
    rows_processed = None

    try:
        yield run_id
        if row_count_fn:
            rows_processed = row_count_fn()
    except Exception as e:
        status = "FAILED"
        error_message = str(e)
        raise
    finally:
        completed_at = datetime.now()
        duration = time.time() - start_time

        spark.createDataFrame([{
            "run_id": run_id,
            "pipeline_name": pipeline_name,
            "task_name": task_name,
            "status": status,
            "rows_processed": rows_processed,
            "started_at": started_at,
            "completed_at": completed_at,
            "duration_seconds": duration,
            "error_message": error_message,
        }]).write.format("delta").mode("append").saveAsTable(f"{SILVER}.pipeline_run_log")

        print(f"[{status}] {pipeline_name}.{task_name} — {duration:.2f}s"
              + (f", {rows_processed} rows" if rows_processed is not None else "")
              + (f" — ERROR: {error_message}" if error_message else ""))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Demonstrate it against real tasks
# MAGIC
# MAGIC A successful task and a deliberately failing one, so both code paths in section 1 are
# MAGIC actually exercised, not just described.

# COMMAND ----------

with log_pipeline_run("olist_lakeflow_pipeline", "demo_gold_check",
                       row_count_fn=lambda: spark.table(f"{GOLD}.revenue").count()):
    _ = spark.table(f"{GOLD}.revenue").count()  # stand-in for a real task's work

# COMMAND ----------

try:
    with log_pipeline_run("olist_lakeflow_pipeline", "demo_intentional_failure"):
        raise ValueError("Simulated failure — proves a failed run still gets logged, not silently dropped.")
except ValueError:
    print("(Exception re-raised as expected — a real Job task would now show as Failed, and the")
    print(" row above still exists in pipeline_run_log with status='FAILED' and the error message.)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Freshness and volume checks
# MAGIC
# MAGIC The two questions a health dashboard tile actually needs answered: "is this fresh enough,"
# MAGIC and "did volume look normal compared to recent history."

# COMMAND ----------

SLA_FRESHNESS_MINUTES = 24 * 60  # generous default for a manually-run project; tighten once scheduled

freshness = spark.sql(f"""
    SELECT
        task_name,
        MAX(completed_at) AS last_success,
        ROUND((unix_timestamp(current_timestamp()) - unix_timestamp(MAX(completed_at))) / 60, 1) AS minutes_since_last_success
    FROM {SILVER}.pipeline_run_log
    WHERE status = 'SUCCESS'
    GROUP BY task_name
""")

freshness_flagged = freshness.withColumn(
    "sla_status",
    F.when(F.col("minutes_since_last_success") > SLA_FRESHNESS_MINUTES, "STALE").otherwise("FRESH")
)

freshness_flagged.orderBy(F.desc("minutes_since_last_success")).show(truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC #### Volume anomaly check
# MAGIC
# MAGIC Compare each run's row count against the trailing average for that same task — flag anything
# MAGIC that collapsed or spiked by more than 50%, the same "100,000 orders yesterday, 7,300 today"
# MAGIC sanity check a real observability layer would run.

# COMMAND ----------

from pyspark.sql.window import Window

runs_with_history = spark.table(f"{SILVER}.pipeline_run_log").filter(
    (F.col("status") == "SUCCESS") & F.col("rows_processed").isNotNull()
)

window_spec = Window.partitionBy("task_name").orderBy("completed_at").rowsBetween(-5, -1)

volume_check = (
    runs_with_history
    .withColumn("trailing_avg_rows", F.avg("rows_processed").over(window_spec))
    .withColumn(
        "volume_change_pct",
        F.when(F.col("trailing_avg_rows").isNotNull() & (F.col("trailing_avg_rows") > 0),
               F.round((F.col("rows_processed") - F.col("trailing_avg_rows")) / F.col("trailing_avg_rows") * 100, 1))
    )
    .withColumn(
        "volume_anomaly",
        F.when(F.abs(F.col("volume_change_pct")) > 50, True).otherwise(False)
    )
)

volume_check.select(
    "task_name", "completed_at", "rows_processed", "trailing_avg_rows", "volume_change_pct", "volume_anomaly"
).orderBy(F.desc("completed_at")).show(20, truncate=False)

anomalies = volume_check.filter(F.col("volume_anomaly") == True)
if anomalies.take(1):
    print(f"\n{anomalies.count()} volume anomaly(ies) detected — worth investigating before trusting downstream Gold/ML numbers.")
else:
    print("\nNo volume anomalies detected (or not enough run history yet to establish a trailing average).")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Health dashboard summary
# MAGIC
# MAGIC The single query a "Pipeline Health" dashboard tile would run.

# COMMAND ----------

spark.sql(f"""
SELECT
    task_name,
    COUNT(*) AS total_runs,
    SUM(CASE WHEN status = 'SUCCESS' THEN 1 ELSE 0 END) AS successful_runs,
    SUM(CASE WHEN status = 'FAILED' THEN 1 ELSE 0 END) AS failed_runs,
    ROUND(AVG(duration_seconds), 1) AS avg_duration_seconds,
    MAX(completed_at) AS last_run
FROM {SILVER}.pipeline_run_log
GROUP BY task_name
ORDER BY last_run DESC
""").show(truncate=False)
