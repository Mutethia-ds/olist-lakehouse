# Databricks notebook source
# MAGIC %md
# MAGIC # 13 — ML Monitoring & Drift Detection
# MAGIC
# MAGIC **Gap being closed:** notebook `08` compares predicted risk to actual outcome exactly once,
# MAGIC as a point-in-time validation check. There is no ongoing monitoring — nothing tracks whether
# MAGIC the model's inputs or its accuracy are drifting over time, and nothing decides when a
# MAGIC retrain is warranted.
# MAGIC
# MAGIC This notebook is meant to be **run repeatedly** (e.g. weekly, once real ongoing order flow
# MAGIC exists) rather than once. Each run:
# MAGIC 1. Logs prediction volume and the risk-category distribution for the current window.
# MAGIC 2. Computes **feature drift** (Population Stability Index) between the training reference
# MAGIC    distribution and the current scored population.
# MAGIC 3. Computes **realized performance** wherever an actual outcome now exists.
# MAGIC 4. Applies explicit thresholds and raises a flag — not just a number — when either drift or
# MAGIC    performance crosses a line worth a human looking at.
# MAGIC
# MAGIC Source: `workspace.olist_lakeflow_ml.{model_features, negative_review_predictions}` → Target:
# MAGIC `workspace.olist_lakeflow_ml.{feature_drift_metrics, model_performance_metrics, monitoring_alerts}`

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

ML = f"{CATALOG}.olist_lakeflow_ml"
MONITORING_RUN_ID = str(uuid.uuid4())

DRIFT_ALERT_THRESHOLD = 0.25        # PSI above this = investigate; Databricks/industry convention
PERFORMANCE_ALERT_THRESHOLD = 0.15  # PR-AUC below this on recent data = investigate

print("Monitoring run ID:", MONITORING_RUN_ID)

# COMMAND ----------

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {ML}.feature_drift_metrics (
    monitoring_run_id STRING,
    feature_name STRING,
    psi DOUBLE,
    drift_status STRING,
    evaluated_at TIMESTAMP
)
USING DELTA
""")

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {ML}.model_performance_metrics (
    monitoring_run_id STRING,
    window_orders BIGINT,
    window_pr_auc DOUBLE,
    window_roc_auc DOUBLE,
    window_precision DOUBLE,
    window_recall DOUBLE,
    evaluated_at TIMESTAMP
)
USING DELTA
""")

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {ML}.monitoring_alerts (
    alert_id STRING,
    monitoring_run_id STRING,
    alert_type STRING,
    severity STRING,
    message STRING,
    raised_at TIMESTAMP
)
USING DELTA
""")

print("Monitoring tables ready.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Prediction volume and distribution

# COMMAND ----------

predictions = spark.table(f"{ML}.negative_review_predictions")

print("Scored orders:", predictions.count())
predictions.groupBy("risk_category").agg(
    F.count("*").alias("orders"),
    F.round(F.avg("negative_review_probability") * 100, 2).alias("avg_probability")
).orderBy(F.desc("avg_probability")).show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Feature drift — Population Stability Index (PSI)
# MAGIC
# MAGIC PSI compares the distribution of a feature in the current scored population against the
# MAGIC distribution it had in the training reference set, using the same 10 percentile-based bins
# MAGIC for both. As a rule of thumb: **PSI < 0.1** = no significant shift, **0.1–0.25** = moderate
# MAGIC shift worth watching, **> 0.25** = significant drift, worth investigating before trusting the
# MAGIC model's calibration.

# COMMAND ----------

def compute_psi(reference_df, current_df, column, buckets=10):
    """PSI for one numeric column, binned on the reference distribution's own quantiles."""
    quantiles = reference_df.approxQuantile(
        column, [i / buckets for i in range(1, buckets)], 0.01
    )
    quantiles = sorted(set(quantiles))
    if len(quantiles) < 2:
        return None  # not enough spread to bin meaningfully

    edges = [float("-inf")] + quantiles + [float("inf")]

    def bucketed(df):
        expr = F.lit(0)
        for i in range(len(edges) - 1):
            expr = F.when(
                (F.col(column) > edges[i]) & (F.col(column) <= edges[i + 1]), i
            ).otherwise(expr)
        return df.withColumn("_bucket", expr)

    ref_dist = (
        bucketed(reference_df).groupBy("_bucket").count()
        .withColumn("ref_pct", F.col("count") / reference_df.count())
        .select("_bucket", "ref_pct")
    )
    cur_dist = (
        bucketed(current_df).groupBy("_bucket").count()
        .withColumn("cur_pct", F.col("count") / current_df.count())
        .select("_bucket", "cur_pct")
    )

    joined = (
        ref_dist.join(cur_dist, on="_bucket", how="outer")
        .fillna({"ref_pct": 0.0001, "cur_pct": 0.0001})
        .withColumn(
            "psi_component",
            (F.col("cur_pct") - F.col("ref_pct")) * F.log(F.col("cur_pct") / F.col("ref_pct"))
        )
    )

    return joined.agg(F.sum("psi_component")).collect()[0][0]

# COMMAND ----------

reference_features = spark.table(f"{ML}.model_features")  # training-time reference distribution
current_features = predictions  # the population actually scored (may include newer orders)

drift_columns = [
    "total_payment_value", "total_product_value", "total_freight_value",
    "item_count", "unique_product_count", "unique_seller_count",
    "freight_ratio", "average_item_value"
]

drift_results = []

for column in drift_columns:
    psi = compute_psi(reference_features, current_features, column)
    if psi is None:
        continue

    status = "STABLE" if psi < 0.1 else ("MODERATE_SHIFT" if psi < DRIFT_ALERT_THRESHOLD else "SIGNIFICANT_DRIFT")
    drift_results.append((column, psi, status))
    print(f"{column:30} PSI={psi:.4f}  [{status}]")

# COMMAND ----------

drift_df = spark.createDataFrame(
    [(MONITORING_RUN_ID, name, float(psi), status, datetime.now()) for name, psi, status in drift_results],
    ["monitoring_run_id", "feature_name", "psi", "drift_status", "evaluated_at"]
)

drift_df.write.format("delta").mode("append").saveAsTable(f"{ML}.feature_drift_metrics")

drifted_features = [name for name, psi, status in drift_results if status == "SIGNIFICANT_DRIFT"]

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Realized performance on orders that now have an outcome
# MAGIC
# MAGIC Orders that were unlabeled at scoring time eventually receive a review. Wherever `target` is
# MAGIC now populated, the prediction can be checked against reality — this is the actual "is the
# MAGIC model still working" signal, as opposed to drift, which only signals "the input population
# MAGIC changed" (which may or may not matter for accuracy).

# COMMAND ----------

evaluable = predictions.filter(F.col("target").isNotNull())
window_orders = evaluable.count()

print("Orders with a known outcome to evaluate against:", window_orders)

if window_orders > 0:
    from pyspark.ml.evaluation import BinaryClassificationEvaluator
    from pyspark.sql.functions import col

    eval_df = evaluable.select(
        col("target").cast("double").alias("label"),
        col("negative_review_probability"),
        col("predicted_negative_review").cast("double").alias("prediction")
    ).withColumn(
        "rawPrediction",
        F.array(F.lit(1.0) - F.col("negative_review_probability"), F.col("negative_review_probability"))
    )

    from pyspark.ml.linalg import Vectors, VectorUDT
    to_vector = F.udf(lambda arr: Vectors.dense(arr), VectorUDT())
    eval_df = eval_df.withColumn("rawPrediction", to_vector("rawPrediction"))

    roc_eval = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderROC")
    pr_eval = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderPR")

    window_roc_auc = roc_eval.evaluate(eval_df)
    window_pr_auc = pr_eval.evaluate(eval_df)

    tp = eval_df.filter((col("label") == 1) & (col("prediction") == 1)).count()
    fp = eval_df.filter((col("label") == 0) & (col("prediction") == 1)).count()
    fn = eval_df.filter((col("label") == 1) & (col("prediction") == 0)).count()
    window_precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    window_recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    print(f"Window PR-AUC:  {window_pr_auc:.4f}")
    print(f"Window ROC-AUC: {window_roc_auc:.4f}")
    print(f"Window precision: {window_precision:.4f}")
    print(f"Window recall:    {window_recall:.4f}")

    spark.createDataFrame([{
        "monitoring_run_id": MONITORING_RUN_ID,
        "window_orders": window_orders,
        "window_pr_auc": float(window_pr_auc),
        "window_roc_auc": float(window_roc_auc),
        "window_precision": float(window_precision),
        "window_recall": float(window_recall),
        "evaluated_at": datetime.now(),
    }]).write.format("delta").mode("append").saveAsTable(f"{ML}.model_performance_metrics")
else:
    window_pr_auc = None
    print("No labeled outcomes available yet in this window — performance check skipped, "
          "drift check above still applies.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Alert thresholds
# MAGIC
# MAGIC Explicit rules, not just numbers left for someone to notice:
# MAGIC ```
# MAGIC if any feature's PSI > 0.25:        raise a drift alert
# MAGIC if window PR-AUC < 0.15:            raise a performance alert (retrain/review candidate)
# MAGIC ```
# MAGIC These thresholds are deliberately conservative starting points — tune them once a few real
# MAGIC monitoring runs establish what normal week-to-week variance actually looks like for this
# MAGIC model.

# COMMAND ----------

alerts = []

if drifted_features:
    alerts.append({
        "alert_id": str(uuid.uuid4()),
        "monitoring_run_id": MONITORING_RUN_ID,
        "alert_type": "FEATURE_DRIFT",
        "severity": "WARNING",
        "message": f"Significant drift (PSI > {DRIFT_ALERT_THRESHOLD}) detected in: {', '.join(drifted_features)}",
        "raised_at": datetime.now(),
    })

if window_pr_auc is not None and window_pr_auc < PERFORMANCE_ALERT_THRESHOLD:
    alerts.append({
        "alert_id": str(uuid.uuid4()),
        "monitoring_run_id": MONITORING_RUN_ID,
        "alert_type": "PERFORMANCE_DEGRADATION",
        "severity": "CRITICAL",
        "message": f"Window PR-AUC ({window_pr_auc:.4f}) fell below the retraining threshold "
                   f"({PERFORMANCE_ALERT_THRESHOLD}). Recommend reviewing recent data quality "
                   f"before retraining — a drift alert alongside this one points at the cause; "
                   f"no drift alert alongside it suggests the issue is elsewhere (label quality, "
                   f"a genuine behavior shift, etc.).",
        "raised_at": datetime.now(),
    })

if alerts:
    spark.createDataFrame(alerts).write.format("delta").mode("append").saveAsTable(f"{ML}.monitoring_alerts")
    print(f"{len(alerts)} alert(s) raised this run:")
    for a in alerts:
        print(f"  [{a['severity']}] {a['alert_type']}: {a['message']}")
else:
    print("No alerts raised this run — drift and performance are within thresholds.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Monitoring dashboard query
# MAGIC
# MAGIC The query a monitoring dashboard tile would run — drift and performance trend side by side
# MAGIC across every run this notebook has ever produced.

# COMMAND ----------

spark.sql(f"""
SELECT
    d.evaluated_at,
    d.feature_name,
    d.psi,
    d.drift_status,
    p.window_pr_auc,
    p.window_orders
FROM {ML}.feature_drift_metrics d
LEFT JOIN {ML}.model_performance_metrics p
    ON d.monitoring_run_id = p.monitoring_run_id
ORDER BY d.evaluated_at DESC, d.psi DESC
LIMIT 50
""").show(truncate=False)

spark.sql(f"""
SELECT * FROM {ML}.monitoring_alerts ORDER BY raised_at DESC LIMIT 20
""").show(truncate=False)
