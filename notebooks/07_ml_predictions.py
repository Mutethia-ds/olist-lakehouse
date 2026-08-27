# Databricks notebook source
# MAGIC %md
# MAGIC # 07 — ML Predictions
# MAGIC
# MAGIC **Purpose:** Load the registered negative-review-risk model and batch-score orders,
# MAGIC producing the risk-category Gold table that BI, Genie and operations consume.
# MAGIC
# MAGIC The model is loaded from the Unity Catalog Model Registry (not re-trained here) — the same
# MAGIC preprocessing + GBT pipeline that was fit and evaluated in `06_ml_training_evaluation`.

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
from pyspark.ml.functions import vector_to_array
import mlflow

ML = f"{CATALOG}.olist_lakeflow_ml"

mlflow.set_registry_uri("databricks-uc")

model_uri = f"models:/{ML}.negative_review_gbt/latest"
scoring_pipeline = mlflow.spark.load_model(model_uri)

print("Loaded model:", model_uri)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Score every order
# MAGIC
# MAGIC `order_features_all` (written at the end of `05_ml_feature_engineering`) includes orders
# MAGIC that don't have a review yet (`target IS NULL`). Scoring the full population — not just the
# MAGIC labeled test set — is what makes this genuine batch inference rather than a held-out
# MAGIC evaluation.

# COMMAND ----------

order_features = spark.table(f"{ML}.order_features_all")

print("Orders to score:", order_features.count())

raw_predictions = scoring_pipeline.transform(order_features)

raw_predictions.select("order_id", "target", "prediction", "probability").show(10, truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Derive risk category
# MAGIC
# MAGIC The operating threshold (`predicted_negative_review`) and the risk bands below were chosen
# MAGIC in `06_ml_training_evaluation`'s threshold-analysis section and are kept consistent
# MAGIC everywhere downstream — including the SQL view built later in this notebook — so "High Risk"
# MAGIC always means the same probability range no matter where it's read from.

# COMMAND ----------

PREDICTION_THRESHOLD = 0.15
HIGH_RISK_THRESHOLD = 0.20
MEDIUM_RISK_THRESHOLD = 0.15

final_predictions = (
    raw_predictions
    .withColumn("negative_review_probability", vector_to_array(F.col("probability"))[1])
    .withColumn(
        "predicted_negative_review",
        F.when(F.col("negative_review_probability") >= PREDICTION_THRESHOLD, 1).otherwise(0)
    )
    .withColumn(
        "risk_category",
        F.when(F.col("negative_review_probability") >= HIGH_RISK_THRESHOLD, "High Risk")
         .when(F.col("negative_review_probability") >= MEDIUM_RISK_THRESHOLD, "Medium Risk")
         .otherwise("Low Risk")
    )
)

final_predictions.select(
    "target", "negative_review_probability", "predicted_negative_review", "risk_category"
).show(10, truncate=False)

final_predictions.groupBy("risk_category").count().orderBy(F.desc("count")).show()
final_predictions.groupBy("predicted_negative_review").count().show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Build the ML Gold prediction table
# MAGIC
# MAGIC **Grain:** one row per `order_id`. `target` is kept (NULL for unreviewed orders) so this one
# MAGIC table doubles as both the scored population and the model-monitoring source — actual outcome
# MAGIC vs. predicted risk, wherever an outcome exists.

# COMMAND ----------

ml_gold = final_predictions.select(
    "order_id",
    "customer_state",
    "order_purchase_timestamp",
    "total_payment_value",
    "total_product_value",
    "total_freight_value",
    "payment_count",
    "max_payment_installments",
    "primary_payment_type",
    "item_count",
    "unique_product_count",
    "unique_seller_count",
    "order_year",
    "order_month",
    "order_day_of_week",
    "order_hour",
    "is_weekend",
    "freight_ratio",
    "items_per_seller",
    "items_per_product",
    "average_item_value",
    "negative_review_probability",
    "predicted_negative_review",
    "risk_category",
    "target"
)

print("Rows:", ml_gold.count())
print("Distinct orders:", ml_gold.select("order_id").distinct().count())
ml_gold.printSchema()

# COMMAND ----------

# MAGIC %md
# MAGIC #### Validate before writing

# COMMAND ----------

print("Null probabilities:", ml_gold.filter(F.col("negative_review_probability").isNull()).count())
print("Null risk categories:", ml_gold.filter(F.col("risk_category").isNull()).count())

ml_gold.groupBy("risk_category").agg(
    F.count("*").alias("orders"),
    F.round(F.avg("negative_review_probability") * 100, 2).alias("avg_predicted_probability")
).orderBy(F.desc("avg_predicted_probability")).show()

# Where an actual outcome (target) exists, compare it against the prediction — this is the same
# comparison model-monitoring would run on a recurring schedule against fresh outcomes.
ml_gold.filter(F.col("target").isNotNull()).groupBy("risk_category").agg(
    F.count("*").alias("orders"),
    F.sum("target").alias("actual_negative_reviews"),
    F.round(F.avg("target") * 100, 2).alias("actual_negative_review_rate"),
    F.round(F.avg("negative_review_probability") * 100, 2).alias("avg_predicted_probability")
).orderBy(F.desc("actual_negative_review_rate")).show()

# COMMAND ----------

(
    ml_gold.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(f"{ML}.negative_review_predictions")
)

spark.sql(f"SELECT COUNT(*) AS orders FROM {ML}.negative_review_predictions").show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Business summary tables
# MAGIC
# MAGIC **Grain:** `state_review_risk` — one row per customer state. `payment_review_risk` — one row
# MAGIC per payment type.

# COMMAND ----------

state_risk_summary = spark.sql(f"""
SELECT
    customer_state,
    COUNT(*) AS total_orders,
    SUM(CASE WHEN risk_category = 'High Risk' THEN 1 ELSE 0 END) AS high_risk_orders,
    SUM(CASE WHEN risk_category = 'Medium Risk' THEN 1 ELSE 0 END) AS medium_risk_orders,
    SUM(CASE WHEN risk_category = 'Low Risk' THEN 1 ELSE 0 END) AS low_risk_orders,
    ROUND(AVG(negative_review_probability) * 100, 2) AS avg_negative_review_probability,
    ROUND(AVG(target) * 100, 2) AS actual_negative_review_rate
FROM {ML}.negative_review_predictions
GROUP BY customer_state
""")

(
    state_risk_summary.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(f"{ML}.state_review_risk")
)

# COMMAND ----------

payment_risk_summary = spark.sql(f"""
SELECT
    primary_payment_type,
    COUNT(*) AS total_orders,
    ROUND(AVG(negative_review_probability) * 100, 2) AS avg_negative_review_probability,
    ROUND(AVG(target) * 100, 2) AS actual_negative_review_rate,
    SUM(CASE WHEN risk_category = 'High Risk' THEN 1 ELSE 0 END) AS high_risk_orders
FROM {ML}.negative_review_predictions
GROUP BY primary_payment_type
""")

(
    payment_risk_summary.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(f"{ML}.payment_review_risk")
)

spark.sql(f"SHOW TABLES IN {ML}").show(truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Consumption view
# MAGIC
# MAGIC A single view for BI/Genie that exposes only the columns a business consumer needs, with
# MAGIC the risk thresholds matching section 2 exactly — there is only one definition of "High Risk"
# MAGIC anywhere in this project.

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE VIEW {ML}.vw_negative_review_risk AS

SELECT
    order_id,
    customer_state,
    primary_payment_type,
    order_purchase_timestamp,
    total_payment_value,
    total_product_value,
    total_freight_value,
    item_count,
    unique_product_count,
    unique_seller_count,
    freight_ratio,
    average_item_value,
    negative_review_probability,
    risk_category,
    predicted_negative_review

FROM {ML}.negative_review_predictions
""")

spark.sql(f"SELECT * FROM {ML}.vw_negative_review_risk LIMIT 10").show(truncate=False)

spark.sql(f"""
SELECT
    risk_category,
    COUNT(*) AS orders,
    ROUND(AVG(negative_review_probability) * 100, 2) AS avg_probability
FROM {ML}.vw_negative_review_risk
GROUP BY risk_category
ORDER BY avg_probability DESC
""").show()
