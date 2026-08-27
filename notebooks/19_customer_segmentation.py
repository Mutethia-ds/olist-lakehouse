# Databricks notebook source
# MAGIC %md
# MAGIC # 19 — Customer Segmentation & Cohort Retention
# MAGIC
# MAGIC **Gap being closed:** `gold_customer_rfm` (notebook 04) computes recency/frequency/monetary
# MAGIC values but never turns them into segments, and nothing in the project looks at retention over
# MAGIC time. This notebook adds K-Means segmentation on top of RFM and a cohort retention analysis.
# MAGIC
# MAGIC Source: `workspace.olist_lakeflow_gold.customer_rfm`, `orders_enriched` → Target:
# MAGIC `workspace.olist_lakeflow_gold.customer_segments`, `cohort_retention`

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

SILVER = f"{CATALOG}.olist_lakeflow_silver"
GOLD = f"{CATALOG}.olist_lakeflow_gold"

rfm = spark.table(f"{GOLD}.customer_rfm")

print("Customers:", rfm.count())
rfm.summary().show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. K-Means segmentation on RFM
# MAGIC
# MAGIC RFM values are on very different scales (days vs. order counts vs. currency), so they're
# MAGIC standardized before clustering — otherwise monetary value alone would dominate the distance
# MAGIC metric.

# COMMAND ----------

from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator

rfm_clean = rfm.filter(
    F.col("recency_days").isNotNull() & F.col("frequency").isNotNull() & F.col("monetary_value").isNotNull()
)

assembler = VectorAssembler(
    inputCols=["recency_days", "frequency", "monetary_value"],
    outputCol="rfm_features_raw"
)
scaler = StandardScaler(inputCol="rfm_features_raw", outputCol="rfm_features", withMean=True, withStd=True)

assembled = assembler.transform(rfm_clean)
scaler_model = scaler.fit(assembled)
scaled = scaler_model.transform(assembled)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Choose K via the elbow method + silhouette score

# COMMAND ----------

evaluator = ClusteringEvaluator(featuresCol="rfm_features", metricName="silhouette", distanceMeasure="squaredEuclidean")

k_results = []
for k in range(2, 9):
    kmeans_k = KMeans(featuresCol="rfm_features", predictionCol="cluster", k=k, seed=42)
    model_k = kmeans_k.fit(scaled)
    predictions_k = model_k.transform(scaled)
    silhouette = evaluator.evaluate(predictions_k)
    wssse = model_k.summary.trainingCost
    k_results.append((k, wssse, silhouette))
    print(f"k={k}: WSSSE={wssse:.0f}, silhouette={silhouette:.4f}")

# COMMAND ----------

import matplotlib.pyplot as plt

ks = [r[0] for r in k_results]
wssses = [r[1] for r in k_results]
silhouettes = [r[2] for r in k_results]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(ks, wssses, marker="o")
axes[0].set_title("Elbow Method (WSSSE)")
axes[0].set_xlabel("k")
axes[1].plot(ks, silhouettes, marker="o", color="darkorange")
axes[1].set_title("Silhouette Score")
axes[1].set_xlabel("k")
plt.tight_layout()
plt.show()

best_k = max(k_results, key=lambda r: r[2])[0]
print(f"\nSelected k={best_k} (highest silhouette score)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Fit the final model and label segments
# MAGIC
# MAGIC K-Means clusters are just numbers (0, 1, 2, ...) until someone names them. Names are assigned
# MAGIC by ranking each cluster's centroid on recency/frequency/monetary — not hard-coded per cluster
# MAGIC ID, since which numeric ID gets which behavior profile is arbitrary and can change on refit.

# COMMAND ----------

final_kmeans = KMeans(featuresCol="rfm_features", predictionCol="cluster", k=best_k, seed=42)
final_model = final_kmeans.fit(scaled)
clustered = final_model.transform(scaled)

cluster_profiles = clustered.groupBy("cluster").agg(
    F.count("*").alias("customers"),
    F.round(F.avg("recency_days"), 1).alias("avg_recency_days"),
    F.round(F.avg("frequency"), 2).alias("avg_frequency"),
    F.round(F.avg("monetary_value"), 2).alias("avg_monetary_value")
).orderBy("cluster")

cluster_profiles.show(truncate=False)

# COMMAND ----------

profiles_pdf = cluster_profiles.toPandas()

# Rank each dimension so labeling is relative to this run's actual clusters, not fixed thresholds
profiles_pdf["recency_rank"] = profiles_pdf["avg_recency_days"].rank()       # lower recency_days = more recent = better
profiles_pdf["frequency_rank"] = profiles_pdf["avg_frequency"].rank(ascending=False)
profiles_pdf["monetary_rank"] = profiles_pdf["avg_monetary_value"].rank(ascending=False)
profiles_pdf["composite_score"] = (
    profiles_pdf["recency_rank"] + profiles_pdf["frequency_rank"] + profiles_pdf["monetary_rank"]
)
profiles_pdf = profiles_pdf.sort_values("composite_score")

segment_names = ["Champions", "Loyal Customers", "Potential Loyalists", "At Risk", "Lost", "New Customers"]
profiles_pdf["segment_name"] = (segment_names + ["Segment " + str(i) for i in range(10)])[:len(profiles_pdf)]

print(profiles_pdf[["cluster", "avg_recency_days", "avg_frequency", "avg_monetary_value", "segment_name"]])

cluster_to_name = dict(zip(profiles_pdf["cluster"], profiles_pdf["segment_name"]))

# COMMAND ----------

label_map_df = spark.createDataFrame(
    [(int(c), name) for c, name in cluster_to_name.items()], ["cluster", "segment_name"]
)

customer_segments = (
    clustered
    .join(label_map_df, on="cluster")
    .select("customer_unique_id", "recency_days", "frequency", "monetary_value", "cluster", "segment_name")
)

customer_segments.groupBy("segment_name").agg(
    F.count("*").alias("customers"),
    F.round(F.sum("monetary_value"), 2).alias("total_revenue")
).orderBy(F.desc("total_revenue")).show(truncate=False)

(
    customer_segments.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(f"{GOLD}.customer_segments")
)

print(f"Written: {GOLD}.customer_segments")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Cohort retention
# MAGIC
# MAGIC Group customers by the calendar month of their *first* order (their cohort), then track what
# MAGIC fraction of each cohort placed another order in each subsequent month. This is the standard
# MAGIC e-commerce retention view — and a fundamentally different question than RFM, which only looks
# MAGIC at a customer's current state, not their trajectory.

# COMMAND ----------

customer_orders = spark.sql(f"""
    SELECT
        customer_unique_id,
        order_id,
        DATE_TRUNC('MONTH', order_purchase_timestamp) AS order_month
    FROM {SILVER}.orders_enriched
    WHERE customer_unique_id IS NOT NULL
""")

first_order_month = customer_orders.groupBy("customer_unique_id").agg(
    F.min("order_month").alias("cohort_month")
)

cohort_activity = (
    customer_orders
    .join(first_order_month, on="customer_unique_id")
    .withColumn(
        "months_since_first_order",
        F.months_between("order_month", "cohort_month").cast("int")
    )
)

cohort_sizes = first_order_month.groupBy("cohort_month").agg(F.countDistinct("customer_unique_id").alias("cohort_size"))

cohort_retention_raw = (
    cohort_activity
    .groupBy("cohort_month", "months_since_first_order")
    .agg(F.countDistinct("customer_unique_id").alias("active_customers"))
)

cohort_retention = (
    cohort_retention_raw
    .join(cohort_sizes, on="cohort_month")
    .withColumn("retention_pct", F.round(F.col("active_customers") / F.col("cohort_size") * 100, 1))
    .orderBy("cohort_month", "months_since_first_order")
)

cohort_retention.show(30, truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Retention matrix (the standard cohort heatmap shape)

# COMMAND ----------

cohort_pdf = cohort_retention.filter(F.col("months_since_first_order") <= 6).toPandas()

retention_matrix = cohort_pdf.pivot(
    index="cohort_month", columns="months_since_first_order", values="retention_pct"
)

print("Retention % by cohort (rows) and months since first order (columns):")
print(retention_matrix.round(1).to_string())

# COMMAND ----------

import matplotlib.pyplot as plt
import numpy as np

fig, ax = plt.subplots(figsize=(10, 8))
im = ax.imshow(retention_matrix.values, cmap="YlGnBu", aspect="auto")
ax.set_xticks(range(len(retention_matrix.columns)))
ax.set_xticklabels(retention_matrix.columns)
ax.set_yticks(range(len(retention_matrix.index)))
ax.set_yticklabels([str(d)[:7] for d in retention_matrix.index])
ax.set_xlabel("Months Since First Order")
ax.set_ylabel("Cohort")
ax.set_title("Cohort Retention Heatmap (%)")
plt.colorbar(im, label="Retention %")
plt.tight_layout()
plt.show()

# COMMAND ----------

(
    cohort_retention.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(f"{GOLD}.cohort_retention")
)

print(f"Written: {GOLD}.cohort_retention")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Headline finding

# COMMAND ----------

month_1_retention = cohort_retention.filter(F.col("months_since_first_order") == 1).agg(
    F.avg("retention_pct")
).collect()[0][0]

print(f"Average month-1 retention across all cohorts: {month_1_retention:.1f}%")
print(
    "Olist's marketplace structure (many one-time-feeling purchases across unrelated product "
    "categories) tends to produce low repeat-purchase rates compared to a single-category "
    "retailer — this number is a baseline to track changes against, not a number to judge in "
    "isolation without a comparable benchmark."
)
