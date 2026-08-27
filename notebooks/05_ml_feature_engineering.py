# Databricks notebook source
# MAGIC %md
# MAGIC # 05 — ML Feature Engineering
# MAGIC
# MAGIC **Business question:** can Olist predict, from information known at order time, whether an
# MAGIC order is likely to receive a negative review (`review_score` ≤ 2)?
# MAGIC
# MAGIC **Target:** `target` = 1 if the order's reviews include at least one score ≤ 2, else 0.
# MAGIC Orders with no review yet are excluded from the *labeled* training population (they simply
# MAGIC have no outcome to learn from) but are kept in the base feature table so a future batch-
# MAGIC scoring run can score them.
# MAGIC
# MAGIC **A note on leakage:** every feature below is available at the time the order is *placed*
# MAGIC (payment, item, and customer-state information) — nothing here is derived from the actual
# MAGIC delivery outcome or the review itself. This is deliberate: a model meant to flag risk early
# MAGIC enough to intervene must not be trained on information that only exists after the fact.
# MAGIC
# MAGIC Source: `workspace.olist_lakeflow_silver.orders_enriched` → Target: `workspace.olist_lakeflow_ml`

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
ML = f"{CATALOG}.olist_lakeflow_ml"

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {ML}")

orders = spark.table(f"{SILVER}.orders_enriched")

print("Orders loaded:", orders.count())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Select base features and engineer new ones

# COMMAND ----------

ml_features = orders.select(
    "order_id",
    "customer_unique_id",
    "customer_state",
    "order_status",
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
    "has_negative_review"
)

# COMMAND ----------

ml_features = (
    ml_features

    .withColumn("order_year", F.year("order_purchase_timestamp"))
    .withColumn("order_month", F.month("order_purchase_timestamp"))
    .withColumn("order_day_of_week", F.dayofweek("order_purchase_timestamp"))
    .withColumn("order_hour", F.hour("order_purchase_timestamp"))
    .withColumn(
        "is_weekend",
        F.when(F.dayofweek("order_purchase_timestamp").isin(1, 7), 1).otherwise(0)
    )
)

# COMMAND ----------

ml_features = (
    ml_features

    .withColumn(
        "freight_ratio",
        F.when(
            F.col("total_product_value") > 0,
            F.col("total_freight_value") / F.col("total_product_value")
        ).otherwise(0)
    )

    .withColumn(
        "items_per_seller",
        F.when(
            F.col("unique_seller_count") > 0,
            F.col("item_count") / F.col("unique_seller_count")
        ).otherwise(0)
    )

    .withColumn(
        "items_per_product",
        F.when(
            F.col("unique_product_count") > 0,
            F.col("item_count") / F.col("unique_product_count")
        ).otherwise(0)
    )

    .withColumn(
        "average_item_value",
        F.when(
            F.col("item_count") > 0,
            F.col("total_product_value") / F.col("item_count")
        ).otherwise(0)
    )
)

# COMMAND ----------

ml_features = (
    ml_features
    .withColumn("target", F.col("has_negative_review"))
    .drop("has_negative_review")
    .drop("customer_unique_id", "order_status")
)

ml_features.groupBy("target").count().orderBy("target").show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Separate labeled orders from unlabeled orders
# MAGIC
# MAGIC Orders with no review yet (`target IS NULL`) have no outcome to learn from and are excluded
# MAGIC from the labeled population used for EDA, training and evaluation.

# COMMAND ----------

ml_features_labeled = ml_features.filter(F.col("target").isNotNull())

print("Labeled orders:", ml_features_labeled.count())
print("Unlabeled orders:", ml_features.filter(F.col("target").isNull()).count())

ml_features_labeled.groupBy("target").count().orderBy("target").show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Missingness indicators
# MAGIC
# MAGIC A meaningful share of orders have no matching item or payment summary (the join in
# MAGIC `orders_enriched` is a left join). Rather than silently imputing these away, flag them —
# MAGIC missingness itself may be predictive.

# COMMAND ----------

for column in ml_features_labeled.columns:
    missing = ml_features_labeled.filter(F.col(column).isNull()).count()
    if missing > 0:
        print(f"{column}: {missing} missing")

# COMMAND ----------

ml_features_labeled = (
    ml_features_labeled

    .withColumn(
        "missing_item_data",
        F.when(F.col("item_count").isNull(), 1).otherwise(0)
    )
    .withColumn(
        "missing_payment_data",
        F.when(F.col("payment_count").isNull(), 1).otherwise(0)
    )
    .withColumn(
        "primary_payment_type",
        F.coalesce(F.col("primary_payment_type"), F.lit("Unknown"))
    )
)

ml_features_labeled.groupBy("missing_item_data", "missing_payment_data") \
    .count().orderBy("missing_item_data", "missing_payment_data").show()

for flag in ["missing_item_data", "missing_payment_data"]:
    ml_features_labeled.groupBy(flag).agg(
        F.count("*").alias("orders"),
        F.sum("target").alias("negative_reviews"),
        F.avg("target").alias("negative_review_rate")
    ).show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Time-window sanity check
# MAGIC
# MAGIC This is exploratory only — it confirms the dataset spans a real, contiguous date range
# MAGIC and shows what a chronological split would look like. The train/test split actually used
# MAGIC for modeling (notebook `06_ml_training_evaluation`) is a random 80/20 split; a full
# MAGIC rolling-window temporal validation is called out as a documented follow-up in the project
# MAGIC README rather than implemented here.

# COMMAND ----------

ml_features_labeled.select(
    F.min("order_purchase_timestamp").alias("first_order"),
    F.max("order_purchase_timestamp").alias("last_order")
).show()

train_window = ml_features_labeled.filter(F.col("order_purchase_timestamp") < F.lit("2018-07-01"))
test_window = ml_features_labeled.filter(F.col("order_purchase_timestamp") >= F.lit("2018-07-01"))

print("Rows before 2018-07-01:", train_window.count())
print("Rows on/after 2018-07-01:", test_window.count())

print("Target distribution before 2018-07-01:")
train_window.groupBy("target").count().orderBy("target").show()

print("Target distribution on/after 2018-07-01:")
test_window.groupBy("target").count().orderBy("target").show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Exploratory data analysis on the labeled feature table

# COMMAND ----------

print("=" * 70)
print("ML DATASET OVERVIEW")
print("=" * 70)

print("Rows:", ml_features_labeled.count())
print("Columns:", len(ml_features_labeled.columns))
for i, c in enumerate(ml_features_labeled.columns, 1):
    print(f"{i:2}. {c}")

ml_features_labeled.printSchema()

# COMMAND ----------

print("=" * 70)
print("TARGET DISTRIBUTION")
print("=" * 70)

target_summary = (
    ml_features_labeled
    .groupBy("target")
    .count()
    .withColumn(
        "percentage",
        F.round(F.col("count") / ml_features_labeled.count() * 100, 2)
    )
    .orderBy("target")
)

target_summary.show()

# COMMAND ----------

numeric_features = [
    "total_payment_value",
    "total_product_value",
    "total_freight_value",
    "payment_count",
    "max_payment_installments",
    "item_count",
    "unique_product_count",
    "unique_seller_count",
    "order_year",
    "order_month",
    "order_day_of_week",
    "order_hour",
    "freight_ratio",
    "items_per_seller",
    "items_per_product",
    "average_item_value"
]

categorical_features = ["customer_state", "primary_payment_type"]

temporal_features = ["order_year", "order_month", "order_day_of_week", "order_hour", "is_weekend"]

ml_features_labeled.select(numeric_features).describe().show()

# COMMAND ----------

# MAGIC %md
# MAGIC #### Missingness and duplicate checks

# COMMAND ----------

missing_summary = ml_features_labeled.select([
    F.sum(F.when(F.col(c).isNull(), 1).otherwise(0)).alias(c)
    for c in ml_features_labeled.columns
])

missing_summary.show(truncate=False)

total_rows = ml_features_labeled.count()
unique_orders = ml_features_labeled.select("order_id").distinct().count()

print("Total rows:", total_rows)
print("Unique orders:", unique_orders)
print("Duplicate rows:", total_rows - unique_orders)

# COMMAND ----------

# MAGIC %md
# MAGIC #### Numerical features vs. target

# COMMAND ----------

print("=" * 90)
print("NUMERICAL FEATURES VS TARGET")
print("=" * 90)

for feature in numeric_features:
    print(f"\n{'=' * 60}")
    print(feature)
    print(f"{'=' * 60}")

    ml_features_labeled.groupBy("target").agg(
        F.count(feature).alias("n"),
        F.round(F.mean(feature), 3).alias("mean"),
        F.round(F.expr(f"percentile_approx({feature}, 0.5)"), 3).alias("median"),
        F.round(F.stddev(feature), 3).alias("std"),
        F.round(F.min(feature), 3).alias("min"),
        F.round(F.max(feature), 3).alias("max")
    ).orderBy("target").show()

# COMMAND ----------

# MAGIC %md
# MAGIC #### Correlation with target, and multicollinearity among features

# COMMAND ----------

correlations = [
    (feature, ml_features_labeled.stat.corr(feature, "target"))
    for feature in numeric_features
]

corr_df = spark.createDataFrame(correlations, ["feature", "target_correlation"])
corr_df = corr_df.withColumn("abs_correlation", F.abs(F.col("target_correlation")))

corr_df.orderBy(F.desc("abs_correlation")).show(30, truncate=False)

# COMMAND ----------

pairwise_corr = []

for i, feature1 in enumerate(numeric_features):
    for feature2 in numeric_features[i + 1:]:
        corr = ml_features_labeled.stat.corr(feature1, feature2)
        pairwise_corr.append((feature1, feature2, corr, abs(corr) if corr is not None else None))

pairwise_corr_df = spark.createDataFrame(
    pairwise_corr, ["feature_1", "feature_2", "correlation", "abs_correlation"]
)

pairwise_corr_df.orderBy(F.desc("abs_correlation")).show(30, truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC #### Outlier analysis (IQR method)

# COMMAND ----------

print("=" * 100)
print("OUTLIER ANALYSIS")
print("=" * 100)

for feature in numeric_features:

    stats = (
        ml_features_labeled
        .select(
            F.expr(f"percentile_approx({feature}, 0.25)").alias("q1"),
            F.expr(f"percentile_approx({feature}, 0.75)").alias("q3")
        )
        .collect()[0]
    )

    q1, q3 = stats["q1"], stats["q3"]
    if q1 is None or q3 is None:
        continue

    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr

    result = (
        ml_features_labeled
        .agg(
            F.count("*").alias("total"),
            F.sum(F.when(F.col(feature) < lower, 1).otherwise(0)).alias("lower_outliers"),
            F.sum(F.when(F.col(feature) > upper, 1).otherwise(0)).alias("upper_outliers")
        )
        .withColumn(
            "outlier_rate",
            (F.col("lower_outliers") + F.col("upper_outliers")) / F.col("total") * 100
        )
        .collect()[0]
    )

    print(f"\n{feature}: Q1={q1}, Q3={q3}, IQR={iqr}, bounds=({lower:.2f}, {upper:.2f}), "
          f"outlier_rate={result['outlier_rate']:.2f}%")

# COMMAND ----------

# MAGIC %md
# MAGIC #### Categorical features vs. target

# COMMAND ----------

print("=" * 90)
print("CATEGORICAL FEATURES VS TARGET")
print("=" * 90)

for feature in categorical_features:
    print(f"\n{'=' * 90}")
    print(f"{feature.upper()} VS NEGATIVE REVIEWS")
    print(f"{'=' * 90}")

    (
        ml_features_labeled
        .groupBy(feature)
        .agg(
            F.count("*").alias("orders"),
            F.sum("target").alias("negative_reviews"),
            F.round(F.avg("target") * 100, 2).alias("negative_review_rate")
        )
        .orderBy(F.desc("orders"))
        .show(50, truncate=False)
    )

    cardinality = ml_features_labeled.select(feature).distinct().count()
    print(f"Cardinality: {cardinality} unique values")

# COMMAND ----------

# MAGIC %md
# MAGIC #### Temporal features vs. target

# COMMAND ----------

print("=" * 80)
print("TEMPORAL FEATURES VS TARGET")
print("=" * 80)

for feature in temporal_features:
    print(f"\n{'=' * 80}")
    print(f"{feature.upper()} VS NEGATIVE REVIEW RATE")
    print(f"{'=' * 80}")

    (
        ml_features_labeled
        .groupBy(feature)
        .agg(
            F.count("*").alias("orders"),
            F.sum("target").alias("negative_reviews"),
            F.round(F.avg("target") * 100, 2).alias("negative_review_rate")
        )
        .orderBy(feature)
        .show(30, truncate=False)
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Build the final modeling table
# MAGIC
# MAGIC - `order_purchase_timestamp` is kept (alongside the derived temporal columns) purely so
# MAGIC   `06_ml_training_evaluation` can split train/test **chronologically** — it is explicitly
# MAGIC   excluded from the feature vector itself, the same way `order_id` is.
# MAGIC - `order_id` is kept off the feature vector but retained for joining predictions back to
# MAGIC   business context later — it's dropped only from the strict `X`/`y` split used for training.
# MAGIC - Rows with no item information (`missing_item_data == 1`) are dropped: these orders never
# MAGIC   had order-line data and can't be meaningfully compared to complete ones for this model.
# MAGIC - The one remaining categorical NULL (`primary_payment_type`) is filled with `"unknown"`.

# COMMAND ----------

df_model = ml_features_labeled.filter(F.col("target").isNotNull())

df_model = df_model.fillna({"primary_payment_type": "unknown"})

item_features = [
    "total_product_value",
    "total_freight_value",
    "item_count",
    "unique_product_count",
    "unique_seller_count"
]

df_model = df_model.dropna(subset=item_features)

print("Rows:", df_model.count())
df_model.groupBy("target").count().show()

# COMMAND ----------

model_df = df_model.select(
    "order_id",
    "order_purchase_timestamp",
    "customer_state",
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
    "target"
)

model_df.printSchema()
print("Rows:", model_df.count())
print("Columns:", len(model_df.columns))
model_df.groupBy("target").count().show()

missing_check = model_df.select([
    F.sum(F.col(c).isNull().cast("int")).alias(c) for c in model_df.columns
])
missing_check.show(truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Persist the feature table
# MAGIC
# MAGIC Written out so that model training (`06_ml_training_evaluation`) always starts from a
# MAGIC known, reproducible feature set instead of depending on notebook execution order.

# COMMAND ----------

(
    model_df
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(f"{ML}.model_features")
)

print("Feature table written:", f"{ML}.model_features")
spark.sql(f"SELECT COUNT(*) AS rows FROM {ML}.model_features").show()

# COMMAND ----------

# MAGIC %md
# MAGIC Also persist the full (unlabeled-included) feature table, so a future batch-scoring job can
# MAGIC generate predictions for orders that don't have a review yet, using the exact same feature
# MAGIC definitions used at training time.

# COMMAND ----------

(
    ml_features
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(f"{ML}.order_features_all")
)

print("Full feature table written:", f"{ML}.order_features_all")
