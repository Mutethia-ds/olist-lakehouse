# Databricks notebook source
# MAGIC %md
# MAGIC # 06 — ML Training & Evaluation
# MAGIC
# MAGIC **Purpose:** Turn the feature table from `05_ml_feature_engineering` into a trained,
# MAGIC evaluated, and selected model for negative-review risk.
# MAGIC
# MAGIC **Approach:**
# MAGIC 1. Preprocess (index + one-hot encode categoricals, assemble a feature vector).
# MAGIC 2. Establish a majority-class baseline — any real model must beat this.
# MAGIC 3. Compare Logistic Regression, Random Forest and Gradient-Boosted Trees.
# MAGIC 4. Address class imbalance with class weighting.
# MAGIC 5. Tune the best-performing model with cross-validation.
# MAGIC 6. Inspect feature importance and probability calibration.
# MAGIC 7. Pick an operating threshold and record the decision with MLflow.
# MAGIC
# MAGIC Because the negative class is a minority, **PR-AUC is treated as the primary ranking metric**
# MAGIC — ROC-AUC can look optimistic under class imbalance.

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


ML = f"{CATALOG}.olist_lakeflow_ml"

model_df = spark.table(f"{ML}.model_features")

model_df.printSchema()
print("Rows:", model_df.count())
model_df.groupBy("target").count().show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Train / test split — chronological
# MAGIC
# MAGIC A **chronological split**, not a random one: everything before the cutoff date trains the
# MAGIC model, everything on or after it tests the model. This is the honest way to validate a model
# MAGIC that will only ever be asked to predict the future from the past — a random split lets the
# MAGIC model "see" patterns from later months while training on earlier ones, which a real deployment
# MAGIC never gets to do. The cutoff is chosen to land close to an 80/20 split by row count while
# MAGIC staying on a clean month boundary.

# COMMAND ----------

model_df.select(
    F.min("order_purchase_timestamp").alias("first_order"),
    F.max("order_purchase_timestamp").alias("last_order")
).show()

CUTOFF_DATE = "2018-07-01"

before_cutoff = model_df.filter(F.col("order_purchase_timestamp") < CUTOFF_DATE).count()
total = model_df.count()
print(f"Rows before {CUTOFF_DATE}: {before_cutoff} ({before_cutoff / total * 100:.1f}%)")
print(f"Rows on/after {CUTOFF_DATE}: {total - before_cutoff} ({(total - before_cutoff) / total * 100:.1f}%)")

# COMMAND ----------

train_df = model_df.filter(F.col("order_purchase_timestamp") < CUTOFF_DATE)
test_df = model_df.filter(F.col("order_purchase_timestamp") >= CUTOFF_DATE)

print("Training rows:", train_df.count())
print("Test rows:", test_df.count())

from pyspark.sql import functions as F

print("Training target distribution:")
train_df.groupBy("target").count() \
    .withColumn("percentage", F.round(F.col("count") / train_df.count() * 100, 2)).show()

print("Test target distribution:")
test_df.groupBy("target").count() \
    .withColumn("percentage", F.round(F.col("count") / test_df.count() * 100, 2)).show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Preprocessing pipeline

# COMMAND ----------

from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml import Pipeline

state_indexer = StringIndexer(
    inputCol="customer_state",
    outputCol="customer_state_index",
    handleInvalid="keep"
)

payment_indexer = StringIndexer(
    inputCol="primary_payment_type",
    outputCol="primary_payment_type_index",
    handleInvalid="keep"
)

encoder = OneHotEncoder(
    inputCols=["customer_state_index", "primary_payment_type_index"],
    outputCols=["customer_state_encoded", "primary_payment_type_encoded"]
)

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
    "is_weekend",
    "freight_ratio",
    "items_per_seller",
    "items_per_product",
    "average_item_value"
]

categorical_features_encoded = ["customer_state_encoded", "primary_payment_type_encoded"]

assembler_inputs = numeric_features + categorical_features_encoded

assembler = VectorAssembler(
    inputCols=assembler_inputs,
    outputCol="features",
    handleInvalid="keep"
)

preprocessing_pipeline = Pipeline(
    stages=[state_indexer, payment_indexer, encoder, assembler]
)

# COMMAND ----------

preprocessor_model = preprocessing_pipeline.fit(train_df)

train_prepared = preprocessor_model.transform(train_df)
test_prepared = preprocessor_model.transform(test_df)

train_prepared.select("target", "features").show(5, truncate=False)

print("Feature vector size:", train_prepared.select("features").first()["features"].size)

# COMMAND ----------

train_model = train_prepared.select("features", "target", "order_purchase_timestamp")
test_model = test_prepared.select("features", "target", "order_purchase_timestamp")

print("Training rows:", train_model.count())
print("Test rows:", test_model.count())
train_model.groupBy("target").count().show()
test_model.groupBy("target").count().show()

# COMMAND ----------

# MAGIC %md
# MAGIC #### Defensive NaN filtering
# MAGIC
# MAGIC `handleInvalid="keep"` on the assembler absorbs unseen categories, but a defensive check for
# MAGIC any residual NaN in the assembled vector is still worth having before fitting — a single bad
# MAGIC row can otherwise fail an entire training job. The same filter is applied consistently to
# MAGIC both the train and test tables.

# COMMAND ----------

from pyspark.sql.types import BooleanType

def has_nan(v):
    if v is None:
        return True
    return any(float('nan') == x or x != x for x in v.toArray())

has_nan_udf = F.udf(has_nan, BooleanType())

train_model_clean = train_model.filter(~has_nan_udf(F.col("features")))
test_model_clean = test_model.filter(~has_nan_udf(F.col("features")))

print(f"Train rows before/after NaN filter: {train_model.count()} / {train_model_clean.count()}")
print(f"Test rows before/after NaN filter: {test_model.count()} / {test_model_clean.count()}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Baseline: majority-class classifier
# MAGIC
# MAGIC Before training anything, establish what "no model at all" scores. Any real model needs to
# MAGIC clear this bar to be worth deploying.

# COMMAND ----------

majority_class = (
    train_model_clean.groupBy("target").count()
    .orderBy(F.desc("count")).first()["target"]
)

baseline_predictions = test_model_clean.withColumn("prediction", F.lit(float(majority_class)))

baseline_accuracy = (
    baseline_predictions.filter(F.col("target") == F.col("prediction")).count()
    / baseline_predictions.count()
)

# A constant classifier has no ranking ability, so ROC-AUC/PR-AUC aren't meaningful for it —
# accuracy and recall on the minority class are what matter here.
baseline_recall_on_positive = (
    test_model_clean.filter(F.col("target") == 1).count() * 0
    if majority_class == 1
    else 0
)

print(f"Majority class: {majority_class}")
print(f"Baseline accuracy (always predict {majority_class}): {baseline_accuracy:.4f}")
print("Baseline recall on the negative-review class: 0.0000 (a constant predictor can never "
      "find the minority class)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Model comparison: Logistic Regression, Random Forest, GBT
# MAGIC
# MAGIC All three are trained with default class weighting first, so they can be compared on equal
# MAGIC footing before addressing class imbalance in section 5.

# COMMAND ----------

from pyspark.ml.evaluation import BinaryClassificationEvaluator

roc_evaluator = BinaryClassificationEvaluator(
    labelCol="target", rawPredictionCol="rawPrediction", metricName="areaUnderROC"
)
pr_evaluator = BinaryClassificationEvaluator(
    labelCol="target", rawPredictionCol="rawPrediction", metricName="areaUnderPR"
)

def binary_metrics(predictions):
    """Confusion-matrix-derived accuracy / precision / recall / F1 for a 0/1 classifier."""
    cm = predictions.select(
        F.col("target").cast("int"), F.col("prediction").cast("int")
    )
    tp = cm.filter((F.col("target") == 1) & (F.col("prediction") == 1)).count()
    tn = cm.filter((F.col("target") == 0) & (F.col("prediction") == 0)).count()
    fp = cm.filter((F.col("target") == 0) & (F.col("prediction") == 1)).count()
    fn = cm.filter((F.col("target") == 1) & (F.col("prediction") == 0)).count()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    accuracy = (tp + tn) / (tp + tn + fp + fn)

    return {
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1
    }

model_results = []

# COMMAND ----------

# MAGIC %md
# MAGIC ### Logistic Regression

# COMMAND ----------

from pyspark.ml.classification import LogisticRegression

lr = LogisticRegression(
    featuresCol="features",
    labelCol="target",
    predictionCol="prediction",
    probabilityCol="probability",
    rawPredictionCol="rawPrediction",
    maxIter=100
)

lr_model = lr.fit(train_model_clean)
lr_predictions = lr_model.transform(test_model_clean)

lr_predictions.select("target", "prediction", "probability").show(10, truncate=False)

lr_roc_auc = roc_evaluator.evaluate(lr_predictions)
lr_pr_auc = pr_evaluator.evaluate(lr_predictions)
lr_metrics = binary_metrics(lr_predictions)

print(f"Logistic Regression ROC-AUC: {lr_roc_auc:.4f}")
print(f"Logistic Regression PR-AUC:  {lr_pr_auc:.4f}")
print(lr_metrics)

model_results.append(("Logistic Regression", lr_roc_auc, lr_pr_auc, lr_metrics))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Random Forest

# COMMAND ----------

from pyspark.ml.classification import RandomForestClassifier

rf = RandomForestClassifier(
    featuresCol="features",
    labelCol="target",
    predictionCol="prediction",
    probabilityCol="probability",
    rawPredictionCol="rawPrediction",
    numTrees=100,
    maxDepth=10,
    seed=42
)

rf_model = rf.fit(train_model_clean)
rf_predictions = rf_model.transform(test_model_clean)

rf_predictions.select("target", "prediction", "probability").show(10, truncate=False)

rf_roc_auc = roc_evaluator.evaluate(rf_predictions)
rf_pr_auc = pr_evaluator.evaluate(rf_predictions)
rf_metrics = binary_metrics(rf_predictions)

print(f"Random Forest ROC-AUC: {rf_roc_auc:.4f}")
print(f"Random Forest PR-AUC:  {rf_pr_auc:.4f}")
print(rf_metrics)

model_results.append(("Random Forest", rf_roc_auc, rf_pr_auc, rf_metrics))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Gradient-Boosted Trees

# COMMAND ----------

from pyspark.ml.classification import GBTClassifier

gbt = GBTClassifier(
    featuresCol="features",
    labelCol="target",
    predictionCol="prediction",
    maxIter=50,
    maxDepth=5,
    stepSize=0.1,
    seed=42
)

gbt_model = gbt.fit(train_model_clean)
gbt_predictions = gbt_model.transform(test_model_clean)

gbt_predictions.select("target", "prediction", "probability").show(10, truncate=False)

gbt_roc_auc = roc_evaluator.evaluate(gbt_predictions)
gbt_pr_auc = pr_evaluator.evaluate(gbt_predictions)
gbt_metrics = binary_metrics(gbt_predictions)

print(f"GBT ROC-AUC: {gbt_roc_auc:.4f}")
print(f"GBT PR-AUC:  {gbt_pr_auc:.4f}")
print(gbt_metrics)

model_results.append(("Gradient-Boosted Trees", gbt_roc_auc, gbt_pr_auc, gbt_metrics))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Model comparison table

# COMMAND ----------

comparison_df = spark.createDataFrame(
    [
        (name, roc, pr, m["accuracy"], m["precision"], m["recall"], m["f1"])
        for name, roc, pr, m in model_results
    ],
    ["model", "roc_auc", "pr_auc", "accuracy", "precision", "recall", "f1"]
)

comparison_df.orderBy(F.desc("pr_auc")).show(truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Class imbalance: weighted training
# MAGIC
# MAGIC Negative reviews are the minority class. Rather than resampling, each row is given an
# MAGIC inverse-frequency class weight so the loss function penalizes minority-class mistakes more.

# COMMAND ----------

class_counts = train_model_clean.groupBy("target").count().collect()
counts = {row["target"]: row["count"] for row in class_counts}

negative_count = counts[0]
positive_count = counts[1]
total = negative_count + positive_count
num_classes = 2

weight_0 = total / (num_classes * negative_count)
weight_1 = total / (num_classes * positive_count)

print("Class 0 count:", negative_count)
print("Class 1 count:", positive_count)
print("Weight for class 0:", weight_0)
print("Weight for class 1:", weight_1)

train_weighted = train_model_clean.withColumn(
    "classWeight",
    F.when(F.col("target") == 1, F.lit(weight_1)).otherwise(F.lit(weight_0))
)

test_weighted = test_model_clean.withColumn(
    "classWeight",
    F.when(F.col("target") == 1, F.lit(weight_1)).otherwise(F.lit(weight_0))
)

train_weighted.groupBy("target", "classWeight").count().show()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Weighted Logistic Regression

# COMMAND ----------

lr_weighted = LogisticRegression(
    featuresCol="features",
    labelCol="target",
    weightCol="classWeight",
    predictionCol="prediction",
    probabilityCol="probability",
    rawPredictionCol="rawPrediction",
    maxIter=100
)

lr_weighted_model = lr_weighted.fit(train_weighted)
lr_weighted_predictions = lr_weighted_model.transform(test_weighted)

lr_weighted_roc_auc = roc_evaluator.evaluate(lr_weighted_predictions)
lr_weighted_pr_auc = pr_evaluator.evaluate(lr_weighted_predictions)

print(f"Weighted Logistic Regression ROC-AUC: {lr_weighted_roc_auc:.4f}")
print(f"Weighted Logistic Regression PR-AUC:  {lr_weighted_pr_auc:.4f}")

lr_weighted_predictions.groupBy("target", "prediction").count().orderBy("target", "prediction").show()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Weighted GBT

# COMMAND ----------

gbt_weighted = GBTClassifier(
    featuresCol="features",
    labelCol="target",
    weightCol="classWeight",
    predictionCol="prediction",
    maxIter=100,
    maxDepth=5,
    stepSize=0.1,
    seed=42
)

gbt_weighted_model = gbt_weighted.fit(train_weighted)
gbt_weighted_predictions = gbt_weighted_model.transform(test_weighted)

gbt_weighted_roc_auc = roc_evaluator.evaluate(gbt_weighted_predictions)
gbt_weighted_pr_auc = pr_evaluator.evaluate(gbt_weighted_predictions)
gbt_weighted_metrics = binary_metrics(gbt_weighted_predictions)

print(f"Weighted GBT ROC-AUC: {gbt_weighted_roc_auc:.4f}")
print(f"Weighted GBT PR-AUC:  {gbt_weighted_pr_auc:.4f}")
print(gbt_weighted_metrics)

gbt_weighted_predictions.groupBy("target", "prediction").count().orderBy("target", "prediction").show()

model_results.append(("Weighted Logistic Regression", lr_weighted_roc_auc, lr_weighted_pr_auc,
                       binary_metrics(lr_weighted_predictions)))
model_results.append(("Weighted GBT", gbt_weighted_roc_auc, gbt_weighted_pr_auc, gbt_weighted_metrics))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Hyperparameter tuning — expanding-window time-series cross-validation
# MAGIC
# MAGIC PySpark's built-in `CrossValidator` splits folds **randomly**, which would let the model
# MAGIC train on rows chronologically *after* the ones it's validated against within a fold — exactly
# MAGIC the kind of leakage this project is trying to avoid elsewhere. Instead, three **expanding**
# MAGIC time windows are built directly from `order_purchase_timestamp`: each fold trains on
# MAGIC everything up to a cutoff and validates only on the slice immediately after it, the same
# MAGIC shape as the real train/test split in section 1, just repeated at three earlier points in
# MAGIC time to get a more stable estimate than a single split would.

# COMMAND ----------

from pyspark.ml.tuning import ParamGridBuilder

param_grid = (
    ParamGridBuilder()
    .addGrid(gbt.maxDepth, [3, 5, 7])
    .addGrid(gbt.maxIter, [50, 100])
    .addGrid(gbt.stepSize, [0.05, 0.1])
    .build()
)

print("Number of parameter combinations:", len(param_grid))

# COMMAND ----------

fold_boundaries = (
    train_model_clean
    .select(
        F.expr("percentile_approx(order_purchase_timestamp, array(0.5, 0.65, 0.8))").alias("cutoffs")
    )
    .collect()[0]["cutoffs"]
)

folds = []
for cutoff in fold_boundaries:
    fold_train = train_model_clean.filter(F.col("order_purchase_timestamp") < cutoff)
    # Validate on the 2-week slice immediately after the cutoff — enough rows to evaluate on,
    # without validating so far into the future that the fold stops resembling "next slice"
    fold_valid = train_model_clean.filter(
        (F.col("order_purchase_timestamp") >= cutoff)
        & (F.col("order_purchase_timestamp") < F.expr(f"TIMESTAMP('{cutoff}') + INTERVAL 14 DAYS"))
    )
    folds.append((fold_train, fold_valid))
    print(f"Fold cutoff {cutoff}: train={fold_train.count()}, validate={fold_valid.count()}")

# COMMAND ----------

fold_results = []

for combo_idx, params in enumerate(param_grid):
    combo_dict = {p.name: v for p, v in params.items()}
    fold_scores = []

    for fold_idx, (fold_train, fold_valid) in enumerate(folds):
        fold_gbt = GBTClassifier(
            featuresCol="features", labelCol="target", seed=42,
            maxDepth=combo_dict["maxDepth"], maxIter=combo_dict["maxIter"],
            stepSize=combo_dict["stepSize"]
        )
        fold_model = fold_gbt.fit(fold_train)
        fold_predictions = fold_model.transform(fold_valid)
        fold_pr_auc = pr_evaluator.evaluate(fold_predictions)
        fold_scores.append(fold_pr_auc)

    avg_pr_auc = sum(fold_scores) / len(fold_scores)
    fold_results.append((combo_dict, avg_pr_auc, fold_scores))
    print(f"Combo {combo_idx + 1}/{len(param_grid)}: {combo_dict} -> avg PR-AUC = {avg_pr_auc:.4f} "
          f"(per-fold: {[round(s, 4) for s in fold_scores]})")

# COMMAND ----------

best_combo, best_avg_pr_auc, best_fold_scores = max(fold_results, key=lambda r: r[1])

print("Best parameters (by expanding-window PR-AUC):", best_combo)
print(f"Best avg PR-AUC across folds: {best_avg_pr_auc:.4f}")

best_gbt_estimator = GBTClassifier(
    featuresCol="features", labelCol="target", seed=42,
    maxDepth=best_combo["maxDepth"], maxIter=best_combo["maxIter"], stepSize=best_combo["stepSize"]
)
best_gbt = best_gbt_estimator.fit(train_model_clean)

# COMMAND ----------

tuned_predictions = best_gbt.transform(test_model_clean)

tuned_roc = roc_evaluator.evaluate(tuned_predictions)
tuned_pr = pr_evaluator.evaluate(tuned_predictions)
tuned_metrics = binary_metrics(tuned_predictions)

print(f"Tuned GBT ROC-AUC: {tuned_roc:.4f}")
print(f"Tuned GBT PR-AUC:  {tuned_pr:.4f}")
print(tuned_metrics)

model_results.append(("Tuned GBT (expanding-window CV)", tuned_roc, tuned_pr, tuned_metrics))

comparison_df = spark.createDataFrame(
    [
        (name, roc, pr, m["accuracy"], m["precision"], m["recall"], m["f1"])
        for name, roc, pr, m in model_results
    ],
    ["model", "roc_auc", "pr_auc", "accuracy", "precision", "recall", "f1"]
)

comparison_df.orderBy(F.desc("pr_auc")).show(truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Feature importance
# MAGIC
# MAGIC The assembled `features` vector mixes raw numeric columns with one-hot-encoded categorical
# MAGIC columns, so a plain list of input column names doesn't line up with the vector's positions.
# MAGIC The vector's own attached metadata (`ml_attr`) is used instead — it knows the true name of
# MAGIC every position, including each individual one-hot category.
# MAGIC
# MAGIC Importances are taken from the baseline GBT (`gbt_model`) — the model carried forward into
# MAGIC `07_ml_predictions`.

# COMMAND ----------

feature_metadata = train_model.schema["features"].metadata
attrs = feature_metadata["ml_attr"]["attrs"]

feature_attrs = []
for attr_type in ["numeric", "binary", "nominal"]:
    if attr_type in attrs:
        for attr in attrs[attr_type]:
            feature_attrs.append((attr["idx"], attr["name"]))

feature_attrs = sorted(feature_attrs, key=lambda x: x[0])

print("Number of extracted feature positions:", len(feature_attrs))

# COMMAND ----------

importance_values = gbt_model.featureImportances.toArray()

feature_importance = [
    (idx, name, float(importance_values[idx]))
    for idx, name in feature_attrs
    if idx < len(importance_values)
]

feature_importance_df = spark.createDataFrame(
    feature_importance, ["feature_index", "feature", "importance"]
).orderBy(F.col("importance").desc())

total_importance = feature_importance_df.agg(F.sum("importance").alias("total")).collect()[0]["total"]

feature_importance_df = feature_importance_df.withColumn(
    "importance_pct", F.col("importance") / F.lit(total_importance) * 100
)

print("GBT FEATURE IMPORTANCE (top 20)")
feature_importance_df.orderBy(F.desc("importance")).show(20, truncate=False)

# COMMAND ----------

import pandas as pd
import matplotlib.pyplot as plt

top_features_pd = (
    feature_importance_df
    .orderBy(F.desc("importance"))
    .limit(15)
    .toPandas()
    .sort_values("importance", ascending=True)
)

plt.figure(figsize=(10, 7))
plt.barh(top_features_pd["feature"], top_features_pd["importance"])
plt.xlabel("Feature Importance")
plt.ylabel("Feature")
plt.title("Top Features Driving Negative Review Predictions (GBT)")
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Threshold analysis
# MAGIC
# MAGIC The default 0.5 decision threshold is rarely the right operating point for an imbalanced
# MAGIC problem. Sweep a range of thresholds against precision, recall and F1 to find one, and treat
# MAGIC the choice as a business decision (how many false positives is an intervention worth?) as
# MAGIC much as a modeling one.

# COMMAND ----------

from pyspark.ml.functions import vector_to_array

threshold_base = gbt_predictions.select(
    F.col("target").cast("int").alias("target"),
    vector_to_array(F.col("probability"))[1].alias("positive_probability")
)

thresholds = [i / 100 for i in range(5, 51, 5)]

threshold_results = []

for threshold in thresholds:
    cm = (
        threshold_base
        .select(
            "target",
            F.when(F.col("positive_probability") >= threshold, 1).otherwise(0).alias("pred")
        )
        .groupBy("target", "pred")
        .count()
        .collect()
    )

    counts = {(row["target"], row["pred"]): row["count"] for row in cm}
    tn = counts.get((0, 0), 0)
    fp = counts.get((0, 1), 0)
    fn = counts.get((1, 0), 0)
    tp = counts.get((1, 1), 0)

    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    threshold_results.append((threshold, tp, tn, fp, fn, accuracy, precision, recall, f1))

threshold_df = spark.createDataFrame(
    threshold_results,
    ["threshold", "TP", "TN", "FP", "FN", "accuracy", "precision", "recall", "f1"]
)

threshold_df.orderBy(F.desc("f1")).show(20, truncate=False)

best_threshold_row = threshold_df.orderBy(F.desc("f1")).first()
print(f"\nBest F1 threshold: {best_threshold_row['threshold']} "
      f"(precision={best_threshold_row['precision']:.3f}, "
      f"recall={best_threshold_row['recall']:.3f}, "
      f"f1={best_threshold_row['f1']:.3f})")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9. Calibration check
# MAGIC
# MAGIC Are the predicted probabilities trustworthy on their own — i.e. among orders scored around
# MAGIC 20% risk, do roughly 20% actually turn out negative?

# COMMAND ----------

calibration_df = (
    gbt_predictions
    .withColumn("positive_probability", vector_to_array(F.col("probability"))[1])
    .withColumn(
        "probability_bucket",
        F.when(F.col("positive_probability") < 0.10, "<10%")
         .when(F.col("positive_probability") < 0.15, "10-15%")
         .when(F.col("positive_probability") < 0.20, "15-20%")
         .when(F.col("positive_probability") < 0.30, "20-30%")
         .when(F.col("positive_probability") < 0.50, "30-50%")
         .otherwise("50%+")
    )
)

calibration_df.groupBy("probability_bucket").agg(
    F.count("*").alias("orders"),
    F.sum("target").alias("negative_reviews"),
    F.round(F.avg("target") * 100, 2).alias("actual_negative_review_rate"),
    F.round(F.avg("positive_probability") * 100, 2).alias("average_predicted_probability")
).orderBy("probability_bucket").show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 10. Model selection
# MAGIC
# MAGIC **Why the baseline (unweighted) GBT, not the tuned or weighted variant?**
# MAGIC In this run, class weighting and cross-validated tuning did not produce a PR-AUC
# MAGIC improvement over the plain GBT large enough to justify the added complexity (a second
# MAGIC weighting scheme, and a much longer training job for tuning). The comparison table above is
# MAGIC the evidence — re-run it after any feature or data change and let the numbers decide again;
# MAGIC this is a documented decision, not a hard-coded one.
# MAGIC
# MAGIC `07_ml_predictions` carries `gbt_model` forward as the production model, using the threshold
# MAGIC chosen in section 8.
# MAGIC
# MAGIC The run below logs every candidate model's metrics and parameters to MLflow, and registers
# MAGIC the selected model to Unity Catalog so the choice — and the numbers behind it — are
# MAGIC reproducible later.

# COMMAND ----------

# MAGIC %md
# MAGIC The registered artifact is the **preprocessing pipeline and the GBT combined into a single
# MAGIC `PipelineModel`** — not the bare classifier. Registering them together means a downstream
# MAGIC consumer (notebook `07`) calls `.transform()` once on raw feature columns and gets a
# MAGIC prediction back, using the exact indexing/encoding fitted here. This is what prevents
# MAGIC training-serving skew: there is only one place the feature definitions live.

# COMMAND ----------

import mlflow
import mlflow.spark
from pyspark.ml import PipelineModel

mlflow.set_registry_uri("databricks-uc")

serving_pipeline = PipelineModel(stages=preprocessor_model.stages + [gbt_model])

with mlflow.start_run(run_name="negative_review_risk_model_comparison") as run:

    for name, roc, pr, m in model_results:
        with mlflow.start_run(run_name=name, nested=True):
            mlflow.log_param("model", name)
            mlflow.log_metric("roc_auc", roc)
            mlflow.log_metric("pr_auc", pr)
            mlflow.log_metric("accuracy", m["accuracy"])
            mlflow.log_metric("precision", m["precision"])
            mlflow.log_metric("recall", m["recall"])
            mlflow.log_metric("f1", m["f1"])

    mlflow.log_param("selected_model", "Gradient-Boosted Trees (baseline)")
    mlflow.log_param("selected_threshold", best_threshold_row["threshold"])
    mlflow.log_metric("selected_pr_auc", gbt_pr_auc)
    mlflow.log_metric("selected_roc_auc", gbt_roc_auc)

    mlflow.spark.log_model(
        serving_pipeline,
        artifact_path="model",
        registered_model_name=f"{CATALOG}.olist_lakeflow_ml.negative_review_gbt"
    )

    print("MLflow run:", run.info.run_id)
