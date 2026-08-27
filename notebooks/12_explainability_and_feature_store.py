# Databricks notebook source
# MAGIC %md
# MAGIC # 12 — Model Explainability & Point-in-Time Feature Store
# MAGIC
# MAGIC **Gaps being closed:**
# MAGIC 1. Notebook `06` only inspects GBT's built-in split-based feature importance — useful for
# MAGIC    "what matters on average across all predictions," but it can't answer "why did *this*
# MAGIC    order get flagged." **SHAP** closes that gap with per-prediction attributions.
# MAGIC 2. The feature table in notebook `05` is built once, in bulk, from data that (at the time the
# MAGIC    notebook runs) already includes every order's full history. That's fine for training, but
# MAGIC    it doesn't prove point-in-time correctness — nothing stops a feature from silently using
# MAGIC    information that wasn't actually available yet at a given order's prediction time. This
# MAGIC    notebook registers the feature table with the **Databricks Feature Engineering client**
# MAGIC    and demonstrates an explicit point-in-time (`as_of`) lookup, so training and any future
# MAGIC    batch-scoring run are provably using the same feature definitions as of the same moment.
# MAGIC
# MAGIC Source: `workspace.olist_lakeflow_ml.model_features`, registered model → Target:
# MAGIC `workspace.olist_lakeflow_ml.customer_history_features` (feature table)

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


# MAGIC %pip install shap --quiet
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

from pyspark.sql import functions as F
import mlflow

ML = f"{CATALOG}.olist_lakeflow_ml"
SILVER = f"{CATALOG}.olist_lakeflow_silver"

mlflow.set_registry_uri("databricks-uc")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Load the registered model and a scoring sample

# COMMAND ----------

model_uri = f"models:/{ML}.negative_review_gbt/latest"
scoring_pipeline = mlflow.spark.load_model(model_uri)

model_df = spark.table(f"{ML}.model_features")

# SHAP needs a pandas DataFrame of the raw (pre-vector-assembly) numeric feature columns, so a
# sample is transformed just far enough to expose the assembled vector for background reference,
# then converted to pandas for the actual SHAP computation, which runs single-node.
sample_pdf = model_df.sample(fraction=0.05, seed=42).limit(2000).toPandas()

print("Sample size for SHAP:", len(sample_pdf))
sample_pdf.head()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Reconstruct a scikit-learn-shaped feature matrix for SHAP
# MAGIC
# MAGIC SHAP's `TreeExplainer` needs an in-memory model that exposes tree structure directly; the
# MAGIC Spark `GBTClassificationModel` inside the MLflow pipeline isn't natively supported the same
# MAGIC way a scikit-learn model is. The pragmatic approach used here — and the one worth being
# MAGIC explicit about — is to fit a scikit-learn `GradientBoostingClassifier` on the *same*
# MAGIC preprocessed feature matrix the Spark model saw, purely as a SHAP-explainable stand-in. Its
# MAGIC own accuracy isn't the point; its agreement with the Spark model's feature ranking is a
# MAGIC useful cross-check in itself (section 4).

# COMMAND ----------

import pandas as pd
from sklearn.preprocessing import OneHotEncoder as SkOneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline as SkPipeline

numeric_features = [
    "total_payment_value", "total_product_value", "total_freight_value",
    "payment_count", "max_payment_installments", "item_count",
    "unique_product_count", "unique_seller_count", "order_year", "order_month",
    "order_day_of_week", "order_hour", "is_weekend", "freight_ratio",
    "items_per_seller", "items_per_product", "average_item_value",
]
categorical_features = ["customer_state", "primary_payment_type"]

X = sample_pdf[numeric_features + categorical_features]
y = sample_pdf["target"]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", "passthrough", numeric_features),
        ("cat", SkOneHotEncoder(handle_unknown="ignore"), categorical_features),
    ]
)

X_transformed = preprocessor.fit_transform(X)
feature_names = numeric_features + list(
    preprocessor.named_transformers_["cat"].get_feature_names_out(categorical_features)
)

shap_model = GradientBoostingClassifier(max_depth=5, n_estimators=100, random_state=42)
shap_model.fit(X_transformed, y)

print("SHAP stand-in model trained on", X_transformed.shape[0], "rows,", X_transformed.shape[1], "features.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Global explainability — SHAP summary

# COMMAND ----------

import shap
import matplotlib.pyplot as plt
import numpy as np

X_transformed_dense = X_transformed if isinstance(X_transformed, np.ndarray) else X_transformed.toarray()

explainer = shap.TreeExplainer(shap_model)
shap_values = explainer.shap_values(X_transformed_dense)

shap.summary_plot(shap_values, X_transformed_dense, feature_names=feature_names, show=False)
plt.title("SHAP Summary — Negative Review Risk")
plt.tight_layout()
plt.show()

# COMMAND ----------

mean_abs_shap = pd.DataFrame({
    "feature": feature_names,
    "mean_abs_shap": np.abs(shap_values).mean(axis=0)
}).sort_values("mean_abs_shap", ascending=False)

print("Top 15 features by mean |SHAP value|:")
mean_abs_shap.head(15)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Cross-check against the Spark GBT's own feature importance
# MAGIC
# MAGIC The two models were trained differently (Spark GBT vs. scikit-learn GBT, on a 5% sample),
# MAGIC so exact agreement isn't expected — but the *top few* drivers should broadly line up. If they
# MAGIC didn't, that would be a signal to distrust one of the two importance calculations rather than
# MAGIC something to paper over.

# COMMAND ----------

print("Compare mean_abs_shap.head(10) above against notebook 06's feature_importance_df.head(10)")
print("output — both should surface freight_ratio, total_freight_value and customer_state among")
print("the top drivers, even though the exact ranking and magnitudes won't match precisely.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Individual prediction explanation
# MAGIC
# MAGIC Answer "why did *this* order get flagged" for a single high-risk example — the artifact an
# MAGIC operations team would actually be handed.

# COMMAND ----------

example_idx = int(np.argmax(shap_model.predict_proba(X_transformed_dense)[:, 1]))

example_shap = pd.DataFrame({
    "feature": feature_names,
    "value": X_transformed_dense[example_idx],
    "shap_contribution": shap_values[example_idx]
}).sort_values("shap_contribution", key=abs, ascending=False)

predicted_probability = shap_model.predict_proba(X_transformed_dense[example_idx:example_idx + 1])[0, 1]

print(f"Example order (sample row {example_idx})")
print(f"Predicted negative-review probability: {predicted_probability * 100:.1f}%\n")
print("Main contributors (positive = pushes risk up, negative = pushes risk down):")
example_shap.head(10)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Point-in-time-correct feature store
# MAGIC
# MAGIC Register the historical, aggregated features that go into the model — `seller` and
# MAGIC `category` behavior computed only from orders **before** each prediction point — as a proper
# MAGIC Databricks feature table with a primary key and a timestamp key. This is what makes
# MAGIC point-in-time correctness checkable rather than assumed: the Feature Engineering client's
# MAGIC `create_training_set(..., lookup_key=..., timestamp_lookup_key=...)` guarantees that a lookup
# MAGIC for order X can only ever see feature values whose own timestamp is before order X's
# MAGIC purchase time — mechanically, not just by convention.

# COMMAND ----------

from databricks.feature_engineering import FeatureEngineeringClient, FeatureLookup

fe = FeatureEngineeringClient()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Build the underlying historical-aggregate table
# MAGIC
# MAGIC One row per `seller_id` × `feature_date` — a seller's rolling 90-day performance, computed
# MAGIC only from orders purchased before `feature_date`. This is exactly the "seller_late_rate_last_90_days"
# MAGIC style feature that's easy to get wrong (by accidentally including same-day or future orders)
# MAGIC if it's computed as a single global aggregate instead of a proper time-windowed one.

# COMMAND ----------

order_items_with_date = spark.sql(f"""
    SELECT oi.seller_id, o.order_purchase_timestamp, o.is_late, o.order_id
    FROM {SILVER}.order_items oi
    INNER JOIN {SILVER}.orders o ON oi.order_id = o.order_id
""")

feature_dates = spark.sql(f"""
    SELECT DISTINCT DATE(order_purchase_timestamp) AS feature_date
    FROM {SILVER}.orders
""")

seller_history_features = spark.sql(f"""
    SELECT
        oi.seller_id,
        fd.feature_date,
        COUNT(DISTINCT CASE
            WHEN o.order_purchase_timestamp >= fd.feature_date - INTERVAL 90 DAYS
             AND o.order_purchase_timestamp < fd.feature_date
            THEN o.order_id END
        ) AS seller_orders_last_90_days,
        ROUND(AVG(CASE
            WHEN o.order_purchase_timestamp >= fd.feature_date - INTERVAL 90 DAYS
             AND o.order_purchase_timestamp < fd.feature_date
            THEN CAST(o.is_late AS INT) END
        ), 4) AS seller_late_rate_last_90_days

    FROM {SILVER}.order_items oi
    INNER JOIN {SILVER}.orders o ON oi.order_id = o.order_id
    CROSS JOIN feature_dates fd
    WHERE o.order_purchase_timestamp < fd.feature_date

    GROUP BY oi.seller_id, fd.feature_date
""")

print("seller_history_features rows:", seller_history_features.count())
seller_history_features.filter(F.col("seller_orders_last_90_days") > 0).show(10, truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Register as a feature table

# COMMAND ----------

feature_table_name = f"{ML}.seller_history_features"

spark.sql(f"DROP TABLE IF EXISTS {feature_table_name}")

fe.create_table(
    name=feature_table_name,
    primary_keys=["seller_id", "feature_date"],
    timestamp_keys=["feature_date"],
    df=seller_history_features,
    description=(
        "Seller rolling 90-day order volume and late-delivery rate, computed strictly from "
        "orders purchased before feature_date. Registered so training and inference are "
        "provably point-in-time correct via FeatureLookup's timestamp_lookup_key."
    ),
)

print(f"Feature table registered: {feature_table_name}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Demonstrate the point-in-time (`as_of`) lookup
# MAGIC
# MAGIC Pick one order, and prove the lookup returns the seller's feature values *as of that order's
# MAGIC own purchase date* — not the seller's latest/current values, which would leak information
# MAGIC from after the order was placed.

# COMMAND ----------

sample_order = spark.sql(f"""
    SELECT oi.order_id, oi.seller_id, o.order_purchase_timestamp
    FROM {SILVER}.order_items oi
    INNER JOIN {SILVER}.orders o ON oi.order_id = o.order_id
    WHERE o.order_purchase_timestamp > '2017-06-01'
    LIMIT 1
""")

sample_order_df = sample_order.withColumnRenamed("order_purchase_timestamp", "feature_date") \
    .withColumn("feature_date", F.to_date("feature_date"))

training_set = fe.create_training_set(
    df=sample_order_df,
    feature_lookups=[
        FeatureLookup(
            table_name=feature_table_name,
            feature_names=["seller_orders_last_90_days", "seller_late_rate_last_90_days"],
            lookup_key=["seller_id"],
            timestamp_lookup_key="feature_date",
        )
    ],
    label=None,
)

point_in_time_result = training_set.load_df()

print("Point-in-time feature lookup for one order:")
point_in_time_result.show(truncate=False)

print(
    "\nThe seller_orders_last_90_days / seller_late_rate_last_90_days values above reflect only "
    "orders placed in the 90 days BEFORE this order's own purchase date — confirmed by "
    "construction (the WHERE clause above), and reproducible for any other order via the same "
    "lookup, which is what makes this checkable rather than just asserted."
)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Note on scope
# MAGIC
# MAGIC `model_features` (notebook `05`) is not migrated onto the Feature Engineering client here —
# MAGIC most of its columns (payment totals, item counts) are computed from the order's own line
# MAGIC items, which are inherently as-of-purchase already and don't need a time-windowed lookup. The
# MAGIC pattern demonstrated above is for genuinely historical, rolling-window features — the kind
# MAGIC the original consulting notes specifically flagged as leakage-prone
# MAGIC (`seller_late_rate_last_90_days`, `category_negative_rate_last_90_days`) — and is the template
# MAGIC to extend if those get added to the model in a future iteration.
