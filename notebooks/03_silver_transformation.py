# Databricks notebook source
# MAGIC %md
# MAGIC # 03 — Silver Transformation
# MAGIC
# MAGIC **Purpose:** Clean, type, deduplicate and validate every Bronze table, and build the
# MAGIC denormalized `orders_enriched` table that Gold and ML both build on top of.
# MAGIC
# MAGIC Source: `workspace.olist_lakeflow_bronze` → Target: `workspace.olist_lakeflow_silver`
# MAGIC
# MAGIC Each section follows the same pattern: **transform → validate → write → confirm**.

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

BRONZE = f"{CATALOG}.olist_lakeflow_bronze"
SILVER = f"{CATALOG}.olist_lakeflow_silver"

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {SILVER}")

spark.sql(f"SHOW TABLES IN {BRONZE}").show(truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Customers → Silver

# COMMAND ----------

customers = spark.table(f"{BRONZE}.customers")

customers.printSchema()
display(customers.limit(10))

# COMMAND ----------

customers_silver = (
    customers
    .select(
        F.trim(F.col("customer_id")).alias("customer_id"),
        F.trim(F.col("customer_unique_id")).alias("customer_unique_id"),
        F.col("customer_zip_code_prefix").cast("int").alias("customer_zip_code_prefix"),
        F.initcap(F.trim(F.col("customer_city"))).alias("customer_city"),
        F.upper(F.trim(F.col("customer_state"))).alias("customer_state")
    )
    .dropDuplicates(["customer_id"])
)

display(customers_silver.limit(10))

# COMMAND ----------

print("Bronze:", customers.count())
print("Silver:", customers_silver.count())

# COMMAND ----------

# MAGIC %md
# MAGIC #### Data quality checks

# COMMAND ----------

customer_quality = customers_silver.select(
    F.count("*").alias("total_rows"),
    F.sum(F.col("customer_id").isNull().cast("int")).alias("missing_customer_id"),
    F.sum(F.col("customer_unique_id").isNull().cast("int")).alias("missing_customer_unique_id"),
    F.sum(F.col("customer_zip_code_prefix").isNull().cast("int")).alias("missing_zip"),
    F.sum(F.col("customer_city").isNull().cast("int")).alias("missing_city"),
    F.sum(F.col("customer_state").isNull().cast("int")).alias("missing_state")
)

display(customer_quality)

# COMMAND ----------

display(
    customers_silver
    .groupBy("customer_state")
    .count()
    .orderBy(F.desc("count"))
)

# COMMAND ----------

# Multiple customer records can share the same customer_unique_id (Olist assigns a new
# customer_id per order). Confirm that a given unique customer doesn't disagree with itself
# on state/city — that would indicate a data-quality problem rather than expected behavior.
customer_identity_check = (
    customers_silver
    .groupBy("customer_unique_id")
    .agg(
        F.countDistinct("customer_id").alias("customer_id_count"),
        F.countDistinct("customer_state").alias("state_count"),
        F.countDistinct("customer_city").alias("city_count")
    )
    .filter(
        (F.col("customer_id_count") > 1) |
        (F.col("state_count") > 1) |
        (F.col("city_count") > 1)
    )
)

display(customer_identity_check.limit(20))

# COMMAND ----------

(
    customers_silver
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(f"{SILVER}.customers")
)

spark.sql(f"SELECT COUNT(*) AS row_count FROM {SILVER}.customers").show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Orders → Silver
# MAGIC
# MAGIC Orders carries the order lifecycle timestamps, so this is where delivery-performance
# MAGIC logic lives: delivery duration, lateness vs. the estimated delivery date, and a data-quality
# MAGIC flag for orders marked `delivered` but missing a delivery timestamp.

# COMMAND ----------

orders_bronze = spark.table(f"{BRONZE}.orders")

print("Bronze orders:", orders_bronze.count())
orders_bronze.printSchema()

# COMMAND ----------

orders_bronze.select(
    F.count("*").alias("total_rows"),
    F.count("order_id").alias("order_id_present"),
    F.countDistinct("order_id").alias("unique_order_ids")
).display()

orders_bronze.groupBy("order_id") \
    .count() \
    .filter(F.col("count") > 1) \
    .display()

orders_bronze.groupBy("order_status").count().orderBy(F.desc("count")).display()

orders_bronze.select(
    *[
        F.sum(F.col(c).isNull().cast("int")).alias(c)
        for c in [
            "order_purchase_timestamp",
            "order_approved_at",
            "order_delivered_carrier_date",
            "order_delivered_customer_date",
            "order_estimated_delivery_date"
        ]
    ]
).display()

# COMMAND ----------

orders_silver = (
    orders_bronze

    # Clean order ID and status
    .withColumn("order_id", F.trim(F.col("order_id")))
    .withColumn("order_status", F.lower(F.trim(F.col("order_status"))))

    # Convert timestamps
    .withColumn("order_purchase_timestamp", F.to_timestamp("order_purchase_timestamp"))
    .withColumn("order_approved_at", F.to_timestamp("order_approved_at"))
    .withColumn("order_delivered_carrier_date", F.to_timestamp("order_delivered_carrier_date"))
    .withColumn("order_delivered_customer_date", F.to_timestamp("order_delivered_customer_date"))
    .withColumn("order_estimated_delivery_date", F.to_timestamp("order_estimated_delivery_date"))

    # Remove exact duplicates
    .dropDuplicates()

    # Orders must have an ID
    .filter(F.col("order_id").isNotNull())
)

# COMMAND ----------

orders_silver = (
    orders_silver

    .withColumn(
        "delivery_days",
        F.when(
            F.col("order_delivered_customer_date").isNotNull(),
            F.datediff(
                F.col("order_delivered_customer_date"),
                F.to_date("order_purchase_timestamp")
            )
        )
    )

    .withColumn(
        "estimated_delivery_days",
        F.when(
            F.col("order_estimated_delivery_date").isNotNull(),
            F.datediff(
                F.to_date("order_estimated_delivery_date"),
                F.to_date("order_purchase_timestamp")
            )
        )
    )

    .withColumn(
        "delivery_delay_days",
        F.when(
            F.col("order_delivered_customer_date").isNotNull()
            & F.col("order_estimated_delivery_date").isNotNull(),
            F.datediff(
                F.to_date("order_delivered_customer_date"),
                F.to_date("order_estimated_delivery_date")
            )
        )
    )

    .withColumn(
        "delivery_variance_days",
        F.when(
            F.col("order_delivered_customer_date").isNotNull(),
            F.datediff(
                F.to_date("order_delivered_customer_date"),
                F.to_date("order_estimated_delivery_date")
            )
        )
    )

    .withColumn(
        "is_delivered",
        F.when(F.col("order_status") == "delivered", True).otherwise(False)
    )

    .withColumn(
        "is_cancelled",
        F.when(F.col("order_status") == "canceled", True).otherwise(False)
    )

    .withColumn(
        "is_late",
        F.when(F.col("delivery_variance_days") > 0, True)
         .when(F.col("delivery_variance_days").isNotNull(), False)
        # NULL (not yet delivered / no estimate) is left as NULL rather than
        # coerced to False, so "unknown" is never silently counted as "on time"
    )
)

display(
    orders_silver.select(
        "order_id",
        "order_status",
        "delivery_days",
        "estimated_delivery_days",
        "delivery_delay_days",
        "is_delivered",
        "is_cancelled",
        "is_late"
    ).limit(20)
)

# COMMAND ----------

# MAGIC %md
# MAGIC #### Data-quality flag: `delivered` orders with no delivery timestamp
# MAGIC
# MAGIC A small number of orders are marked `delivered` but have a NULL
# MAGIC `order_delivered_customer_date`. Rather than silently dropping these rows or letting them
# MAGIC quietly fall into "Not Delivered", they're flagged explicitly so downstream consumers can
# MAGIC decide how to treat them.

# COMMAND ----------

orders_silver.filter(
    (F.col("order_status") == "delivered") &
    (F.col("order_delivered_customer_date").isNull())
).count()

# COMMAND ----------

orders_silver = orders_silver.withColumn(
    "delivery_data_quality",
    F.when(
        (F.col("order_status") == "delivered") &
        F.col("order_delivered_customer_date").isNull(),
        "Missing Delivery Date"
    ).otherwise("Valid")
)

orders_silver = orders_silver.withColumn(
    "delivery_performance",
    F.when(F.col("delivery_data_quality") == "Missing Delivery Date", "Data Quality Issue")
     .when(F.col("order_status") != "delivered", "Not Delivered")
     .when(F.col("delivery_delay_days") > 0, "Late")
     .when(F.col("delivery_delay_days") < 0, "Early")
     .otherwise("On Time")
)

orders_silver.groupBy("delivery_data_quality").count().show()
orders_silver.groupBy("delivery_performance").count().orderBy(F.desc("count")).show()

# COMMAND ----------

# MAGIC %md
# MAGIC #### Remaining validation

# COMMAND ----------

print("Total rows:", orders_silver.count())
print("Distinct orders:", orders_silver.select("order_id").distinct().count())

print("Duplicate order IDs:")
orders_silver.groupBy("order_id").count().filter(F.col("count") > 1).show()

orders_silver.select(
    F.sum(F.when(F.col("order_purchase_timestamp").isNull(), 1).otherwise(0)).alias("missing_purchase_date"),
    F.sum(F.when(F.col("order_delivered_customer_date").isNull(), 1).otherwise(0)).alias("missing_delivery_date"),
    F.sum(F.when(F.col("order_estimated_delivery_date").isNull(), 1).otherwise(0)).alias("missing_estimated_date")
).show()

orders_silver.select(
    F.min("delivery_delay_days").alias("min_delay"),
    F.max("delivery_delay_days").alias("max_delay"),
    F.avg("delivery_delay_days").alias("avg_delay")
).show()

orders_silver.groupBy("order_status", "delivery_performance") \
    .count() \
    .orderBy("order_status", "delivery_performance") \
    .show(50, truncate=False)

# COMMAND ----------

(
    orders_silver
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(f"{SILVER}.orders")
)

spark.sql(f"""
    SELECT COUNT(*) AS orders, SUM(CAST(is_late AS INT)) AS late_orders
    FROM {SILVER}.orders
""").show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Order Items → Silver

# COMMAND ----------

print("=" * 70)
print("ORDER ITEMS SILVER VALIDATION")
print("=" * 70)

order_items_bronze = spark.table(f"{BRONZE}.order_items")

order_items_silver = (
    order_items_bronze
    .select(
        F.trim(F.col("order_id")).alias("order_id"),
        F.col("order_item_id").cast("int").alias("order_item_id"),
        F.trim(F.col("product_id")).alias("product_id"),
        F.trim(F.col("seller_id")).alias("seller_id"),
        F.col("shipping_limit_date").cast("timestamp").alias("shipping_limit_date"),
        F.col("price").cast("double").alias("price"),
        F.col("freight_value").cast("double").alias("freight_value")
    )
    .dropDuplicates(["order_id", "order_item_id"])
    .withColumn("item_total_value", F.col("price") + F.col("freight_value"))
)

order_items_silver.printSchema()
display(order_items_silver.limit(5))

# COMMAND ----------

order_items_quality = order_items_silver.select(
    F.count("*").alias("total_rows"),
    F.countDistinct("order_id").alias("unique_orders"),
    F.countDistinct("product_id").alias("unique_products"),
    F.countDistinct("seller_id").alias("unique_sellers"),
    F.sum(F.col("order_id").isNull().cast("int")).alias("missing_order_id"),
    F.sum(F.col("product_id").isNull().cast("int")).alias("missing_product_id"),
    F.sum(F.col("seller_id").isNull().cast("int")).alias("missing_seller_id"),
    F.sum(F.col("price").isNull().cast("int")).alias("missing_price"),
    F.sum(F.col("freight_value").isNull().cast("int")).alias("missing_freight_value")
)

display(order_items_quality)

duplicate_items = (
    order_items_silver
    .groupBy("order_id", "order_item_id")
    .count()
    .filter(F.col("count") > 1)
)
print("Duplicate order-item keys:", duplicate_items.count())
display(duplicate_items.limit(20))

invalid_values = order_items_silver.filter(
    (F.col("price") < 0) | (F.col("freight_value") < 0)
)
print("Invalid price/freight records:", invalid_values.count())
display(invalid_values.limit(20))

# COMMAND ----------

(
    order_items_silver
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(f"{SILVER}.order_items")
)

spark.sql(f"SELECT COUNT(*) AS row_count FROM {SILVER}.order_items").show()

# Referential-integrity check: every order item should belong to a real order
orphan_items = spark.sql(f"""
    SELECT oi.*
    FROM {SILVER}.order_items oi
    LEFT ANTI JOIN {SILVER}.orders o
        ON oi.order_id = o.order_id
""")

print("Orphan order items:", orphan_items.count())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Order Payments → Silver

# COMMAND ----------

print("=" * 70)
print("PAYMENTS SILVER VALIDATION")
print("=" * 70)

order_payments_bronze = spark.table(f"{BRONZE}.order_payments")

order_payments_silver = (
    order_payments_bronze
    .select(
        F.trim(F.col("order_id")).alias("order_id"),
        F.col("payment_sequential").cast("int").alias("payment_sequential"),
        F.lower(F.trim(F.col("payment_type"))).alias("payment_type"),
        F.col("payment_installments").cast("int").alias("payment_installments"),
        F.col("payment_value").cast("double").alias("payment_value")
    )
    .dropDuplicates(["order_id", "payment_sequential"])
)

order_payments_silver.printSchema()
display(order_payments_silver.limit(5))

# COMMAND ----------

payments_quality = order_payments_silver.select(
    F.count("*").alias("total_rows"),
    F.countDistinct("order_id").alias("unique_orders"),
    F.sum(F.col("order_id").isNull().cast("int")).alias("missing_order_id"),
    F.sum(F.col("payment_type").isNull().cast("int")).alias("missing_payment_type"),
    F.sum(F.col("payment_installments").isNull().cast("int")).alias("missing_installments"),
    F.sum(F.col("payment_value").isNull().cast("int")).alias("missing_payment_value")
)
display(payments_quality)

invalid_payments = order_payments_silver.filter(
    (F.col("payment_value") < 0) | (F.col("payment_installments") < 0)
)
print("Invalid payment records:", invalid_payments.count())
display(invalid_payments.limit(20))

display(
    order_payments_silver.groupBy("payment_type").count().orderBy(F.desc("count"))
)

display(
    order_payments_silver
    .groupBy("order_id", "payment_sequential")
    .count()
    .filter(F.col("count") > 1)
)

display(
    order_payments_silver.groupBy("payment_installments").count().orderBy("payment_installments")
)

# COMMAND ----------

(
    order_payments_silver
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(f"{SILVER}.order_payments")
)

spark.sql(f"SELECT COUNT(*) AS row_count FROM {SILVER}.order_payments").show()

orphan_payments = spark.sql(f"""
    SELECT p.*
    FROM {SILVER}.order_payments p
    LEFT ANTI JOIN {SILVER}.orders o
        ON p.order_id = o.order_id
""")

print("Orphan payments:", orphan_payments.count())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Order Reviews → Silver
# MAGIC
# MAGIC Reviews needed more iteration than the other tables: a meaningful share of review records
# MAGIC have no `order_id`, and a handful have `review_score` values outside the valid 1–5 range.
# MAGIC The checks below establish that before deciding how to handle it.

# COMMAND ----------

order_reviews_bronze = spark.table(f"{BRONZE}.order_reviews")

order_reviews_bronze.printSchema()
display(order_reviews_bronze.limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC #### Investigate duplicates and orphan records

# COMMAND ----------

print("Bronze row count:", order_reviews_bronze.count())
print("Distinct review_id:", order_reviews_bronze.select("review_id").distinct().count())
print("Exact-duplicate-dropped count:", order_reviews_bronze.dropDuplicates().count())

display(
    order_reviews_bronze.groupBy("review_id")
    .count()
    .filter(F.col("count") > 1)
    .orderBy(F.desc("count"))
    .limit(20)
)

# COMMAND ----------

orders_bronze_ref = spark.table(f"{BRONZE}.orders")

orphan_reviews = (
    order_reviews_bronze
    .filter(F.col("order_id").isNotNull())
    .join(
        orders_bronze_ref.select("order_id").distinct(),
        on="order_id",
        how="left_anti"
    )
)

print("Reviews with an order_id that doesn't exist in orders:", orphan_reviews.count())

invalid_scores = order_reviews_bronze.filter(
    (F.col("review_score") < 1) | (F.col("review_score") > 5)
)
print("Invalid review scores in bronze:", invalid_scores.count())

# COMMAND ----------

# MAGIC %md
# MAGIC #### Build Silver
# MAGIC
# MAGIC - Exact duplicate rows are dropped.
# MAGIC - String columns are trimmed; empty strings become NULL.
# MAGIC - `review_score` and the two review timestamps are parsed with `try_cast`, which safely
# MAGIC   turns any malformed value into NULL instead of failing the whole cast — invalid scores
# MAGIC   are naturally excluded from the valid 1–5 range this way, with no separate cleanup step.
# MAGIC - Reviews with no matching order are dropped (an inner join against valid order IDs) since
# MAGIC   a review that can't be tied to an order can't be used by anything downstream.

# COMMAND ----------

valid_order_ids = orders_bronze_ref.select("order_id").distinct()

order_reviews_silver = (
    order_reviews_bronze

    # Remove exact duplicate records
    .dropDuplicates()

    # Clean string columns
    .withColumn("review_id", F.trim(F.col("review_id")))
    .withColumn("order_id", F.trim(F.col("order_id")))
    .withColumn("review_comment_title", F.trim(F.col("review_comment_title")))
    .withColumn("review_comment_message", F.trim(F.col("review_comment_message")))

    # Convert empty strings to NULL
    .withColumn("review_id", F.when(F.col("review_id") == "", None).otherwise(F.col("review_id")))
    .withColumn("order_id", F.when(F.col("order_id") == "", None).otherwise(F.col("order_id")))

    # Cast review score and timestamps with try_cast to safely absorb malformed values
    .withColumn("review_score", F.expr("try_cast(review_score as integer)"))
    .withColumn("review_creation_date", F.expr("try_cast(review_creation_date as timestamp)"))
    .withColumn("review_answer_timestamp", F.expr("try_cast(review_answer_timestamp as timestamp)"))

    # Keep only reviews linked to a real order
    .join(valid_order_ids, on="order_id", how="inner")

    # Derived fields
    .withColumn(
        "review_category",
        F.when(F.col("review_score") <= 2, "negative")
         .when(F.col("review_score") == 3, "neutral")
         .when(F.col("review_score") >= 4, "positive")
    )
    .withColumn(
        "review_response_hours",
        (F.unix_timestamp("review_answer_timestamp") - F.unix_timestamp("review_creation_date")) / 3600
    )
)

order_reviews_silver.printSchema()

# COMMAND ----------

print("Bronze:", order_reviews_bronze.count())
print("Silver:", order_reviews_silver.count())

order_reviews_silver.select(
    F.count("*").alias("total_rows"),
    F.count("review_id").alias("review_id_present"),
    F.count("order_id").alias("order_id_present"),
    F.count("review_score").alias("review_score_present"),
    F.count("review_creation_date").alias("creation_date_present")
).display()

print(
    "Remaining orphan reviews:",
    order_reviews_silver.join(valid_order_ids, on="order_id", how="left_anti").count()
)

display(
    order_reviews_silver.filter(F.col("review_response_hours") < 0)
)

display(
    order_reviews_silver.groupBy("review_score").count().orderBy("review_score")
)

# COMMAND ----------

(
    order_reviews_silver
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(f"{SILVER}.order_reviews")
)

spark.sql(f"SELECT COUNT(*) AS row_count FROM {SILVER}.order_reviews").show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Products → Silver

# COMMAND ----------

print("=" * 70)
print("PRODUCT SILVER VALIDATION")
print("=" * 70)

products_bronze = spark.table(f"{BRONZE}.products")

products_silver = (
    products_bronze
    .select(
        F.trim(F.col("product_id")).alias("product_id"),
        F.trim(F.col("product_category_name")).alias("product_category_name"),
        F.col("product_name_lenght").cast("int").alias("product_name_length"),
        F.col("product_description_lenght").cast("int").alias("product_description_length"),
        F.col("product_photos_qty").cast("int").alias("product_photos_qty"),
        F.col("product_weight_g").cast("int").alias("product_weight_g"),
        F.col("product_length_cm").cast("int").alias("product_length_cm"),
        F.col("product_height_cm").cast("int").alias("product_height_cm"),
        F.col("product_width_cm").cast("int").alias("product_width_cm")
    )
    .dropDuplicates(["product_id"])
)

products_silver.printSchema()
display(products_silver.limit(5))

# COMMAND ----------

product_quality = products_silver.select(
    F.count("*").alias("total_rows"),
    F.countDistinct("product_id").alias("unique_product_ids"),
    F.sum(F.col("product_id").isNull().cast("int")).alias("missing_product_id"),
    F.sum(F.col("product_category_name").isNull().cast("int")).alias("missing_category"),
    F.sum(F.col("product_weight_g").isNull().cast("int")).alias("missing_weight"),
    F.sum(F.col("product_length_cm").isNull().cast("int")).alias("missing_length"),
    F.sum(F.col("product_height_cm").isNull().cast("int")).alias("missing_height"),
    F.sum(F.col("product_width_cm").isNull().cast("int")).alias("missing_width")
)
display(product_quality)

display(products_silver.groupBy("product_id").count().filter(F.col("count") > 1))
display(products_silver.groupBy("product_category_name").count().orderBy(F.desc("count")).limit(20))

# COMMAND ----------

products_silver.write \
    .format("delta") \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .saveAsTable(f"{SILVER}.products")

print("Products Silver:", spark.table(f"{SILVER}.products").count())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Sellers → Silver

# COMMAND ----------

print("=" * 70)
print("SELLER SILVER VALIDATION")
print("=" * 70)

sellers_bronze = spark.table(f"{BRONZE}.sellers")

sellers_silver = (
    sellers_bronze
    .select(
        F.trim(F.col("seller_id")).alias("seller_id"),
        F.initcap(F.trim(F.col("seller_city"))).alias("seller_city"),
        F.upper(F.trim(F.col("seller_state"))).alias("seller_state"),
        F.col("seller_zip_code_prefix").cast("int").alias("seller_zip_code_prefix")
    )
    .dropDuplicates(["seller_id"])
)

sellers_silver.printSchema()
display(sellers_silver.limit(5))

# COMMAND ----------

seller_quality = sellers_silver.select(
    F.count("*").alias("total_rows"),
    F.countDistinct("seller_id").alias("unique_seller_ids"),
    F.sum(F.col("seller_id").isNull().cast("int")).alias("missing_seller_id"),
    F.sum(F.col("seller_zip_code_prefix").isNull().cast("int")).alias("missing_zip"),
    F.sum(F.col("seller_city").isNull().cast("int")).alias("missing_city"),
    F.sum(F.col("seller_state").isNull().cast("int")).alias("missing_state")
)
display(seller_quality)

display(sellers_silver.groupBy("seller_id").count().filter(F.col("count") > 1))
display(sellers_silver.groupBy("seller_state").count().orderBy(F.desc("count")))

# COMMAND ----------

sellers_silver.write \
    .format("delta") \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .saveAsTable(f"{SILVER}.sellers")

print("Sellers Silver:", spark.table(f"{SILVER}.sellers").count())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Category Translation → Silver

# COMMAND ----------

category_translation_silver = (
    spark.table(f"{BRONZE}.category_translation")
    .dropDuplicates(["product_category_name"])
)

category_translation_silver.write \
    .mode("overwrite") \
    .format("delta") \
    .option("overwriteSchema", "true") \
    .saveAsTable(f"{SILVER}.category_translation")

print("Category translation Silver:", category_translation_silver.count())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9. Geolocation → Silver

# COMMAND ----------

geolocation_silver = (
    spark.table(f"{BRONZE}.geolocation")
    .dropDuplicates()
)

geolocation_silver.write \
    .mode("overwrite") \
    .format("delta") \
    .option("overwriteSchema", "true") \
    .saveAsTable(f"{SILVER}.geolocation")

print("Geolocation Silver:", geolocation_silver.count())

# COMMAND ----------

print("=" * 70)
print("FINAL SILVER TABLE INVENTORY")
print("=" * 70)

spark.sql(f"SHOW TABLES IN {SILVER}").show(truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 10. `orders_enriched` — the denormalized Silver contract
# MAGIC
# MAGIC **Silver contract for `orders_enriched`:** one row per `order_id`, joined against
# MAGIC customer identity, a per-order payment summary, a per-order review summary and a per-order
# MAGIC item summary. This is the single table that Gold and the ML feature pipeline both build on
# MAGIC top of, so its grain (one row per order) is validated explicitly below.

# COMMAND ----------

print("=" * 70)
print("BUILDING ORDERS ENRICHED")
print("=" * 70)

orders = spark.table(f"{SILVER}.orders")
customers = spark.table(f"{SILVER}.customers")
payments = spark.table(f"{SILVER}.order_payments")
reviews = spark.table(f"{SILVER}.order_reviews")
order_items = spark.table(f"{SILVER}.order_items")

# COMMAND ----------

payments_summary = (
    payments
    .groupBy("order_id")
    .agg(
        F.sum("payment_value").alias("total_payment_value"),
        F.count("*").alias("payment_count"),
        F.max("payment_installments").alias("max_payment_installments"),
        F.first("payment_type", ignorenulls=True).alias("primary_payment_type")
    )
)

print("Payment summary rows:", payments_summary.count())
payments_summary.show(5, truncate=False)

# COMMAND ----------

reviews_summary = (
    reviews
    .groupBy("order_id")
    .agg(
        F.avg("review_score").alias("avg_review_score"),
        F.count("*").alias("review_count"),
        F.max(F.when(F.col("review_score") <= 2, 1).otherwise(0)).alias("has_negative_review")
    )
)

print("Review summary rows:", reviews_summary.count())
reviews_summary.show(5, truncate=False)

# COMMAND ----------

items_summary = (
    order_items
    .groupBy("order_id")
    .agg(
        F.count("*").alias("item_count"),
        F.countDistinct("product_id").alias("unique_product_count"),
        F.countDistinct("seller_id").alias("unique_seller_count"),
        F.sum("price").alias("total_product_value"),
        F.sum("freight_value").alias("total_freight_value")
    )
)

print("Order item summary rows:", items_summary.count())
items_summary.show(5, truncate=False)

# COMMAND ----------

orders_enriched = (
    orders.alias("o")

    .join(customers.alias("c"), F.col("o.customer_id") == F.col("c.customer_id"), "left")
    .join(payments_summary.alias("p"), F.col("o.order_id") == F.col("p.order_id"), "left")
    .join(reviews_summary.alias("r"), F.col("o.order_id") == F.col("r.order_id"), "left")
    .join(items_summary.alias("i"), F.col("o.order_id") == F.col("i.order_id"), "left")

    .select(
        # Order identity
        F.col("o.order_id"),
        F.col("o.customer_id"),

        # Customer
        F.col("c.customer_unique_id"),
        F.col("c.customer_city"),
        F.col("c.customer_state"),

        # Order lifecycle
        F.col("o.order_status"),
        F.col("o.order_purchase_timestamp"),
        F.col("o.order_approved_at"),
        F.col("o.order_delivered_carrier_date"),
        F.col("o.order_delivered_customer_date"),
        F.col("o.order_estimated_delivery_date"),

        # Delivery
        F.col("o.delivery_delay_days"),

        # Payments
        F.col("p.total_payment_value"),
        F.col("p.payment_count"),
        F.col("p.max_payment_installments"),
        F.col("p.primary_payment_type"),

        # Reviews
        F.col("r.avg_review_score"),
        F.col("r.review_count"),
        F.col("r.has_negative_review"),

        # Items
        F.col("i.item_count"),
        F.col("i.unique_product_count"),
        F.col("i.unique_seller_count"),
        F.col("i.total_product_value"),
        F.col("i.total_freight_value")
    )
)

# COMMAND ----------

# MAGIC %md
# MAGIC #### Validate the `orders_enriched` contract before writing

# COMMAND ----------

print("=" * 70)
print("ORDERS ENRICHED VALIDATION")
print("=" * 70)

total_rows = orders_enriched.count()
distinct_orders = orders_enriched.select("order_id").distinct().count()
duplicate_orders = (
    orders_enriched.groupBy("order_id").count().filter(F.col("count") > 1).count()
)

print("Rows:", total_rows)
print("Distinct orders:", distinct_orders)
print("Duplicate orders:", duplicate_orders)

assert total_rows == distinct_orders, "orders_enriched must have exactly one row per order_id"

# COMMAND ----------

print("=" * 70)
print("ORDERS ENRICHED - COMPLETENESS CHECK")
print("=" * 70)

orders_enriched.select(
    F.count("*").alias("total_orders"),
    F.count("customer_unique_id").alias("orders_with_customer"),
    F.count("total_payment_value").alias("orders_with_payment"),
    F.count("avg_review_score").alias("orders_with_review"),
    F.count("item_count").alias("orders_with_items")
).show()

orders_enriched.select(
    "total_payment_value",
    "total_product_value",
    "total_freight_value",
    "avg_review_score",
    "item_count",
    "payment_count",
    "review_count"
).summary().show()

orders_enriched.groupBy("delivery_delay_days").count().orderBy(F.desc("count")).show()

orders_enriched.printSchema()

# COMMAND ----------

(
    orders_enriched
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(f"{SILVER}.orders_enriched")
)

print("orders_enriched persisted successfully.")

spark.sql(f"DESCRIBE TABLE {SILVER}.orders_enriched").show(truncate=False)

spark.sql(f"""
SELECT COUNT(*) AS rows, COUNT(DISTINCT order_id) AS distinct_orders
FROM {SILVER}.orders_enriched
""").show()
