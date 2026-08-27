# Databricks notebook source
# MAGIC %md
# MAGIC # 10 — Star Schema (Facts & Dimensions)
# MAGIC
# MAGIC **Gap being closed:** Gold (notebook 04) is a set of flat, purpose-built marts — good for
# MAGIC direct business questions, but not a dimensional model. This notebook adds an explicit star
# MAGIC schema on top of the same Silver tables, so joins across subject areas (e.g. "seller
# MAGIC performance by product category by month") don't require re-deriving logic that already
# MAGIC exists in five different marts.
# MAGIC
# MAGIC **Every table's grain is stated explicitly** — that discipline is the actual point of this
# MAGIC notebook, more than the SQL itself.
# MAGIC
# MAGIC Source: `workspace.olist_lakeflow_silver.*` → Target: `workspace.olist_lakeflow_gold.*`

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

# COMMAND ----------

# MAGIC %md
# MAGIC ## dim_date
# MAGIC
# MAGIC **Grain:** one row per calendar day. Spans the full order history plus a one-year forward
# MAGIC buffer, so forecasting (notebook 14) has future dates to join against.

# COMMAND ----------

date_bounds = spark.sql(f"""
    SELECT MIN(DATE(order_purchase_timestamp)) AS min_date,
           DATE_ADD(MAX(DATE(order_purchase_timestamp)), 365) AS max_date
    FROM {SILVER}.orders
""").collect()[0]

spark.sql(f"""
CREATE OR REPLACE TABLE {GOLD}.dim_date AS

SELECT
    CAST(DATE_FORMAT(d.date_value, 'yyyyMMdd') AS INT) AS date_key,
    d.date_value AS date,
    DAY(d.date_value) AS day,
    WEEKOFYEAR(d.date_value) AS week,
    MONTH(d.date_value) AS month,
    DATE_FORMAT(d.date_value, 'MMMM') AS month_name,
    QUARTER(d.date_value) AS quarter,
    YEAR(d.date_value) AS year,
    DAYOFWEEK(d.date_value) AS day_of_week,
    DATE_FORMAT(d.date_value, 'EEEE') AS day_name,
    CASE WHEN DAYOFWEEK(d.date_value) IN (1, 7) THEN true ELSE false END AS is_weekend

FROM (
    SELECT explode(sequence(
        TO_DATE('{date_bounds['min_date']}'),
        TO_DATE('{date_bounds['max_date']}'),
        INTERVAL 1 DAY
    )) AS date_value
) d
""")

print("dim_date rows:", spark.table(f"{GOLD}.dim_date").count())
spark.sql(f"SELECT * FROM {GOLD}.dim_date LIMIT 5").show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## dim_customer
# MAGIC
# MAGIC **Grain:** one row per customer surrogate key version (SCD2). Built in notebook `09` —
# MAGIC referenced here, not rebuilt, so there is exactly one definition of customer history in the
# MAGIC project.

# COMMAND ----------

spark.sql(f"SELECT COUNT(*) AS rows FROM {GOLD}.dim_customer_scd2").show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## dim_product
# MAGIC
# MAGIC **Grain:** one row per `product_id`.

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE TABLE {GOLD}.dim_product AS

SELECT
    p.product_id,
    COALESCE(ct.product_category_name_english, p.product_category_name, 'unknown') AS product_category,
    p.product_category_name AS product_category_original,
    p.product_weight_g,
    p.product_length_cm,
    p.product_height_cm,
    p.product_width_cm,
    p.product_photos_qty,
    (p.product_length_cm * p.product_height_cm * p.product_width_cm) AS product_volume_cm3

FROM {SILVER}.products p
LEFT JOIN {SILVER}.category_translation ct
    ON p.product_category_name = ct.product_category_name
""")

print("dim_product rows:", spark.table(f"{GOLD}.dim_product").count())

# COMMAND ----------

# MAGIC %md
# MAGIC ## dim_seller
# MAGIC
# MAGIC **Grain:** one row per `seller_id`.

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE TABLE {GOLD}.dim_seller AS

SELECT
    seller_id,
    seller_city,
    seller_state,
    seller_zip_code_prefix

FROM {SILVER}.sellers
""")

print("dim_seller rows:", spark.table(f"{GOLD}.dim_seller").count())

# COMMAND ----------

# MAGIC %md
# MAGIC ## dim_geography
# MAGIC
# MAGIC **Grain:** one row per distinct `zip_code_prefix`. The raw geolocation table has many
# MAGIC lat/lng points per prefix (individual address pings); this dimension collapses that to a
# MAGIC single representative centroid per prefix so it can be joined 1:1 onto customers/sellers.

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE TABLE {GOLD}.dim_geography AS

SELECT
    geolocation_zip_code_prefix AS zip_code_prefix,
    FIRST(geolocation_city) AS city,
    FIRST(geolocation_state) AS state,
    AVG(geolocation_lat) AS latitude,
    AVG(geolocation_lng) AS longitude

FROM {SILVER}.geolocation
GROUP BY geolocation_zip_code_prefix
""")

print("dim_geography rows:", spark.table(f"{GOLD}.dim_geography").count())

# COMMAND ----------

# MAGIC %md
# MAGIC ## fact_orders
# MAGIC
# MAGIC **Grain:** one row per order — a **periodic snapshot fact**, capturing the order's state as
# MAGIC of the last time this table was built. `date_key`/`customer_sk` are foreign keys into
# MAGIC `dim_date` and the customer *as they were at purchase time* (a genuine SCD2 lookup, not just
# MAGIC "the customer as they are today").

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE TABLE {GOLD}.fact_orders AS

SELECT
    o.order_id,
    CAST(DATE_FORMAT(o.order_purchase_timestamp, 'yyyyMMdd') AS INT) AS date_key,
    dc.customer_sk,
    o.order_status,
    o.order_purchase_timestamp,
    o.order_delivered_customer_date,
    o.delivery_days,
    o.delivery_delay_days,
    o.is_delivered,
    o.is_cancelled,
    o.is_late,
    o.delivery_performance

FROM {SILVER}.orders o
LEFT JOIN {SILVER}.customers c
    ON o.customer_id = c.customer_id
LEFT JOIN {GOLD}.dim_customer_scd2 dc
    -- point-in-time join: the dimension row that was valid AT the moment of purchase,
    -- not necessarily the customer's current row
    ON c.customer_id = dc.customer_id
    AND o.order_purchase_timestamp >= dc.valid_from
    AND (dc.valid_to IS NULL OR o.order_purchase_timestamp < dc.valid_to)
""")

print("fact_orders rows:", spark.table(f"{GOLD}.fact_orders").count())
print("Distinct order_ids:", spark.sql(f"SELECT COUNT(DISTINCT order_id) AS n FROM {GOLD}.fact_orders").collect()[0]["n"])

# COMMAND ----------

# MAGIC %md
# MAGIC ## fact_order_items
# MAGIC
# MAGIC **Grain:** one row per order-product line (`order_id` × `order_item_id`) — a
# MAGIC **transaction fact**, the finest grain in the model.

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE TABLE {GOLD}.fact_order_items AS

SELECT
    oi.order_id,
    oi.order_item_id,
    oi.product_id,
    oi.seller_id,
    CAST(DATE_FORMAT(o.order_purchase_timestamp, 'yyyyMMdd') AS INT) AS date_key,
    oi.price,
    oi.freight_value,
    oi.item_total_value

FROM {SILVER}.order_items oi
INNER JOIN {SILVER}.orders o
    ON oi.order_id = o.order_id
""")

print("fact_order_items rows:", spark.table(f"{GOLD}.fact_order_items").count())

# COMMAND ----------

# MAGIC %md
# MAGIC ## fact_payments
# MAGIC
# MAGIC **Grain:** one row per order-payment installment record (`order_id` × `payment_sequential`)
# MAGIC — a transaction fact.

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE TABLE {GOLD}.fact_payments AS

SELECT
    p.order_id,
    p.payment_sequential,
    CAST(DATE_FORMAT(o.order_purchase_timestamp, 'yyyyMMdd') AS INT) AS date_key,
    p.payment_type,
    p.payment_installments,
    p.payment_value

FROM {SILVER}.order_payments p
INNER JOIN {SILVER}.orders o
    ON p.order_id = o.order_id
""")

print("fact_payments rows:", spark.table(f"{GOLD}.fact_payments").count())

# COMMAND ----------

# MAGIC %md
# MAGIC ## fact_reviews
# MAGIC
# MAGIC **Grain:** one row per `review_id` — a transaction fact (an order can, rarely, receive more
# MAGIC than one review record).

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE TABLE {GOLD}.fact_reviews AS

SELECT
    r.review_id,
    r.order_id,
    CAST(DATE_FORMAT(o.order_purchase_timestamp, 'yyyyMMdd') AS INT) AS date_key,
    r.review_score,
    r.review_category,
    r.review_response_hours,
    CASE WHEN r.review_score <= 2 THEN true ELSE false END AS is_negative

FROM {SILVER}.order_reviews r
INNER JOIN {SILVER}.orders o
    ON r.order_id = o.order_id
""")

print("fact_reviews rows:", spark.table(f"{GOLD}.fact_reviews").count())

# COMMAND ----------

# MAGIC %md
# MAGIC ## fact_daily_seller_snapshot
# MAGIC
# MAGIC **Grain:** one row per seller × day — a **periodic snapshot fact**, distinct from
# MAGIC `fact_order_items` (transaction-grain). This is the table a "seller performance over time"
# MAGIC dashboard panel would query, instead of re-aggregating the transaction fact on every refresh.

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE TABLE {GOLD}.fact_daily_seller_snapshot AS

SELECT
    oi.seller_id,
    CAST(DATE_FORMAT(o.order_purchase_timestamp, 'yyyyMMdd') AS INT) AS date_key,
    DATE(o.order_purchase_timestamp) AS snapshot_date,
    COUNT(DISTINCT oi.order_id) AS orders,
    COUNT(*) AS items_sold,
    ROUND(SUM(oi.price), 2) AS revenue,
    ROUND(AVG(oi.price), 2) AS avg_item_price

FROM {SILVER}.order_items oi
INNER JOIN {SILVER}.orders o
    ON oi.order_id = o.order_id

GROUP BY oi.seller_id, CAST(DATE_FORMAT(o.order_purchase_timestamp, 'yyyyMMdd') AS INT),
         DATE(o.order_purchase_timestamp)
""")

print("fact_daily_seller_snapshot rows:", spark.table(f"{GOLD}.fact_daily_seller_snapshot").count())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Validate grain and referential integrity

# COMMAND ----------

print("=" * 70)
print("STAR SCHEMA VALIDATION")
print("=" * 70)

grain_checks = {
    "fact_orders": ("order_id",),
    "fact_order_items": ("order_id", "order_item_id"),
    "fact_payments": ("order_id", "payment_sequential"),
    "fact_reviews": ("review_id",),
}

for table, keys in grain_checks.items():
    total = spark.table(f"{GOLD}.{table}").count()
    distinct = spark.table(f"{GOLD}.{table}").select(*keys).distinct().count()
    status = "OK" if total == distinct else "GRAIN VIOLATION"
    print(f"{table:35} total={total:>8}  distinct_key={distinct:>8}  [{status}]")

# COMMAND ----------

orphan_items = spark.sql(f"""
    SELECT COUNT(*) AS n FROM {GOLD}.fact_order_items f
    LEFT ANTI JOIN {GOLD}.dim_product d ON f.product_id = d.product_id
""").collect()[0]["n"]

orphan_sellers = spark.sql(f"""
    SELECT COUNT(*) AS n FROM {GOLD}.fact_order_items f
    LEFT ANTI JOIN {GOLD}.dim_seller d ON f.seller_id = d.seller_id
""").collect()[0]["n"]

orphan_customers = spark.sql(f"""
    SELECT COUNT(*) AS n FROM {GOLD}.fact_orders f
    WHERE f.customer_sk IS NULL
""").collect()[0]["n"]

print(f"fact_order_items rows with no matching dim_product: {orphan_items}")
print(f"fact_order_items rows with no matching dim_seller: {orphan_sellers}")
print(f"fact_orders rows with no matching dim_customer_scd2 (point-in-time): {orphan_customers}")

# COMMAND ----------

spark.sql(f"SHOW TABLES IN {GOLD}").show(truncate=False)
