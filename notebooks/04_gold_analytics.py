# Databricks notebook source
# MAGIC %md
# MAGIC # 04 — Gold Analytics
# MAGIC
# MAGIC **Purpose:** Business-facing marts built on top of `orders_enriched` and the other Silver
# MAGIC tables. Each table answers a specific business question directly, without requiring the
# MAGIC consumer to understand the underlying raw data model.
# MAGIC
# MAGIC Source: `workspace.olist_lakeflow_silver` → Target: `workspace.olist_lakeflow_gold`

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


SILVER = f"{CATALOG}.olist_lakeflow_silver"
GOLD = f"{CATALOG}.olist_lakeflow_gold"

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {GOLD}")
spark.sql(f"SHOW TABLES IN {GOLD}").show(truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## gold_revenue — daily revenue
# MAGIC
# MAGIC **Grain:** one row per calendar day.

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE TABLE {GOLD}.revenue AS

SELECT
    DATE(order_purchase_timestamp) AS order_date,
    COUNT(DISTINCT order_id) AS total_orders,
    SUM(total_product_value) AS product_revenue,
    SUM(total_freight_value) AS freight_revenue,
    SUM(
        COALESCE(total_product_value, 0)
        + COALESCE(total_freight_value, 0)
    ) AS gross_revenue,
    AVG(total_payment_value) AS average_order_value,
    SUM(item_count) AS total_items

FROM {SILVER}.orders_enriched

GROUP BY DATE(order_purchase_timestamp)
ORDER BY order_date
""")

# COMMAND ----------

spark.sql(f"""
SELECT * FROM {GOLD}.revenue ORDER BY order_date LIMIT 20
""").show()

spark.sql(f"""
SELECT
    MIN(order_date) AS first_order_date,
    MAX(order_date) AS last_order_date,
    SUM(gross_revenue) AS total_revenue,
    SUM(total_orders) AS total_orders
FROM {GOLD}.revenue
""").show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## gold_delivery_performance — delivery performance by day and bucket
# MAGIC
# MAGIC **Grain:** one row per calendar day × delivery-performance bucket.

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE TABLE {GOLD}.delivery_performance AS

SELECT
    DATE(order_purchase_timestamp) AS order_date,

    CASE
        WHEN delivery_delay_days <= 0 THEN 'On Time'
        WHEN delivery_delay_days <= 7 THEN 'Slightly Late'
        WHEN delivery_delay_days <= 14 THEN 'Late'
        ELSE 'Very Late'
    END AS delivery_performance,

    COUNT(*) AS order_count,

    ROUND(
        COUNT(*) * 100.0 /
        SUM(COUNT(*)) OVER (PARTITION BY DATE(order_purchase_timestamp)),
        2
    ) AS percentage_of_orders,

    AVG(delivery_delay_days) AS average_delay_days,
    MIN(delivery_delay_days) AS minimum_delay_days,
    MAX(delivery_delay_days) AS maximum_delay_days

FROM {SILVER}.orders_enriched

GROUP BY
    DATE(order_purchase_timestamp),
    CASE
        WHEN delivery_delay_days <= 0 THEN 'On Time'
        WHEN delivery_delay_days <= 7 THEN 'Slightly Late'
        WHEN delivery_delay_days <= 14 THEN 'Late'
        ELSE 'Very Late'
    END

ORDER BY order_date, delivery_performance
""")

# COMMAND ----------

spark.sql(f"""
SELECT * FROM {GOLD}.delivery_performance ORDER BY order_date LIMIT 30
""").show(truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## gold_seller_performance — revenue and volume by seller
# MAGIC
# MAGIC **Grain:** one row per seller.

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE TABLE {GOLD}.seller_performance AS

SELECT
    oi.seller_id,
    s.seller_city,
    s.seller_state,
    COUNT(DISTINCT oi.order_id) AS total_orders,
    COUNT(*) AS total_items,
    COUNT(DISTINCT oi.product_id) AS unique_products,
    ROUND(SUM(oi.price), 2) AS product_revenue,
    ROUND(SUM(oi.freight_value), 2) AS freight_revenue,
    ROUND(SUM(oi.price + oi.freight_value), 2) AS gross_revenue,
    ROUND(AVG(oi.price), 2) AS average_item_price

FROM {SILVER}.order_items oi
LEFT JOIN {SILVER}.sellers s
    ON oi.seller_id = s.seller_id

GROUP BY oi.seller_id, s.seller_city, s.seller_state
""")

# COMMAND ----------

spark.sql(f"""
SELECT * FROM {GOLD}.seller_performance ORDER BY gross_revenue DESC LIMIT 20
""").show(truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## gold_review_analysis — review-score distribution over time
# MAGIC
# MAGIC **Grain:** one row per calendar day × review score.

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE TABLE {GOLD}.review_analysis AS

SELECT
    DATE(o.order_purchase_timestamp) AS order_date,
    r.review_score,
    COUNT(*) AS review_count,
    COUNT(DISTINCT r.order_id) AS reviewed_orders,
    ROUND(
        COUNT(*) * 100.0 /
        SUM(COUNT(*)) OVER (PARTITION BY DATE(o.order_purchase_timestamp)),
        2
    ) AS percentage_of_reviews

FROM {SILVER}.order_reviews r
INNER JOIN {SILVER}.orders o
    ON r.order_id = o.order_id

GROUP BY DATE(o.order_purchase_timestamp), r.review_score
ORDER BY order_date, review_score
""")

# COMMAND ----------

spark.sql(f"""
SELECT * FROM {GOLD}.review_analysis ORDER BY order_date, review_score LIMIT 30
""").show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## gold_category_performance — revenue and volume by product category
# MAGIC
# MAGIC **Grain:** one row per product category.

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE TABLE {GOLD}.category_performance AS

SELECT
    COALESCE(p.product_category_name, 'Unknown') AS product_category,
    COUNT(DISTINCT oi.order_id) AS total_orders,
    COUNT(*) AS total_items,
    COUNT(DISTINCT oi.product_id) AS unique_products,
    ROUND(SUM(oi.price), 2) AS product_revenue,
    ROUND(SUM(oi.freight_value), 2) AS freight_revenue,
    ROUND(SUM(oi.price + oi.freight_value), 2) AS gross_revenue,
    ROUND(AVG(oi.price), 2) AS average_item_price

FROM {SILVER}.order_items oi
LEFT JOIN {SILVER}.products p
    ON oi.product_id = p.product_id

GROUP BY COALESCE(p.product_category_name, 'Unknown')
ORDER BY gross_revenue DESC
""")

# COMMAND ----------

spark.sql(f"""
SELECT * FROM {GOLD}.category_performance ORDER BY gross_revenue DESC LIMIT 20
""").show(truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## gold_customer_rfm — Recency / Frequency / Monetary value per customer
# MAGIC
# MAGIC **Grain:** one row per `customer_unique_id`.
# MAGIC
# MAGIC Recency is measured against the last date present in the dataset (2018-10-17), since this
# MAGIC is a historical extract rather than a live feed.

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE TABLE {GOLD}.customer_rfm AS

SELECT
    customer_unique_id,
    MAX(order_purchase_timestamp) AS last_purchase_date,
    COUNT(DISTINCT order_id) AS frequency,
    ROUND(SUM(COALESCE(total_payment_value, 0)), 2) AS monetary_value,
    DATEDIFF(
        DATE('2018-10-17'),
        DATE(MAX(order_purchase_timestamp))
    ) AS recency_days

FROM {SILVER}.orders_enriched
GROUP BY customer_unique_id
""")

# COMMAND ----------

spark.sql(f"""
SELECT * FROM {GOLD}.customer_rfm ORDER BY monetary_value DESC LIMIT 20
""").show(truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Inventory check

# COMMAND ----------

spark.sql(f"SHOW TABLES IN {GOLD}").show(truncate=False)
