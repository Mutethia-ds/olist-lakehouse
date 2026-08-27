# Databricks notebook source
# MAGIC %md
# MAGIC # 18 — Geospatial Analysis
# MAGIC
# MAGIC **Gap being closed:** `dim_geography` (notebook 10) is built but nothing actually consumes
# MAGIC customer/seller coordinates. This notebook does: real distance calculations (Haversine, not a
# MAGIC zip-code-prefix proxy), delivery performance by distance band, seller density, and regional
# MAGIC demand — the geospatial analysis the raw geolocation data was always capable of supporting.
# MAGIC
# MAGIC Source: `workspace.olist_lakeflow_gold.dim_geography`, `orders_enriched`, `order_items` →
# MAGIC Target: `workspace.olist_lakeflow_gold.delivery_distance_analysis`, `regional_demand`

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
import math

SILVER = f"{CATALOG}.olist_lakeflow_silver"
GOLD = f"{CATALOG}.olist_lakeflow_gold"

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Haversine distance between customer and seller
# MAGIC
# MAGIC The great-circle distance in kilometers between two lat/lng points — the actual geometry, not
# MAGIC a same-state/different-state proxy.

# COMMAND ----------

def haversine_km(lat1, lon1, lat2, lon2):
    if lat1 is None or lon1 is None or lat2 is None or lon2 is None:
        return None
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

haversine_udf = F.udf(haversine_km, "double")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Build the order-level distance table
# MAGIC
# MAGIC A spatial join: each order's customer zip prefix and each item's seller zip prefix, both
# MAGIC resolved to coordinates via `dim_geography`, distance computed per order-seller pair.

# COMMAND ----------

order_customer_geo = spark.sql(f"""
    SELECT
        oe.order_id,
        oe.delivery_delay_days,
        oe.customer_state,
        c.customer_zip_code_prefix,
        cg.latitude AS customer_lat,
        cg.longitude AS customer_lng
    FROM {SILVER}.orders_enriched oe
    INNER JOIN {SILVER}.customers c ON oe.customer_id = c.customer_id
    LEFT JOIN {GOLD}.dim_geography cg ON c.customer_zip_code_prefix = cg.zip_code_prefix
""")

order_seller_geo = spark.sql(f"""
    SELECT
        oi.order_id,
        oi.seller_id,
        s.seller_zip_code_prefix,
        sg.latitude AS seller_lat,
        sg.longitude AS seller_lng
    FROM {SILVER}.order_items oi
    INNER JOIN {SILVER}.sellers s ON oi.seller_id = s.seller_id
    LEFT JOIN {GOLD}.dim_geography sg ON s.seller_zip_code_prefix = sg.zip_code_prefix
""").dropDuplicates(["order_id", "seller_id"])

delivery_distance = (
    order_customer_geo
    .join(order_seller_geo, on="order_id", how="inner")
    .withColumn(
        "distance_km",
        haversine_udf(F.col("customer_lat"), F.col("customer_lng"), F.col("seller_lat"), F.col("seller_lng"))
    )
    .filter(F.col("distance_km").isNotNull())
)

print("Order-seller pairs with resolvable distance:", delivery_distance.count())
delivery_distance.select("order_id", "customer_state", "distance_km", "delivery_delay_days").show(10)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Delivery performance by distance band

# COMMAND ----------

distance_bands = delivery_distance.withColumn(
    "distance_band",
    F.when(F.col("distance_km") < 50, "0-50km (local)")
     .when(F.col("distance_km") < 200, "50-200km (regional)")
     .when(F.col("distance_km") < 500, "200-500km (state)")
     .when(F.col("distance_km") < 1500, "500-1500km (multi-state)")
     .otherwise("1500km+ (cross-country)")
)

distance_band_summary = distance_bands.groupBy("distance_band").agg(
    F.count("*").alias("orders"),
    F.round(F.avg("distance_km"), 0).alias("avg_distance_km"),
    F.round(F.avg("delivery_delay_days"), 2).alias("avg_delay_days"),
    F.round(F.avg(F.when(F.col("delivery_delay_days") > 0, 1).otherwise(0)) * 100, 1).alias("pct_late")
).orderBy("avg_distance_km")

distance_band_summary.show(truncate=False)

# COMMAND ----------

import matplotlib.pyplot as plt

band_pdf = distance_band_summary.toPandas()

fig, ax1 = plt.subplots(figsize=(10, 6))
ax1.bar(band_pdf["distance_band"], band_pdf["orders"], alpha=0.4, color="steelblue", label="Orders")
ax1.set_ylabel("Order count")
ax1.tick_params(axis="x", rotation=30)

ax2 = ax1.twinx()
ax2.plot(band_pdf["distance_band"], band_pdf["pct_late"], color="firebrick", marker="o", label="% Late")
ax2.set_ylabel("% of orders late")

fig.suptitle("Delivery Lateness vs. Customer-Seller Distance")
fig.tight_layout()
plt.show()

# COMMAND ----------

correlation = delivery_distance.stat.corr("distance_km", "delivery_delay_days")
print(f"Correlation between distance and delivery delay: {correlation:.4f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Seller density by state

# COMMAND ----------

seller_density = spark.sql(f"""
    SELECT
        seller_state,
        COUNT(DISTINCT seller_id) AS seller_count
    FROM {SILVER}.sellers
    GROUP BY seller_state
    ORDER BY seller_count DESC
""")

seller_density.show(30)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Regional demand — orders and revenue by customer state, with average shipping distance

# COMMAND ----------

regional_demand = spark.sql(f"""
    SELECT
        oe.customer_state,
        COUNT(DISTINCT oe.order_id) AS total_orders,
        ROUND(SUM(oe.total_payment_value), 2) AS total_revenue,
        ROUND(AVG(oe.delivery_delay_days), 2) AS avg_delivery_delay
    FROM {SILVER}.orders_enriched oe
    GROUP BY oe.customer_state
""")

avg_distance_by_state = (
    delivery_distance.groupBy("customer_state")
    .agg(F.round(F.avg("distance_km"), 0).alias("avg_shipping_distance_km"))
)

regional_demand_full = (
    regional_demand
    .join(avg_distance_by_state, on="customer_state", how="left")
    .orderBy(F.desc("total_revenue"))
)

regional_demand_full.show(30, truncate=False)

# COMMAND ----------

(
    delivery_distance.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(f"{GOLD}.delivery_distance_analysis")
)

(
    regional_demand_full.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(f"{GOLD}.regional_demand")
)

print(f"Written: {GOLD}.delivery_distance_analysis, {GOLD}.regional_demand")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Headline finding

# COMMAND ----------

if correlation > 0.1:
    print(f"Distance and delivery delay are positively correlated (r={correlation:.3f}) — cross-country")
    print("shipments are a genuine operational risk factor, not just a perception issue. Combined with")
    print("notebook 15's causal analysis, this supports prioritizing carrier/logistics improvements for")
    print("long-distance lanes specifically, rather than a uniform delivery-speed initiative.")
else:
    print(f"Distance shows only a weak correlation with delivery delay (r={correlation:.3f}) in this data —")
    print("delays appear to be driven more by seller/carrier factors than by raw geographic distance.")
