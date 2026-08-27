# Databricks notebook source
# MAGIC %md
# MAGIC # 08 — Validation & Business Queries
# MAGIC
# MAGIC **Purpose:** the final quality-control pass before this data is handed to the business —
# MAGIC and the same queries a Genie space / AI-BI dashboard would be configured to answer.
# MAGIC
# MAGIC Everything here reads from `$catalog.olist_lakeflow_ml.negative_review_predictions` and
# MAGIC its two summary tables, built in `07_ml_predictions`.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 0. Environment configuration
# MAGIC
# MAGIC The catalog is a job/notebook parameter. Because every query below is a `%sql` cell rather
# MAGIC than Python, the widget value is referenced with Databricks' SQL widget-substitution syntax
# MAGIC (`$catalog`) instead of an f-string.

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace", "Catalog")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Overall negative-review rate
# MAGIC
# MAGIC Sanity check against the labeled population only (`target IS NOT NULL`).

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     COUNT(*) AS total_orders,
# MAGIC     SUM(CASE WHEN target = 1 THEN 1 ELSE 0 END) AS negative_reviews,
# MAGIC     ROUND(AVG(target) * 100, 2) AS negative_review_rate
# MAGIC FROM $catalog.olist_lakeflow_ml.negative_review_predictions
# MAGIC WHERE target IS NOT NULL;

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Risk category vs. actual outcome
# MAGIC
# MAGIC If the model is doing its job, `avg_predicted_probability` and `actual_negative_review_rate`
# MAGIC should rise together across High → Medium → Low.

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     risk_category,
# MAGIC     COUNT(*) AS orders,
# MAGIC     ROUND(AVG(negative_review_probability) * 100, 2) AS avg_predicted_probability,
# MAGIC     ROUND(AVG(target) * 100, 2) AS actual_negative_review_rate
# MAGIC FROM $catalog.olist_lakeflow_ml.negative_review_predictions
# MAGIC WHERE target IS NOT NULL
# MAGIC GROUP BY risk_category
# MAGIC ORDER BY avg_predicted_probability DESC;

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Confusion matrix at the chosen operating threshold

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     SUM(CASE WHEN predicted_negative_review = 1 AND target = 1 THEN 1 ELSE 0 END) AS TP,
# MAGIC     SUM(CASE WHEN predicted_negative_review = 0 AND target = 0 THEN 1 ELSE 0 END) AS TN,
# MAGIC     SUM(CASE WHEN predicted_negative_review = 1 AND target = 0 THEN 1 ELSE 0 END) AS FP,
# MAGIC     SUM(CASE WHEN predicted_negative_review = 0 AND target = 1 THEN 1 ELSE 0 END) AS FN
# MAGIC FROM $catalog.olist_lakeflow_ml.negative_review_predictions
# MAGIC WHERE target IS NOT NULL;

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Risk by state
# MAGIC
# MAGIC Restricted to states with at least 100 orders so the rates aren't dominated by noise from
# MAGIC tiny states.

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     customer_state,
# MAGIC     total_orders,
# MAGIC     high_risk_orders,
# MAGIC     medium_risk_orders,
# MAGIC     ROUND(high_risk_orders * 100.0 / total_orders, 2) AS high_risk_rate,
# MAGIC     avg_negative_review_probability,
# MAGIC     actual_negative_review_rate
# MAGIC FROM $catalog.olist_lakeflow_ml.state_review_risk
# MAGIC WHERE total_orders >= 100
# MAGIC ORDER BY actual_negative_review_rate DESC;

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Risk by payment type

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     primary_payment_type,
# MAGIC     total_orders,
# MAGIC     high_risk_orders,
# MAGIC     avg_negative_review_probability,
# MAGIC     actual_negative_review_rate
# MAGIC FROM $catalog.olist_lakeflow_ml.payment_review_risk
# MAGIC WHERE total_orders >= 100
# MAGIC ORDER BY actual_negative_review_rate DESC;

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Highest-risk open orders
# MAGIC
# MAGIC The list an operations team would actually work from: current high-risk orders, ranked by
# MAGIC probability, with enough context (state, payment type, freight ratio) to triage.

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     order_id,
# MAGIC     customer_state,
# MAGIC     primary_payment_type,
# MAGIC     total_payment_value,
# MAGIC     total_freight_value,
# MAGIC     freight_ratio,
# MAGIC     negative_review_probability,
# MAGIC     risk_category
# MAGIC FROM $catalog.olist_lakeflow_ml.negative_review_predictions
# MAGIC WHERE risk_category = 'High Risk'
# MAGIC ORDER BY negative_review_probability DESC
# MAGIC LIMIT 20;

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Cross-schema referential checks
# MAGIC
# MAGIC Confirm the ML gold table hasn't drifted from the Silver/Gold tables it was built from —
# MAGIC every scored order should still exist in `orders_enriched`, and row counts should match the
# MAGIC underlying order population.

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     (SELECT COUNT(*) FROM $catalog.olist_lakeflow_silver.orders_enriched) AS silver_orders,
# MAGIC     (SELECT COUNT(*) FROM $catalog.olist_lakeflow_ml.negative_review_predictions) AS scored_orders,
# MAGIC     (
# MAGIC         SELECT COUNT(*)
# MAGIC         FROM $catalog.olist_lakeflow_ml.negative_review_predictions p
# MAGIC         LEFT ANTI JOIN $catalog.olist_lakeflow_silver.orders_enriched o
# MAGIC             ON p.order_id = o.order_id
# MAGIC     ) AS orphan_predictions;
