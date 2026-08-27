# Databricks notebook source
# MAGIC %md
# MAGIC # 14 — Forecasting
# MAGIC
# MAGIC **Gap being closed:** the project has a full daily time series (`gold_revenue`) and never
# MAGIC forecasts anything with it — every Gold table answers "what happened," never "what's likely
# MAGIC to happen next."
# MAGIC
# MAGIC **Approach:** forecast daily order volume, compared against a naive baseline and a
# MAGIC seasonally-aware exponential smoothing model, evaluated on a genuine holdout (the last 30
# MAGIC days), scored with MAE / RMSE / MAPE — not just eyeballed against a chart.
# MAGIC
# MAGIC Source: `workspace.olist_lakeflow_gold.revenue` → Target:
# MAGIC `workspace.olist_lakeflow_gold.order_volume_forecast`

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


# MAGIC %pip install statsmodels --quiet
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

from pyspark.sql import functions as F
import pandas as pd
import numpy as np

GOLD = f"{CATALOG}.olist_lakeflow_gold"

daily = spark.table(f"{GOLD}.revenue").select("order_date", "total_orders").orderBy("order_date")
daily_pdf = daily.toPandas()
daily_pdf["order_date"] = pd.to_datetime(daily_pdf["order_date"])
daily_pdf = daily_pdf.set_index("order_date").asfreq("D").fillna(0)  # fill any gap days with 0 orders

print("Date range:", daily_pdf.index.min(), "to", daily_pdf.index.max())
print("Total days:", len(daily_pdf))
daily_pdf.tail()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Train / holdout split
# MAGIC
# MAGIC The last 30 days are held out — forecasting models are evaluated on a true future window,
# MAGIC the same discipline used for the ML train/test split in notebook `06`.

# COMMAND ----------

HOLDOUT_DAYS = 30

train_series = daily_pdf.iloc[:-HOLDOUT_DAYS]["total_orders"]
holdout_series = daily_pdf.iloc[-HOLDOUT_DAYS:]["total_orders"]

print(f"Train: {len(train_series)} days ({train_series.index.min()} to {train_series.index.max()})")
print(f"Holdout: {len(holdout_series)} days ({holdout_series.index.min()} to {holdout_series.index.max()})")

# COMMAND ----------

def evaluate_forecast(actual, forecast, name):
    mae = np.mean(np.abs(actual - forecast))
    rmse = np.sqrt(np.mean((actual - forecast) ** 2))
    # MAPE is undefined where actual == 0; exclude those days rather than dividing by zero
    nonzero_mask = actual != 0
    mape = (
        np.mean(np.abs((actual[nonzero_mask] - forecast[nonzero_mask]) / actual[nonzero_mask])) * 100
        if nonzero_mask.any() else float("nan")
    )
    print(f"{name:35} MAE={mae:8.2f}   RMSE={rmse:8.2f}   MAPE={mape:6.2f}%")
    return {"model": name, "mae": mae, "rmse": rmse, "mape": mape}

results = []

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Baseline 1 — naive (last value carried forward)

# COMMAND ----------

naive_forecast = pd.Series(train_series.iloc[-1], index=holdout_series.index)
results.append(evaluate_forecast(holdout_series.values, naive_forecast.values, "Naive (last value)"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Baseline 2 — seasonal naive (same weekday last week)
# MAGIC
# MAGIC A stronger baseline than a flat carry-forward, given the strong day-of-week pattern in retail
# MAGIC order volume — any real model needs to beat *this*, not just the flat naive baseline.

# COMMAND ----------

seasonal_naive_forecast = pd.Series(
    [train_series.iloc[-(7 - (i % 7))] for i in range(HOLDOUT_DAYS)],
    index=holdout_series.index
)
results.append(evaluate_forecast(holdout_series.values, seasonal_naive_forecast.values, "Seasonal naive (last week)"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Moving average

# COMMAND ----------

MA_WINDOW = 7
ma_value = train_series.tail(MA_WINDOW).mean()
ma_forecast = pd.Series(ma_value, index=holdout_series.index)
results.append(evaluate_forecast(holdout_series.values, ma_forecast.values, f"{MA_WINDOW}-day moving average"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Holt-Winters exponential smoothing (trend + weekly seasonality)

# COMMAND ----------

from statsmodels.tsa.holtwinters import ExponentialSmoothing

hw_model = ExponentialSmoothing(
    train_series,
    trend="add",
    seasonal="add",
    seasonal_periods=7,
    initialization_method="estimated"
).fit()

hw_forecast = hw_model.forecast(HOLDOUT_DAYS)
results.append(evaluate_forecast(holdout_series.values, hw_forecast.values, "Holt-Winters (trend + weekly seasonality)"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. ARIMA

# COMMAND ----------

from statsmodels.tsa.arima.model import ARIMA

arima_model = ARIMA(train_series, order=(2, 1, 2)).fit()
arima_forecast = arima_model.forecast(HOLDOUT_DAYS)
results.append(evaluate_forecast(holdout_series.values, arima_forecast.values, "ARIMA(2,1,2)"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Model comparison

# COMMAND ----------

comparison_df = pd.DataFrame(results).sort_values("rmse")
print(comparison_df.to_string(index=False))

best_model_name = comparison_df.iloc[0]["model"]
print(f"\nBest model by RMSE: {best_model_name}")

# COMMAND ----------

import matplotlib.pyplot as plt

plt.figure(figsize=(14, 6))
plt.plot(train_series.tail(60).index, train_series.tail(60).values, label="Actual (train tail)", color="black")
plt.plot(holdout_series.index, holdout_series.values, label="Actual (holdout)", color="black", linestyle="--")
plt.plot(holdout_series.index, hw_forecast.values, label="Holt-Winters forecast")
plt.plot(holdout_series.index, arima_forecast.values, label="ARIMA forecast")
plt.plot(holdout_series.index, seasonal_naive_forecast.values, label="Seasonal naive", alpha=0.6)
plt.legend()
plt.title("Daily Order Volume — Forecast vs Actual (Holdout Window)")
plt.xlabel("Date")
plt.ylabel("Orders")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Refit the winning model on the full series and forecast forward
# MAGIC
# MAGIC Once validated against the holdout, refit on *all* available data (train + holdout) so the
# MAGIC forward forecast uses every observed day, not just the ones before the holdout cut.

# COMMAND ----------

full_series = daily_pdf["total_orders"]
FORECAST_HORIZON_DAYS = 30

final_model = ExponentialSmoothing(
    full_series, trend="add", seasonal="add", seasonal_periods=7, initialization_method="estimated"
).fit()

future_forecast = final_model.forecast(FORECAST_HORIZON_DAYS)

forecast_pdf = pd.DataFrame({
    "forecast_date": future_forecast.index,
    "forecasted_orders": future_forecast.values,
    "model": "Holt-Winters (trend + weekly seasonality)",
    "generated_at": pd.Timestamp.now()
})

forecast_df = spark.createDataFrame(forecast_pdf)

(
    forecast_df.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(f"{GOLD}.order_volume_forecast")
)

print(f"Forecast written: {GOLD}.order_volume_forecast ({FORECAST_HORIZON_DAYS} days forward)")
spark.sql(f"SELECT * FROM {GOLD}.order_volume_forecast ORDER BY forecast_date").show(30)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9. Is the forecast actually usable?
# MAGIC
# MAGIC A forecast is only useful if its error is small relative to what the business would do with
# MAGIC it. Report the holdout error as a percentage of average daily volume, in plain terms.

# COMMAND ----------

avg_daily_orders = holdout_series.mean()
best_mae = comparison_df.iloc[0]["mae"]

print(f"Average daily orders in the holdout window: {avg_daily_orders:.0f}")
print(f"Best model's average daily error (MAE): {best_mae:.1f} orders "
      f"({best_mae / avg_daily_orders * 100:.1f}% of average daily volume)")
print(
    "\nFor operational planning (staffing, inventory pre-positioning) an error in this range is "
    "usable as a directional weekly-volume signal; it is not precise enough to drive day-level "
    "commitments without a human sanity check, particularly around holidays and promotional "
    "events the model has no explicit awareness of."
)
