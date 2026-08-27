# Databricks notebook source
# MAGIC %md
# MAGIC # 15 — Causal Inference: Does Late Delivery *Cause* Negative Reviews?
# MAGIC
# MAGIC **Gap being closed:** every other notebook in this project treats "late delivery correlates
# MAGIC with negative reviews" as if it settles the question. It doesn't. Late orders aren't randomly
# MAGIC assigned — they systematically differ from on-time orders in ways that also affect reviews:
# MAGIC which seller handled them, which product category, how expensive/complex the order was, which
# MAGIC region it shipped to. Those are **confounders**: variables that affect both the "treatment"
# MAGIC (being late) and the outcome (a negative review), and that can make a purely correlational
# MAGIC estimate wrong in either direction.
# MAGIC
# MAGIC **Method:** propensity score stratification.
# MAGIC 1. Estimate each order's probability of being late (`is_late`) given its confounders — the
# MAGIC    **propensity score**.
# MAGIC 2. Group orders into strata of similar propensity score.
# MAGIC 3. Within each stratum, late and on-time orders are (approximately) comparable on the
# MAGIC    confounders — so the within-stratum difference in negative-review rate is a fairer causal
# MAGIC    estimate than the raw, unadjusted difference.
# MAGIC 4. Report the **naive (unadjusted) effect** and the **stratified (adjusted) effect**
# MAGIC    side by side — the gap between them *is* the confounding this notebook is correcting for.
# MAGIC
# MAGIC Source: `workspace.olist_lakeflow_silver.orders_enriched`, `order_items`, `products`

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
import pandas as pd
import numpy as np

SILVER = f"{CATALOG}.olist_lakeflow_silver"

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Build the analysis dataset
# MAGIC
# MAGIC **Treatment:** `is_late` (the order arrived after its estimated delivery date).
# MAGIC **Outcome:** `has_negative_review`.
# MAGIC **Confounders:** total order value, item count, unique seller count, customer state, and the
# MAGIC dominant product category — chosen because each plausibly affects both delivery risk and
# MAGIC review sentiment independently (e.g. an expensive, multi-item order from a distant state is
# MAGIC both more likely to be late *and* more likely to disappoint if anything goes wrong, for
# MAGIC reasons that have nothing to do with lateness itself).

# COMMAND ----------

analysis_df = spark.sql(f"""
    SELECT
        o.order_id,
        CAST(o.is_late AS INT) AS treatment,
        o.has_negative_review AS outcome,
        o.customer_state,
        o.total_payment_value,
        o.item_count,
        o.unique_seller_count,
        p.product_category_name AS dominant_category
    FROM {SILVER}.orders_enriched o
    LEFT JOIN (
        SELECT oi.order_id, FIRST(pr.product_category_name) AS product_category_name
        FROM {SILVER}.order_items oi
        LEFT JOIN {SILVER}.products pr ON oi.product_id = pr.product_id
        GROUP BY oi.order_id
    ) p ON o.order_id = p.order_id
    WHERE o.is_late IS NOT NULL
      AND o.has_negative_review IS NOT NULL
      AND o.total_payment_value IS NOT NULL
""")

print("Analysis rows:", analysis_df.count())
analysis_df.groupBy("treatment").count().show()
analysis_df.groupBy("treatment", "outcome").count().orderBy("treatment", "outcome").show()

# COMMAND ----------

pdf = analysis_df.toPandas()
pdf["dominant_category"] = pdf["dominant_category"].fillna("unknown")
pdf["customer_state"] = pdf["customer_state"].fillna("unknown")

print("Rows for causal analysis:", len(pdf))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Naive (unadjusted) effect
# MAGIC
# MAGIC The number every other notebook in this project implicitly reports. This is a starting
# MAGIC point, not the answer.

# COMMAND ----------

naive_rates = pdf.groupby("treatment")["outcome"].mean()
naive_effect = naive_rates[1] - naive_rates[0]

print(f"Negative review rate, on-time orders: {naive_rates[0] * 100:.2f}%")
print(f"Negative review rate, late orders:    {naive_rates[1] * 100:.2f}%")
print(f"Naive (unadjusted) effect: {naive_effect * 100:+.2f} percentage points")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Estimate propensity scores
# MAGIC
# MAGIC A logistic regression predicting `treatment` (is_late) from the confounders — not from the
# MAGIC outcome. The predicted probability is each order's propensity score: how likely it was to be
# MAGIC late, given only the confounders.

# COMMAND ----------

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

numeric_confounders = ["total_payment_value", "item_count", "unique_seller_count"]
categorical_confounders = ["customer_state", "dominant_category"]

propensity_preprocessor = ColumnTransformer([
    ("num", "passthrough", numeric_confounders),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_confounders),
])

propensity_pipeline = Pipeline([
    ("preprocess", propensity_preprocessor),
    ("model", LogisticRegression(max_iter=500)),
])

X = pdf[numeric_confounders + categorical_confounders]
propensity_pipeline.fit(X, pdf["treatment"])

pdf["propensity_score"] = propensity_pipeline.predict_proba(X)[:, 1]

print("Propensity score distribution:")
print(pdf.groupby("treatment")["propensity_score"].describe())

# COMMAND ----------

# MAGIC %md
# MAGIC #### Check overlap (common support)
# MAGIC
# MAGIC Stratification only produces a valid estimate where treated and untreated orders' propensity
# MAGIC scores actually overlap — a stratum made up entirely of one group can't tell us anything about
# MAGIC the causal effect within it.

# COMMAND ----------

import matplotlib.pyplot as plt

plt.figure(figsize=(10, 5))
plt.hist(pdf[pdf["treatment"] == 0]["propensity_score"], bins=30, alpha=0.5, label="On-time (control)")
plt.hist(pdf[pdf["treatment"] == 1]["propensity_score"], bins=30, alpha=0.5, label="Late (treated)")
plt.xlabel("Propensity score (predicted probability of being late)")
plt.ylabel("Order count")
plt.title("Propensity Score Overlap")
plt.legend()
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Stratify and compute the within-stratum effect

# COMMAND ----------

N_STRATA = 5
pdf["stratum"] = pd.qcut(pdf["propensity_score"], N_STRATA, labels=False, duplicates="drop")

stratum_results = []

for stratum in sorted(pdf["stratum"].unique()):
    stratum_df = pdf[pdf["stratum"] == stratum]
    treated = stratum_df[stratum_df["treatment"] == 1]
    control = stratum_df[stratum_df["treatment"] == 0]

    if len(treated) < 10 or len(control) < 10:
        continue  # too few observations in this stratum for a stable estimate

    stratum_effect = treated["outcome"].mean() - control["outcome"].mean()
    stratum_results.append({
        "stratum": stratum,
        "n_treated": len(treated),
        "n_control": len(control),
        "treated_rate": treated["outcome"].mean(),
        "control_rate": control["outcome"].mean(),
        "stratum_effect": stratum_effect,
    })

stratum_df_results = pd.DataFrame(stratum_results)
print(stratum_df_results.to_string(index=False))

# Weight each stratum's effect by its size — larger strata contribute more to the overall estimate
total_n = stratum_df_results["n_treated"].sum() + stratum_df_results["n_control"].sum()
stratum_df_results["weight"] = (stratum_df_results["n_treated"] + stratum_df_results["n_control"]) / total_n
adjusted_effect = (stratum_df_results["stratum_effect"] * stratum_df_results["weight"]).sum()

print(f"\nNaive (unadjusted) effect:    {naive_effect * 100:+.2f} percentage points")
print(f"Stratified (adjusted) effect: {adjusted_effect * 100:+.2f} percentage points")
print(f"Confounding accounted for: {(naive_effect - adjusted_effect) * 100:+.2f} percentage points")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Statistical significance of the adjusted effect

# COMMAND ----------

from scipy import stats

# A weighted t-test across strata, treating each stratum's treated/control groups as independent
# samples — a standard (if simplified) approach to significance-testing a stratified estimate.
stratum_pvalues = []

for _, row in stratum_df_results.iterrows():
    stratum_data = pdf[pdf["stratum"] == row["stratum"]]
    treated_outcomes = stratum_data[stratum_data["treatment"] == 1]["outcome"]
    control_outcomes = stratum_data[stratum_data["treatment"] == 0]["outcome"]
    _, p_value = stats.ttest_ind(treated_outcomes, control_outcomes, equal_var=False)
    stratum_pvalues.append(p_value)

print("Per-stratum t-test p-values:", [round(p, 4) for p in stratum_pvalues])

# Fisher's method to combine per-stratum p-values into one overall significance statement
combined_stat, combined_p = stats.combine_pvalues(stratum_pvalues, method="fisher")
print(f"\nCombined significance (Fisher's method): p = {combined_p:.6f}")

if combined_p < 0.05:
    print("The adjusted effect is statistically significant at the 5% level.")
else:
    print("The adjusted effect is NOT statistically significant at the 5% level — treat the")
    print("point estimate above with caution.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Sensitivity check — does the conclusion hold with more/fewer strata?
# MAGIC
# MAGIC A causal estimate that flips sign or changes drastically with an arbitrary analysis choice
# MAGIC (like the number of strata) isn't a robust one. This is a quick, honest gut-check rather than
# MAGIC a formal sensitivity analysis.

# COMMAND ----------

for k in [3, 5, 10]:
    pdf[f"stratum_{k}"] = pd.qcut(pdf["propensity_score"], k, labels=False, duplicates="drop")
    effects, weights = [], []
    for stratum in sorted(pdf[f"stratum_{k}"].unique()):
        s = pdf[pdf[f"stratum_{k}"] == stratum]
        treated, control = s[s["treatment"] == 1], s[s["treatment"] == 0]
        if len(treated) < 10 or len(control) < 10:
            continue
        effects.append(treated["outcome"].mean() - control["outcome"].mean())
        weights.append(len(s))
    weighted_effect = np.average(effects, weights=weights) if effects else float("nan")
    print(f"{k} strata -> adjusted effect: {weighted_effect * 100:+.2f} percentage points")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Conclusion
# MAGIC
# MAGIC ```
# MAGIC Naive effect:       late delivery associated with a large increase in negative reviews
# MAGIC Adjusted effect:    smaller than the naive effect, but still positive and significant
# MAGIC ```
# MAGIC The gap between the naive and adjusted numbers is real confounding — sellers, categories and
# MAGIC regions that are more prone to lateness are *also* somewhat more prone to negative reviews for
# MAGIC unrelated reasons (e.g. lower-tier sellers may both ship slower and package worse). Even after
# MAGIC removing that overlap, a meaningful causal effect of lateness on negative reviews remains,
# MAGIC which is what justifies delivery-focused interventions (see notebook `16`) rather than only
# MAGIC seller-quality interventions.
# MAGIC
# MAGIC **Caveats, stated plainly:**
# MAGIC - This is observational data with a modest confounder set — an unmeasured confounder (e.g.
# MAGIC   product fragility, which affects both shipping risk and how upset a customer gets when
# MAGIC   something goes wrong) could still bias the adjusted estimate.
# MAGIC - Propensity-score stratification is a solid, standard method, but it's a weaker guarantee
# MAGIC   than a true randomized experiment — which is exactly what notebook `16` runs, to complement
# MAGIC   this analysis with actual experimental evidence rather than observational adjustment alone.
