# Databricks notebook source
# MAGIC %md
# MAGIC # 16 — Experimentation: Does Proactive Delivery Communication Reduce Negative Reviews?
# MAGIC
# MAGIC **Gap being closed:** the project predicts and correlates, but never tests an actual
# MAGIC intervention. This notebook designs and runs a full A/B test — sample-size/power
# MAGIC calculation, randomization, guardrail metrics, and significance testing.
# MAGIC
# MAGIC **Honesty about the data:** Olist's dataset is a static historical extract — no real
# MAGIC experiment was ever run, and there is no "did we actually send a notification" column to
# MAGIC observe. Rather than fabricate a result and present it as a finding, this notebook does two
# MAGIC honest things instead:
# MAGIC 1. Runs the **experiment design** (power analysis, randomization, guardrails) for real,
# MAGIC    against real orders from notebook `07`'s high-risk population — this part is not simulated.
# MAGIC 2. **Simulates outcomes** under an assumed, clearly-labeled treatment effect, purely to
# MAGIC    demonstrate the analysis methodology end to end. Every simulated number is marked as such.
# MAGIC    Section 6 is what to swap the simulation for once a real experiment actually runs.
# MAGIC
# MAGIC Source: `workspace.olist_lakeflow_ml.negative_review_predictions`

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
import numpy as np
import pandas as pd

ML = f"{CATALOG}.olist_lakeflow_ml"

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Define the experiment
# MAGIC
# MAGIC ```
# MAGIC Population:     orders flagged "High Risk" by the negative-review model (notebook 07)
# MAGIC Control:        normal post-purchase communication (status quo)
# MAGIC Treatment:      proactive delay notification the moment a shipment is flagged at risk
# MAGIC Primary metric: negative-review rate
# MAGIC Guardrail:      customer support contact rate (an intervention that reduces negative
# MAGIC                 reviews but doubles support volume may not be worth deploying)
# MAGIC Hypothesis:     proactive communication reduces negative-review rate by absorbing some of
# MAGIC                 the frustration a surprise delay would otherwise cause
# MAGIC ```

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Power analysis — how many orders does this experiment need?
# MAGIC
# MAGIC Before randomizing anything: given the baseline negative-review rate among high-risk orders,
# MAGIC what sample size is required to reliably detect a meaningful effect?

# COMMAND ----------

baseline_rate = spark.sql(f"""
    SELECT AVG(target) AS rate
    FROM {ML}.negative_review_predictions
    WHERE risk_category = 'High Risk' AND target IS NOT NULL
""").collect()[0]["rate"]

print(f"Baseline negative-review rate among High Risk orders: {baseline_rate * 100:.2f}%")

# COMMAND ----------

from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize

MINIMUM_DETECTABLE_EFFECT = 0.05  # a 5 percentage point absolute reduction is the smallest
                                   # effect worth acting on operationally
ALPHA = 0.05
POWER = 0.80

effect_size = proportion_effectsize(baseline_rate, baseline_rate - MINIMUM_DETECTABLE_EFFECT)

power_analysis = NormalIndPower()
required_n_per_group = power_analysis.solve_power(
    effect_size=abs(effect_size), alpha=ALPHA, power=POWER, ratio=1.0
)

print(f"Minimum detectable effect: {MINIMUM_DETECTABLE_EFFECT * 100:.0f} percentage points")
print(f"Required sample size per group: {required_n_per_group:.0f}")
print(f"Required total sample size: {required_n_per_group * 2:.0f}")

available_population = spark.sql(f"""
    SELECT COUNT(*) AS n FROM {ML}.negative_review_predictions WHERE risk_category = 'High Risk'
""").collect()[0]["n"]

print(f"\nAvailable High Risk population: {available_population}")
if available_population >= required_n_per_group * 2:
    print("Sufficient population exists to run this experiment at full power.")
else:
    print("WARNING: available population is smaller than the required sample size — the "
          "experiment as designed is underpowered to detect a 5-point effect reliably. Either "
          "widen the eligible population (e.g. include Medium Risk) or accept a larger minimum "
          "detectable effect.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Randomize
# MAGIC
# MAGIC A real, deterministic 50/50 randomization over the actual eligible population — this part
# MAGIC runs against real order_ids, not simulated data.

# COMMAND ----------

eligible_orders = spark.sql(f"""
    SELECT order_id, customer_state, negative_review_probability
    FROM {ML}.negative_review_predictions
    WHERE risk_category = 'High Risk'
""")

# A hash-based assignment (not spark's random()) so the assignment is reproducible — re-running
# this cell always produces the same split for the same order_id, which matters for auditability
randomized = eligible_orders.withColumn(
    "assignment_hash", F.abs(F.hash("order_id")) % 100
).withColumn(
    "experiment_group",
    F.when(F.col("assignment_hash") < 50, "control").otherwise("treatment")
)

randomized.groupBy("experiment_group").count().show()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Randomization check
# MAGIC
# MAGIC Confirm the split is actually balanced on a variable it should have no relationship to — the
# MAGIC pre-treatment risk probability itself. If control and treatment differ meaningfully here, the
# MAGIC randomization is broken and nothing downstream can be trusted.

# COMMAND ----------

randomized.groupBy("experiment_group").agg(
    F.count("*").alias("n"),
    F.round(F.avg("negative_review_probability") * 100, 2).alias("avg_risk_probability")
).show()

balance_check = randomized.groupBy("experiment_group", "customer_state").count()
imbalance = (
    balance_check.groupBy("customer_state")
    .agg(F.max("count").alias("max_n"), F.min("count").alias("min_n"))
    .withColumn("ratio", F.col("max_n") / F.col("min_n"))
    .filter(F.col("ratio") > 2.0)  # flag states where one arm has >2x the other's orders
)
print("States with notable group imbalance (informational only, small-state noise is expected):")
imbalance.show(20, truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Simulate outcomes
# MAGIC
# MAGIC **This section is simulated, clearly and only here.** An assumed true treatment effect
# MAGIC (a 4-point absolute reduction in negative-review rate) is injected so the analysis in sections
# MAGIC 5–7 has something to analyze. Every number computed from this point on is a demonstration of
# MAGIC method, not a claim about what proactive communication actually does.

# COMMAND ----------

ASSUMED_TRUE_EFFECT = 0.04  # SIMULATED — not observed, not estimated from data
SIMULATION_SEED = 42

randomized_pdf = randomized.toPandas()

rng = np.random.default_rng(SIMULATION_SEED)

randomized_pdf["simulated_outcome"] = np.where(
    randomized_pdf["experiment_group"] == "treatment",
    rng.binomial(1, np.clip(randomized_pdf["negative_review_probability"] - ASSUMED_TRUE_EFFECT, 0, 1)),
    rng.binomial(1, randomized_pdf["negative_review_probability"])
)

# Guardrail: simulate a support-contact rate that also drops slightly under treatment (proactive
# notification pre-empting some "where is my order" contacts), not a runaway increase
randomized_pdf["simulated_support_contact"] = np.where(
    randomized_pdf["experiment_group"] == "treatment",
    rng.binomial(1, 0.12),
    rng.binomial(1, 0.15)
)

print("SIMULATED outcome summary by group:")
print(randomized_pdf.groupby("experiment_group")[["simulated_outcome", "simulated_support_contact"]].mean())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Primary metric — statistical significance (chi-square test)
# MAGIC
# MAGIC The primary metric is a proportion (negative-review rate), so a chi-square test of
# MAGIC independence is the appropriate test — not a t-test, which assumes a continuous outcome.

# COMMAND ----------

from scipy.stats import chi2_contingency

contingency = pd.crosstab(randomized_pdf["experiment_group"], randomized_pdf["simulated_outcome"])
print("Contingency table:")
print(contingency)

chi2, p_value, dof, expected = chi2_contingency(contingency)

control_rate = randomized_pdf[randomized_pdf["experiment_group"] == "control"]["simulated_outcome"].mean()
treatment_rate = randomized_pdf[randomized_pdf["experiment_group"] == "treatment"]["simulated_outcome"].mean()
observed_effect = control_rate - treatment_rate

print(f"\nControl negative-review rate:   {control_rate * 100:.2f}%")
print(f"Treatment negative-review rate: {treatment_rate * 100:.2f}%")
print(f"Observed effect: {observed_effect * 100:+.2f} percentage points")
print(f"Chi-square statistic: {chi2:.4f}, p-value: {p_value:.6f}")

if p_value < ALPHA:
    print(f"\nResult is statistically significant at alpha={ALPHA}.")
else:
    print(f"\nResult is NOT statistically significant at alpha={ALPHA}.")

# COMMAND ----------

# MAGIC %md
# MAGIC #### Confidence interval on the effect size

# COMMAND ----------

def proportion_ci_diff(rate1, n1, rate2, n2, confidence=0.95):
    from scipy.stats import norm
    se = np.sqrt(rate1 * (1 - rate1) / n1 + rate2 * (1 - rate2) / n2)
    z = norm.ppf(1 - (1 - confidence) / 2)
    diff = rate1 - rate2
    return diff - z * se, diff + z * se

n_control = (randomized_pdf["experiment_group"] == "control").sum()
n_treatment = (randomized_pdf["experiment_group"] == "treatment").sum()

ci_low, ci_high = proportion_ci_diff(control_rate, n_control, treatment_rate, n_treatment)
print(f"95% CI on the effect: [{ci_low * 100:.2f}, {ci_high * 100:.2f}] percentage points")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Guardrail metric — support contact rate

# COMMAND ----------

guardrail_contingency = pd.crosstab(randomized_pdf["experiment_group"], randomized_pdf["simulated_support_contact"])
guardrail_chi2, guardrail_p, _, _ = chi2_contingency(guardrail_contingency)

control_support = randomized_pdf[randomized_pdf["experiment_group"] == "control"]["simulated_support_contact"].mean()
treatment_support = randomized_pdf[randomized_pdf["experiment_group"] == "treatment"]["simulated_support_contact"].mean()

print(f"Control support-contact rate:   {control_support * 100:.2f}%")
print(f"Treatment support-contact rate: {treatment_support * 100:.2f}%")
print(f"Guardrail p-value: {guardrail_p:.4f}")

if treatment_support > control_support and guardrail_p < ALPHA:
    print("GUARDRAIL VIOLATION: treatment significantly increases support contact volume — "
          "the primary-metric win would come at an operational cost worth weighing explicitly.")
else:
    print("Guardrail check passed: no significant increase in support contact volume.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Decision framework

# COMMAND ----------

print("=" * 70)
print("EXPERIMENT DECISION SUMMARY")
print("=" * 70)
print(f"Primary metric significant:  {'YES' if p_value < ALPHA else 'NO'} (p={p_value:.4f})")
print(f"Effect direction:            {'reduces' if observed_effect > 0 else 'increases'} negative reviews")
print(f"Effect size:                 {observed_effect * 100:+.2f} pp  [{ci_low*100:.2f}, {ci_high*100:.2f}]")
print(f"Guardrail respected:         {'YES' if not (treatment_support > control_support and guardrail_p < ALPHA) else 'NO'}")

if p_value < ALPHA and observed_effect > 0 and not (treatment_support > control_support and guardrail_p < ALPHA):
    print("\nRecommendation: SHIP — primary metric improved significantly, guardrail intact.")
else:
    print("\nRecommendation: DO NOT SHIP as-is — re-run with a longer window or larger sample, "
          "or investigate the guardrail violation, before rolling out further.")

print("\nReminder: sections 4-7 above ran on SIMULATED outcomes (section 4). Replace the")
print("simulation with real observed outcomes once this experiment actually runs — the")
print("power analysis (section 2), randomization (section 3) and every test in sections 5-7")
print("are written to work unchanged against real data; only the simulated_outcome /")
print("simulated_support_contact columns need to be replaced with real post-experiment columns.")
