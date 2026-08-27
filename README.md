# Olist Lakeflow Project

An end-to-end lakehouse + data science platform on the Olist Brazilian E-Commerce dataset, built
on Databricks: Bronze → Silver → Gold with a real dimensional model, genuine CDC/SCD2, versioned
data contracts with quarantine, a leakage-safe negative-review-risk model with MLflow tracking,
SHAP explainability, drift monitoring, plus forecasting, causal inference, experimentation, NLP,
geospatial and customer-segmentation analysis on top.

Deployed as a Databricks Asset Bundle — see `databricks.yml` and `resources/*.yml`.

## Catalog / schema map

Everything lives under **one catalog per environment** (`workspace` in dev, `workspace_test` in
test, `workspace_prod` in prod — see `configs/*/config.yml`). No notebook hard-codes a catalog
name; every notebook takes `catalog` as a job/widget parameter (default `"workspace"`).

| Schema | Kind | Purpose |
|---|---|---|
| `<catalog>.olist_lakehouse` | Volume | Landing zone for the raw Kaggle CSVs |
| `<catalog>.olist_lakeflow_bronze` | Tables | Raw data + ingestion metadata, Auto Loader schema evolution + `_rescued_data` |
| `<catalog>.olist_lakeflow_silver` | Tables | Cleaned, typed, deduplicated, validated tables, `orders_enriched`, CDC/SCD2 tables, quarantine + DQ results, pipeline run log |
| `<catalog>.olist_lakeflow_gold` | Tables | Business marts, full star schema (facts/dimensions), forecasts, cohort/segment tables, geospatial and NLP outputs |
| `<catalog>.olist_lakeflow_ml` | Tables, model registry | Feature tables, registered model, predictions, drift/performance monitoring |

## Notebook execution order

`resources/pipeline.yml` encodes this exact dependency graph as a Databricks Job — this table is
the human-readable version of it.

| # | Notebook | Depends on | Writes |
|---|---|---|---|
| 01 | `acquire_olist` | Kaggle API | `olist_lakehouse` volume (run as its own job — `resources/acquisition.yml`) |
| 02 | `bronze_ingestion` | `olist_lakehouse` volume | `olist_lakeflow_bronze.*` via Auto Loader |
| 03 | `silver_transformation` | Bronze | `olist_lakeflow_silver.*` incl. `orders_enriched` |
| 04 | `gold_analytics` | Silver | `olist_lakeflow_gold.*` (6 flat marts) |
| 05 | `ml_feature_engineering` | `orders_enriched` | `olist_lakeflow_ml.model_features`, `order_features_all` |
| 06 | `ml_training_evaluation` | `model_features` | MLflow run + registered model `negative_review_gbt` |
| 07 | `ml_predictions` | registered model + `order_features_all` | `negative_review_predictions`, risk summaries, `vw_negative_review_risk` |
| 08 | `validation_and_business_queries` | Gold + ML | (read-only validation) |
| 09 | `cdc_and_scd2` | Silver `customers` | simulated operational table + CDF, `customers_current`, `dim_customer_scd2` |
| 10 | `star_schema` | Silver + `dim_customer_scd2` | `dim_date/product/seller/geography`, `fact_orders/order_items/payments/reviews`, `fact_daily_seller_snapshot` |
| 11 | `data_contracts_and_quarantine` | Bronze + `contracts/*.yml` | `quarantine_records`, `data_quality_results` |
| 12 | `explainability_and_feature_store` | registered model | SHAP outputs (inline), `seller_history_features` (point-in-time feature table) |
| 13 | `ml_monitoring_and_drift` | `model_features` + predictions | `feature_drift_metrics`, `model_performance_metrics`, `monitoring_alerts` |
| 14 | `forecasting` | `gold_revenue` | `order_volume_forecast` |
| 15 | `causal_inference` | `orders_enriched` + products | (analysis notebook; no table write) |
| 16 | `experimentation_ab_testing` | `negative_review_predictions` | (analysis notebook; simulated outcomes, see caveat below) |
| 17 | `nlp_review_analysis` | `order_reviews` | `review_text_analysis` |
| 18 | `geospatial_analysis` | `dim_geography` + `orders_enriched` | `delivery_distance_analysis`, `regional_demand` |
| 19 | `customer_segmentation` | `customer_rfm` | `customer_segments`, `cohort_retention` |
| 20 | `performance_and_backfill` | Silver/Gold | `OPTIMIZE`/backfill demonstration (writes to `silver.orders`) |
| 21 | `pipeline_observability` | all of the above | `pipeline_run_log` |

`docs/09_genie_configuration.md` documents the Genie Agent / AI-BI layer on top of Gold and ML —
configuration, not a notebook, so it isn't part of the Job.

## Architecture

```
Kaggle (olistbr/brazilian-ecommerce)
        │
        ▼
 olist_lakehouse (volume)                                          [01]
        │
        ▼
 olist_lakeflow_bronze                                             [02]
   Auto Loader · schema evolution · _rescued_data
        │
        ├────────────────────────────┐
        ▼                            ▼
 olist_lakeflow_silver          data_contracts_and_quarantine       [11]
   cleaned · typed · deduped      versioned YAML contracts
   orders_enriched                quarantine + DQ results
   operational_customers (CDF)
   dim_customer_scd2 ◄──────────  cdc_and_scd2                     [09]
        │
        ├──────────────┬───────────────────────┐
        ▼               ▼                       ▼
 olist_lakeflow_gold   star_schema [10]    olist_lakeflow_ml
   6 flat marts          facts/dims          model_features
   forecast [14]                             negative_review_gbt (MLflow/UC)
   cohorts/segments [19]                     predictions [07]
   geospatial [18]                           SHAP + feature store [12]
   NLP [17]                                  drift/monitoring [13]
        │                                          │
        └──────────────────┬───────────────────────┘
                            ▼
              validation_and_business_queries [08]
                            │
                            ▼
                  AI/BI Dashboard + Genie Agent

Cross-cutting, not part of the linear flow:
  causal_inference [15]         — reads Silver directly
  experimentation_ab_testing [16] — reads ML predictions
  performance_and_backfill [20]  — operates on Silver/Gold tables directly
  pipeline_observability [21]    — reads every task's own run log
```

## The ML problem, precisely

**Question:** can Olist flag an order as likely to receive a negative review (`review_score` ≤ 2)
early enough to intervene?

**Target:** `target = 1` if any review on the order scored ≤ 2, else 0. Orders with no review yet
are scored (notebook 07) but excluded from training/evaluation (no label to learn from).

**Leakage discipline:** every feature is known at order time — payment, item, and customer-state
information. Nothing is derived from the actual delivery outcome or the review itself. Enforced
by `tests/ml/test_feature_leakage.py`, not just asserted in a comment.

**Primary metric:** PR-AUC — the negative class is a minority, and accuracy is misleading under
imbalance.

**Split:** chronological, not random — everything before 2018-07-01 trains, everything after
tests. Hyperparameter tuning uses expanding-window time-series folds, not random k-fold CV.

**Selected model:** the baseline (unweighted) Gradient-Boosted Trees classifier — see
`06_ml_training_evaluation`, section 10, for why weighting and tuning weren't worth their added
complexity on this run. Re-run the comparison and let the numbers decide again after any
meaningful feature or data change.

**Explainability:** SHAP (notebook 12) for both global feature importance and individual
prediction explanations. **Point-in-time correctness** for rolling-window features is enforced
via the Databricks Feature Engineering client, not just assumed.

## Honest caveats — stated explicitly, not glossed over

- **CDC is simulated infrastructure, not a real external source.** Olist ships a static CSV
  extract with no real operational database behind it. Notebook 09 builds a real Delta table
  with Change Data Feed enabled and applies genuine SQL INSERT/UPDATE/DELETE against it — the
  CDC *mechanism* (CDF read, `MERGE INTO`, SCD2) is real and tested; the *source* is clearly
  labeled as simulated. See `docs/decisions/0002-simulated-cdc-source.md`.
- **The A/B test (notebook 16) simulates outcomes.** No real experiment exists in this
  historical dataset. Power analysis, randomization, and the statistical tests are run for real
  against real orders; the outcome data they're tested against is explicitly labeled as
  simulated in the notebook, with a clear note on what to swap in once a real experiment runs.
- **Causal inference (notebook 15) uses propensity-score stratification on observational data,**
  not a randomized experiment — a real but weaker causal guarantee than notebook 16's design
  would provide if run against real data. The notebook states this limitation directly.
- **This is a single free/serverless-scale environment demonstrated from `dev`.** `test`/`prod`
  targets and catalogs are configured (`databricks.yml`, `configs/`) but not independently
  provisioned as part of this repo.
- **Sentiment analysis (notebook 17) uses a small hand-built Portuguese lexicon**, not a
  pretrained model — chosen for transparency and speed over state-of-the-art accuracy; the
  notebook states this explicitly.

## Testing

`tests/` covers three layers, all fast enough to run in CI without a Databricks cluster (see
`.github/workflows/ci.yml`):

- `tests/ingestion/` — pure-Python tests for `src/ingestion/kaggle/*` (no Spark, no network).
- `tests/pipeline/` — PySpark logic tests (delivery metrics, contract validation rules) against
  a local Spark session (`tests/conftest.py`).
- `tests/ml/` — feature-leakage guard and metric-calculation tests; the leakage test is the
  highest-value one in the suite, since it fails CI immediately if a post-purchase column is
  ever added to the model's feature list.

Run locally: `pytest tests/ -v`

## Deploying and running

```powershell
databricks bundle validate -t dev
databricks bundle deploy -t dev
databricks bundle run olist_acquisition -t dev        # one-time / occasional
databricks bundle run olist_lakeflow_pipeline -t dev   # the full 20-task pipeline
databricks bundle run smoke_test -t dev
```

See `docs/09_genie_configuration.md` for the AI/BI layer, and `docs/decisions/` for the
architecture decision records behind the choices above.

## What's still scaffolding, not yet extracted

`src/pipelines/{bronze,silver,gold,cdc}/` and `src/ml/{features,training,evaluation,inference}/`
are empty on purpose — the transformation and ML logic currently lives inline in the notebooks
listed above. Extracting it into these packages (backed by the tests in `tests/pipeline/` and
`tests/ml/` as the regression guard) is the natural next step once that logic stops changing
notebook-to-notebook, not before.
