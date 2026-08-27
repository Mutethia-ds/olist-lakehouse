# ADR 0001: Medallion Architecture on a Single Unity Catalog Catalog

**Status:** Accepted
**Date:** 2026

## Context

The project needed a lakehouse layout for the Olist e-commerce dataset that supports raw
ingestion, cleaning/validation, business-facing marts, and an ML feature/prediction layer,
while staying simple enough to operate on Databricks Free/serverless-tier compute.

## Decision

Adopt a classic **medallion architecture** — Bronze, Silver, Gold — implemented as **one Unity
Catalog catalog (`workspace` in dev) with four schemas**:

```
workspace.olist_lakehouse         (volume — landing zone for raw files)
workspace.olist_lakeflow_bronze   (raw + ingestion metadata)
workspace.olist_lakeflow_silver   (cleaned, conformed, validated + orders_enriched)
workspace.olist_lakeflow_gold     (business marts + star schema)
workspace.olist_lakeflow_ml       (feature tables, model registry, predictions)
```

rather than one catalog per layer, or one schema per source table family.

## Alternatives considered

- **One catalog per layer** (`bronze_catalog`, `silver_catalog`, ...). Rejected for this
  project's scale — it adds cross-catalog permission management overhead without a
  corresponding benefit until the project needs catalog-level isolation (e.g. a hard compliance
  boundary between raw and curated data), which it doesn't yet.
- **One schema per layer, no medallion separation** (a single `olist` schema with all tables).
  Rejected — it collapses the "what stage of trust is this table at" signal that a consumer
  (human or Genie) relies on to know whether a table is safe to build a dashboard on.
- **Separate schemas per source system** (mirroring OLTP table groupings). Rejected as premature
  for a single-source dataset; worth revisiting if a second data source is added.

## Consequences

- Environment separation (dev/test/prod) is achieved by parameterizing the **catalog name**
  (`workspace`, `workspace_test`, `workspace_prod`) rather than the schema names — every
  notebook takes `catalog` as a job parameter (see `resources/pipeline.yml`) instead of
  hard-coding it, and the four schema names stay identical across environments.
- The `olist_lakeflow_ml` schema exists as a peer to Gold, not nested inside it — model
  artifacts and predictions are a distinct concern from business marts, even though both are
  "curated, business-facing" output.
- A future real CDC source (see the CDC/SCD2 notes in the project README) plugs into the same
  Silver schema without requiring a new schema of its own.
