# ADR 0002: Simulated Operational Table for CDC, Not a Real External Database

**Status:** Accepted
**Date:** 2026

## Context

Notebook `09_cdc_and_scd2.py` needed to demonstrate genuine Change Data Capture — a real
INSERT/UPDATE/DELETE feed consumed via Delta Change Data Feed and merged with `MERGE INTO` —
rather than the derived-event-reconstruction pattern used elsewhere in the project (Silver's
`orders_silver` inferring a lifecycle from timestamp columns).

Olist's own dataset is a static historical CSV extract with no real operational database behind
it, so there was no actual external OLTP source to point Auto Loader or a CDC connector at.

## Decision

Stand up `workspace.olist_lakeflow_silver.operational_customers` as a **Delta table with Change
Data Feed enabled**, seeded from real Silver customer data, and apply genuine SQL
INSERT/UPDATE/DELETE statements against it. The notebook explicitly labels this table as
**simulated infrastructure**, not a real Olist data source.

## Alternatives considered

- **Skip CDC entirely**, documenting it only as a "known limitation" (the approach taken before
  this ADR). Rejected once CDC was added as a genuine requirement — a documented gap is not the
  same as a working demonstration, and the whole point of adding this notebook was to have
  something checkable (the six scenario assertions) rather than another paragraph of caveats.
- **Stand up a real external Postgres/MySQL instance** and connect via JDBC or a real CDC
  connector (Debezium, Fivetran, etc.). Rejected as disproportionate infrastructure for a
  portfolio-scale project — it would demonstrate connector configuration more than CDC merge
  logic itself, and isn't reproducible by someone cloning this repo without provisioning
  additional infrastructure.
- **Fabricate a CDC feed as a static DataFrame** (skip the real Delta table + CDF entirely, just
  hand-construct rows tagged INSERT/UPDATE/DELETE). Rejected — this would not actually exercise
  Delta's `readChangeFeed` mechanism, `_change_type`/`_commit_version` metadata, or the
  `AUTO CDC`-equivalent merge pattern, which is the actual mechanism worth demonstrating.

## Consequences

- The six CDC scenarios (insert, update, delete, duplicate update, out-of-order update,
  late-arriving event) are validated with real `assert` statements against real Delta CDF output
  — not asserted in prose.
- `dim_customer_scd2` in `10_star_schema.py` is built from this CDC feed, not from the
  order-timestamp-derived customer history the original project used — the project README notes
  this distinction explicitly (source fact vs. derived event vs. actual CDC).
- If a real operational database is ever connected to this project, `operational_customers` is
  the table to replace — the CDF-read and `MERGE INTO` logic downstream of it (section 3 onward
  in notebook 09) needs no change.
