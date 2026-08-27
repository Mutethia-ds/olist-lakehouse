# 09 — Genie Agent Configuration

This is configuration documentation, not a notebook — there's nothing to execute. It records
how the Genie Agent (formerly "Genie Space") should be curated on top of the Gold and ML
schemas, so natural-language questions resolve to the right tables and the right definitions.

## Genie Agent: Olist Marketplace Insights

### Tables in scope

| Table | Grain | Notes |
|---|---|---|
| `workspace.olist_lakeflow_gold.revenue` | one row per day | daily revenue and order volume |
| `workspace.olist_lakeflow_gold.delivery_performance` | one row per day × performance bucket | On Time / Slightly Late / Late / Very Late |
| `workspace.olist_lakeflow_gold.seller_performance` | one row per seller | revenue, item count, avg item price |
| `workspace.olist_lakeflow_gold.review_analysis` | one row per day × review score | review volume over time |
| `workspace.olist_lakeflow_gold.category_performance` | one row per product category | revenue, item count |
| `workspace.olist_lakeflow_gold.customer_rfm` | one row per customer | recency / frequency / monetary |
| `workspace.olist_lakeflow_ml.vw_negative_review_risk` | one row per order | model-scored negative-review risk |
| `workspace.olist_lakeflow_ml.state_review_risk` | one row per state | aggregated risk by state |
| `workspace.olist_lakeflow_ml.payment_review_risk` | one row per payment type | aggregated risk by payment type |

### Business definitions (give Genie these verbatim)

```
Revenue = SUM(product_revenue) + SUM(freight_revenue)   [gold_revenue.gross_revenue]
AOV (Average Order Value) = gross_revenue / total_orders
Late order = delivery_performance IN ('Late', 'Very Late')
Negative review = review_score <= 2
High risk order = risk_category = 'High Risk' (predicted negative-review probability >= 20%)
Repeat customer = customer_unique_id with frequency > 1 in gold_customer_rfm
```

### Example questions and expected tables

| Question | Resolves to |
|---|---|
| "What was revenue last month?" | `gold_revenue` |
| "Which sellers have the highest revenue?" | `gold_seller_performance` |
| "Which states have the worst delivery performance?" | `gold_delivery_performance` |
| "Which product categories generate the most revenue?" | `gold_category_performance` |
| "Which orders are at high risk of a negative review right now?" | `vw_negative_review_risk` |
| "Which seller has high revenue but poor customer experience?" | join `gold_seller_performance` with `gold_review_analysis` / `vw_negative_review_risk` — requires semantic understanding, not a single-table lookup |
| "Is boleto payment associated with more negative reviews than credit card?" | `payment_review_risk` |

### Sample SQL to seed Genie's understanding

```sql
-- Revenue trend
SELECT order_date, gross_revenue, total_orders
FROM workspace.olist_lakeflow_gold.revenue
ORDER BY order_date;

-- High-risk orders right now
SELECT order_id, customer_state, negative_review_probability, risk_category
FROM workspace.olist_lakeflow_ml.vw_negative_review_risk
WHERE risk_category = 'High Risk'
ORDER BY negative_review_probability DESC;
```

### Instructions for Genie

- Always prefer the Gold/ML schemas over Silver or Bronze — those are the business-facing
  layer; Silver and Bronze are engineering-internal.
- "Risk" without further qualification means negative-review risk from
  `vw_negative_review_risk`, not delivery risk.
- When a question mixes commercial performance and customer experience (e.g. "high revenue but
  bad reviews"), join `seller_performance` to `review_analysis` or the risk view rather than
  answering from either table alone.
