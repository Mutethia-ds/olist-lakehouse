"""Feature-leakage guard tests for the negative-review-risk model
(notebooks/05_ml_feature_engineering.py, 06_ml_training_evaluation.py).

The whole point of this project's ML section is that the model only sees information available
at order time. This test doesn't run the notebooks — it encodes the leakage rule itself as an
assertion, so a future edit that accidentally adds a post-purchase column to the feature list
fails CI immediately instead of being caught (or not) by inspection.
"""

# The feature columns actually assembled into the model's `features` vector, kept in sync with
# notebooks/06_ml_training_evaluation.py's `numeric_features` + `categorical_features` lists.
# If you add a column to the model there, add it here too — that's the point: this list is
# meant to be edited deliberately, not silently drift out of sync.
MODEL_FEATURE_COLUMNS = {
    "total_payment_value", "total_product_value", "total_freight_value",
    "payment_count", "max_payment_installments", "item_count",
    "unique_product_count", "unique_seller_count", "order_year", "order_month",
    "order_day_of_week", "order_hour", "is_weekend", "freight_ratio",
    "items_per_seller", "items_per_product", "average_item_value",
    "customer_state", "primary_payment_type",
}

# Columns that are only known AFTER an order is placed — delivery outcome and review columns.
# None of these may ever appear in MODEL_FEATURE_COLUMNS.
POST_PURCHASE_COLUMNS = {
    "order_delivered_customer_date", "order_delivered_carrier_date",
    "delivery_delay_days", "delivery_days", "is_late", "is_delivered",
    "delivery_performance", "delivery_variance_days",
    "review_score", "review_category", "has_negative_review", "avg_review_score",
    "target",  # the label itself must never appear in the feature vector
}


def test_no_post_purchase_column_in_model_features():
    leaked = MODEL_FEATURE_COLUMNS & POST_PURCHASE_COLUMNS

    assert leaked == set(), (
        f"Post-purchase column(s) found in the model feature set: {leaked}. "
        f"These are only known after delivery/review and must not be used to predict risk "
        f"at order time — see notebook 06's leakage discussion."
    )


def test_target_column_is_not_a_feature():
    assert "target" not in MODEL_FEATURE_COLUMNS


def test_order_id_is_not_a_feature():
    """order_id is an identifier retained for joining predictions back to business context
    (see notebook 05) — it must never be part of the feature vector itself."""
    assert "order_id" not in MODEL_FEATURE_COLUMNS


def test_feature_availability_table_covers_every_feature():
    """A lightweight version of the 'feature_timestamp <= prediction_timestamp' check the
    consulting notes call for: every feature actually used must have a known availability point,
    and that point must be 'purchase' or earlier — never 'delivery' or 'post-review'."""
    feature_availability = {
        "total_payment_value": "purchase", "total_product_value": "purchase",
        "total_freight_value": "purchase", "payment_count": "purchase",
        "max_payment_installments": "purchase", "item_count": "purchase",
        "unique_product_count": "purchase", "unique_seller_count": "purchase",
        "order_year": "purchase", "order_month": "purchase", "order_day_of_week": "purchase",
        "order_hour": "purchase", "is_weekend": "purchase", "freight_ratio": "purchase",
        "items_per_seller": "purchase", "items_per_product": "purchase",
        "average_item_value": "purchase", "customer_state": "purchase",
        "primary_payment_type": "purchase",
    }

    assert set(feature_availability.keys()) == MODEL_FEATURE_COLUMNS, (
        "Every column in MODEL_FEATURE_COLUMNS must have a documented availability point — "
        "an undocumented feature is exactly how leakage sneaks in unnoticed."
    )

    valid_availability_points = {"purchase"}  # "delivery" / "post-review" would fail this test
    actual_points = set(feature_availability.values())

    assert actual_points <= valid_availability_points, (
        f"Found feature(s) available only after purchase time: "
        f"{[k for k, v in feature_availability.items() if v not in valid_availability_points]}"
    )
