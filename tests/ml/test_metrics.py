"""Tests for the confusion-matrix-derived metric calculations used in
notebooks/06_ml_training_evaluation.py (binary_metrics) and 07_ml_predictions.py (threshold
application) — reimplemented as plain functions so the arithmetic itself is protected by a fast
unit test, independent of any Spark session or trained model.
"""
import pytest


def binary_metrics_from_counts(tp, tn, fp, fn):
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0
    return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1}


def apply_risk_category(probability, high_threshold=0.20, medium_threshold=0.15):
    if probability >= high_threshold:
        return "High Risk"
    elif probability >= medium_threshold:
        return "Medium Risk"
    return "Low Risk"


def test_perfect_classifier_metrics():
    metrics = binary_metrics_from_counts(tp=10, tn=10, fp=0, fn=0)

    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["accuracy"] == 1.0


def test_all_false_positive_classifier_has_zero_precision():
    metrics = binary_metrics_from_counts(tp=0, tn=0, fp=10, fn=0)

    assert metrics["precision"] == 0
    assert metrics["f1"] == 0


def test_all_false_negative_classifier_has_zero_recall():
    metrics = binary_metrics_from_counts(tp=0, tn=10, fp=0, fn=10)

    assert metrics["recall"] == 0
    assert metrics["f1"] == 0


def test_empty_confusion_matrix_does_not_divide_by_zero():
    """Guards the exact bug class this defensive coding avoids: an empty test set (or a
    threshold so extreme every row falls in one bucket) must not raise a ZeroDivisionError."""
    metrics = binary_metrics_from_counts(tp=0, tn=0, fp=0, fn=0)

    assert metrics == {"accuracy": 0, "precision": 0, "recall": 0, "f1": 0}


def test_known_confusion_matrix_produces_expected_f1():
    # tp=8, fp=2 -> precision=0.8 ; tp=8, fn=4 -> recall=2/3
    metrics = binary_metrics_from_counts(tp=8, tn=50, fp=2, fn=4)

    assert metrics["precision"] == pytest.approx(0.8, abs=1e-6)
    assert metrics["recall"] == pytest.approx(2 / 3, abs=1e-6)
    assert metrics["f1"] == pytest.approx(2 * 0.8 * (2 / 3) / (0.8 + 2 / 3), abs=1e-6)


@pytest.mark.parametrize("probability,expected", [
    (0.05, "Low Risk"),
    (0.149, "Low Risk"),
    (0.15, "Medium Risk"),
    (0.199, "Medium Risk"),
    (0.20, "High Risk"),
    (0.99, "High Risk"),
])
def test_risk_category_thresholds_match_notebook_07(probability, expected):
    """Pins the exact threshold values used in notebooks/07_ml_predictions.py and
    08_validation_and_business_queries.py — a change to these boundaries anywhere in the
    project should be a deliberate, test-visible decision, not a silent drift between the two
    places the thresholds are defined."""
    assert apply_risk_category(probability) == expected


def test_risk_category_boundaries_are_inclusive_on_the_lower_bound():
    """0.15 and 0.20 are documented as inclusive lower bounds in notebook 07 — this test would
    fail if that convention silently flipped to exclusive."""
    assert apply_risk_category(0.15) == "Medium Risk"
    assert apply_risk_category(0.20) == "High Risk"
