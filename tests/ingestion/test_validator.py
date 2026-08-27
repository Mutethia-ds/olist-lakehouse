"""Unit tests for src/ingestion/kaggle/validator.py.

No Spark session, no network — this is the fastest-running test in the suite and doesn't need
any fixture beyond what's imported directly.
"""
from src.ingestion.kaggle.validator import validate_source_files, EXPECTED_FILES


def test_valid_when_all_expected_files_present():
    result = validate_source_files(list(EXPECTED_FILES))

    assert result.valid is True
    assert result.missing_files == []


def test_flags_missing_file():
    incomplete = list(EXPECTED_FILES - {"olist_customers_dataset.csv"})

    result = validate_source_files(incomplete)

    assert result.valid is False
    assert "olist_customers_dataset.csv" in result.missing_files


def test_flags_multiple_missing_files():
    incomplete = ["olist_orders_dataset.csv"]

    result = validate_source_files(incomplete)

    assert result.valid is False
    assert len(result.missing_files) == len(EXPECTED_FILES) - 1


def test_unexpected_extra_file_does_not_fail_validation():
    files = list(EXPECTED_FILES) + ["README.md"]

    result = validate_source_files(files)

    assert result.valid is True
    assert result.unexpected_files == ["README.md"]


def test_empty_file_list_is_invalid():
    result = validate_source_files([])

    assert result.valid is False
    assert len(result.missing_files) == len(EXPECTED_FILES)
