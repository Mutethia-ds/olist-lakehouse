"""Unit tests for src/ingestion/kaggle/manifest.py."""
from datetime import datetime, timezone

from src.ingestion.kaggle.manifest import build_manifest, ManifestFile


def test_build_manifest_from_plain_strings():
    manifest = build_manifest("olistbr/brazilian-ecommerce", ["a.csv", "b.csv"])

    assert manifest.dataset_id == "olistbr/brazilian-ecommerce"
    assert manifest.file_count == 2
    assert manifest.files == [ManifestFile("a.csv", 0), ManifestFile("b.csv", 0)]


def test_build_manifest_from_dicts_with_size():
    files = [
        {"name": "a.csv", "size_bytes": 1000},
        {"name": "b.csv", "size_bytes": 2000},
    ]

    manifest = build_manifest("test/dataset", files)

    assert manifest.total_bytes == 3000
    assert manifest.file_count == 2


def test_build_manifest_from_duck_typed_objects():
    class FakeKaggleFile:
        def __init__(self, name, size):
            self.name = name
            self.size = size

    files = [FakeKaggleFile("a.csv", 500), FakeKaggleFile("b.csv", 700)]

    manifest = build_manifest("test/dataset", files)

    assert manifest.total_bytes == 1200
    assert manifest.files[0].name == "a.csv"


def test_build_manifest_empty_file_list():
    manifest = build_manifest("test/dataset", [])

    assert manifest.file_count == 0
    assert manifest.total_bytes == 0


def test_manifest_acquired_at_is_timezone_aware_and_recent():
    before = datetime.now(timezone.utc)
    manifest = build_manifest("test/dataset", [])
    after = datetime.now(timezone.utc)

    assert manifest.acquired_at.tzinfo is not None
    assert before <= manifest.acquired_at <= after
