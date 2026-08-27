from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable


@dataclass(frozen=True)
class SourceFile:
    """Metadata describing one source file."""

    name: str
    size_bytes: int


@dataclass(frozen=True)
class DatasetManifest:
    """Immutable metadata describing one acquisition."""

    dataset_id: str
    acquired_at: datetime
    files: tuple[SourceFile, ...]

    @property
    def file_count(self) -> int:
        return len(self.files)


def build_manifest(
    dataset_id: str,
    files: Iterable,
) -> DatasetManifest:
    """Build a normalized manifest from Kaggle file metadata."""

    source_files = tuple(
        SourceFile(
            name=file.name,
            size_bytes=file.total_bytes,
        )
        for file in files
    )

    return DatasetManifest(
        dataset_id=dataset_id,
        acquired_at=datetime.now(timezone.utc),
        files=source_files,
    )
