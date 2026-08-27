from __future__ import annotations

import os
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi


class KaggleDataset:
    """Represents a Kaggle dataset."""

    def __init__(self, owner: str, name: str) -> None:
        self.owner = owner
        self.name = name

    @property
    def identifier(self) -> str:
        return f"{self.owner}/{self.name}"


class KaggleClient:
    """Client for acquiring datasets from Kaggle."""

    def __init__(self, api: KaggleApi | None = None) -> None:
        self._api = api or KaggleApi()

    def authenticate(self) -> None:
        """Authenticate using the configured Kaggle API token."""

        token = os.environ.get("KAGGLE_API_TOKEN")

        if not token:
            raise RuntimeError(
                "KAGGLE_API_TOKEN is not configured."
            )

        self._api.authenticate()

    def list_files(self, dataset: KaggleDataset):
        """Return metadata for files belonging to a Kaggle dataset."""

        return self._api.dataset_list_files(
            dataset.identifier
        ).dataset_files

    def download_file(
        self,
        dataset: KaggleDataset,
        file_name: str,
        destination: str,
    ) -> Path:
        """
        Download one file from a Kaggle dataset.

        Parameters
        ----------
        dataset:
            Kaggle dataset to download from.

        file_name:
            Name of the file inside the Kaggle dataset.

        destination:
            Local/Volume directory where the file should be downloaded.

        Returns
        -------
        Path
            Path to the downloaded file.
        """

        destination_path = Path(destination)

        destination_path.mkdir(
            parents=True,
            exist_ok=True,
        )

        print(
            f"Downloading {file_name} "
            f"from {dataset.identifier}..."
        )

        self._api.dataset_download_file(
            dataset.identifier,
            file_name,
            path=str(destination_path),
            force=True,
            quiet=False,
        )

        downloaded_file = destination_path / file_name

        if not downloaded_file.exists():
            raise FileNotFoundError(
                f"Download completed but file was not found: "
                f"{downloaded_file}"
            )

        print(
            f"Downloaded: {downloaded_file}"
        )

        return downloaded_file

    def download_dataset(
        self,
        dataset: KaggleDataset,
        destination: str,
    ) -> list[Path]:
        """
        Download every file in a Kaggle dataset.

        Parameters
        ----------
        dataset:
            Kaggle dataset.

        destination:
            Destination directory.

        Returns
        -------
        list[Path]
            Paths of downloaded files.
        """

        destination_path = Path(destination)

        destination_path.mkdir(
            parents=True,
            exist_ok=True,
        )

        files = self.list_files(dataset)

        print(
            f"Dataset: {dataset.identifier}"
        )

        print(
            f"Files discovered: {len(files)}"
        )

        downloaded_files = []

        for file in files:

            file_name = file.name

            downloaded_file = self.download_file(
                dataset=dataset,
                file_name=file_name,
                destination=str(destination_path),
            )

            downloaded_files.append(
                downloaded_file
            )

        print(
            f"\nSuccessfully downloaded "
            f"{len(downloaded_files)} files."
        )

        return downloaded_files
