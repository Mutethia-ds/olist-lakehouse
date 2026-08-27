"""Unit tests for src/ingestion/kaggle/client.py.

authenticate() is tested without any real Kaggle credentials or network access — the only path
that's actually exercised without mocking the kaggle package is the missing-token failure path,
which is also the path most worth protecting against a silent regression (an ingestion run that
proceeds without real credentials and fails confusingly much later).
"""
import os
import pytest

from src.ingestion.kaggle.client import KaggleClient, KaggleDataset, KaggleAuthenticationError


def test_dataset_identifier_format():
    dataset = KaggleDataset(owner="olistbr", name="brazilian-ecommerce")

    assert dataset.identifier == "olistbr/brazilian-ecommerce"


def test_authenticate_raises_without_token(monkeypatch):
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)

    client = KaggleClient()

    with pytest.raises(KaggleAuthenticationError):
        client.authenticate()


def test_list_files_raises_before_authenticate():
    client = KaggleClient()
    dataset = KaggleDataset(owner="olistbr", name="brazilian-ecommerce")

    with pytest.raises(KaggleAuthenticationError):
        client.list_files(dataset)


def test_authenticate_attempts_real_call_with_token_present(monkeypatch):
    """Confirms authenticate() gets past our own token-presence check and reaches the real
    Kaggle API call. In this sandboxed test environment the token is a fake string with no valid
    credential file behind it, so the underlying `kaggle` library exits (it calls `exit(1)`
    directly rather than raising a catchable exception on bad credentials — a real quirk of that
    library, not something we introduced) instead of completing authentication. This test only
    asserts we get PAST our own token check, not that a full live authentication succeeds.
    """
    monkeypatch.setenv("KAGGLE_API_TOKEN", "fake-token-for-test")

    client = KaggleClient()

    # SystemExit, not Exception: the kaggle library's own authenticate() calls exit(1) on
    # invalid credentials rather than raising, so BaseException (via SystemExit) is what
    # actually propagates here.
    with pytest.raises(SystemExit):
        client.authenticate()
