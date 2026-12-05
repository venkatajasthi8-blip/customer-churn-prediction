
import json

import pandas as pd
import pytest

from churn.llm import rate_batch, add_llm_sentiment


class MockResponse:
    def __init__(self, text):
        self.content = [type("Block", (), {"text": text})()]


class MockMessages:
    def __init__(self, response_text):
        self.response_text = response_text

    def create(self, **kwargs):
        return MockResponse(self.response_text)


class MockClient:
    def __init__(self, response_text):
        self.messages = MockMessages(response_text)


def test_rate_batch_accepts_valid_scores():
    client = MockClient("[0.8, -0.5]")

    result = rate_batch(client, "test-model", ["Review 1", "Review 2"])

    assert result == [0.8, -0.5]


def test_rate_batch_rejects_scores_outside_range():
    client = MockClient("[1.5, -2]")

    result = rate_batch(client, "test-model", ["Review 1", "Review 2"])

    assert result == [None, None]


def test_rate_batch_rejects_invalid_values():
    client = MockClient('[0.5, "positive"]')

    result = rate_batch(client, "test-model", ["Review 1", "Review 2"])

    assert result == [0.5, None]


def test_rate_batch_rejects_wrong_number_of_scores():
    client = MockClient("[0.5]")

    result = rate_batch(client, "test-model", ["Review 1", "Review 2"])

    assert result == [None, None]


def test_add_llm_sentiment_does_not_need_api_when_no_reviews(
    tmp_path, monkeypatch
):
    import churn.llm as llm

    def unexpected_client(*args, **kwargs):
        pytest.fail("Anthropic client should not be created")

    monkeypatch.setattr(llm.anthropic, "Anthropic", unexpected_client)

    df = pd.DataFrame({
        "order_id": ["order_1"],
        "review_comment_message": [None],
    })

    cfg = {
        "paths": {"interim_dir": str(tmp_path / "interim")},
        "llm": {"max_comments": 10, "batch_size": 2},
    }

    result = add_llm_sentiment(df, cfg)

    assert "llm_sentiment" in result.columns
    assert pd.isna(result.loc[0, "llm_sentiment"])
