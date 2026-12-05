
import numpy as np
import pytest

from churn.evaluate import pick_threshold, profit


@pytest.fixture
def business_config():
    return {
        "business": {
            "contact_cost_eur": 0.10,
            "repeat_margin_eur": 30.0,
            "offer_success_rate": 0.20,
        }
    }


def test_contact_nobody_has_zero_profit(business_config):
    y_true = np.array([0, 1, 1, 0])
    scores = np.array([0.2, 0.8, 0.9, 0.1])

    threshold = np.nextafter(scores.max(), np.inf)

    result = profit(y_true, scores, threshold, business_config)

    assert result == 0.0


def test_contact_everyone_calculates_profit(business_config):
    y_true = np.array([0, 1, 1, 0])
    scores = np.array([0.2, 0.8, 0.9, 0.1])

    result = profit(y_true, scores, -np.inf, business_config)

    # 2 churners * €30 margin * 20% success - 4 * €0.10
    assert result == pytest.approx(11.6)


def test_pick_threshold_returns_valid_threshold(business_config):
    y_true = np.array([0, 1, 1, 0])
    scores = np.array([0.2, 0.8, 0.9, 0.1])

    threshold = pick_threshold(y_true, scores, business_config)

    assert np.isfinite(threshold)
    assert threshold >= scores.min()


def test_pick_threshold_rejects_invalid_scores(business_config):
    y_true = np.array([0, 1, 1])
    scores = np.array([0.2, np.nan, 0.9])

    with pytest.raises(ValueError):
        pick_threshold(y_true, scores, business_config)
