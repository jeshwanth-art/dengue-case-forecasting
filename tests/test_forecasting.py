"""Checks for metrics, seasonal indexing, and time-ordered evaluation."""

import numpy as np
import pandas as pd
import pytest

from src.evaluate import backtest, score, split_origins
from src.models import naive, seasonal_naive


def test_metrics_exclude_zero_only_from_mape():
    result = score(np.array([0, 2, 4]), np.array([2, 1, 4]))
    assert result["zero_weeks"] == 1
    assert result["mape"] == pytest.approx(25)
    assert result["rmse"] == pytest.approx(np.sqrt(5 / 3))
    assert np.isnan(score(np.zeros(2), np.ones(2))["mape"])


def test_seasonal_naive_uses_correct_lags():
    history = np.arange(100, dtype=float)
    np.testing.assert_array_equal(seasonal_naive(history, 4), [48, 49, 50, 51])
    np.testing.assert_array_equal(naive(history, 4), [99, 99, 99, 99])
    with pytest.raises(ValueError):
        seasonal_naive(history[:30], 4)


def test_origins_partition_final_year_without_overlap():
    origins = split_origins(300)
    assert len(origins) == 13
    assert origins[0] == 248 and origins[-1] + 4 == 300
    assert np.all(np.diff(origins) == 4)
    assert len(split_origins(300, quick=True)) == 3


def test_fits_only_see_past_and_fallback_is_recorded(monkeypatch):
    import src.evaluate as evaluation

    dates = pd.date_range("2010-01-03", periods=200, freq="7D")
    panel = pd.DataFrame({"area": "A", "week_start": dates, "cases": np.arange(200)})
    seen = []

    def choose(history):
        seen.append(len(history))
        return (0, 0, 0), []

    def fail(history, steps, order):
        seen.append(len(history))
        raise ValueError("test failure")

    monkeypatch.setattr(evaluation, "select_arima_order", choose)
    monkeypatch.setattr(evaluation, "arima_forecast", fail)
    monkeypatch.setattr(evaluation, "prophet_forecast", lambda dates, history, future: np.zeros(len(future)))
    forecasts, _, _, failures = backtest(panel, quick=True)
    assert seen == [148, 148, 152, 156]
    assert len(failures) == 3
    arima = forecasts[forecasts.model.eq("ARIMA")]
    assert arima.fallback.all()
    assert (arima.forecast == arima.origin.map(dict(zip(dates, range(200))))).all()
