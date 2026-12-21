"""Checks for metrics, seasonal indexing, and time-ordered evaluation."""

import numpy as np
import pandas as pd
import pytest

from src.evaluate import backtest, history_at_origin, score, split_origins
from src.models import naive, seasonal_naive
from src.data import clean_city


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


def test_interpolation_at_origin_does_not_use_future():
    dates = pd.date_range("2020-01-05", periods=5, freq="7D")
    history = history_at_origin(np.array([1, 2, 50, 98, 99]), dates, 3, "A",
                                {("A", str(dates[2].date()))})
    np.testing.assert_array_equal(history, [1, 2, 2])


def test_clean_city_logs_interpolation_and_rejects_long_gaps():
    weeks = pd.date_range("2020-01-05", periods=5, freq="7D")
    data = pd.DataFrame({"week_start": weeks[[0, 1, 3, 4]], "cases": [1, 2, 4, 5]})
    audit = []
    cleaned = clean_city(data, "A", weeks, audit)
    assert cleaned.cases.tolist() == [1, 2, 3, 4, 5]
    assert audit[0]["issue"] == "isolated_gap_interpolated"
    with pytest.raises(ValueError, match="Long gap"):
        clean_city(data.iloc[[0, 3]], "A", weeks, [])


def test_multi_year_download_recovers_by_year(monkeypatch):
    import src.data as data

    monkeypatch.setattr(data, "FIRST_YEAR", 2020)
    monkeypatch.setattr(data, "LAST_YEAR", 2021)
    calls = []

    def fetch(session, code, first, last):
        calls.append((first, last))
        return pd.DataFrame({"week_start": [pd.Timestamp(f"{first}-01-05")], "cases": [1]})

    monkeypatch.setattr(data, "fetch_range", fetch)
    result = data.fetch_city(None, "test")
    assert calls == [(2020, 2021), (2020, 2020), (2021, 2021)]
    assert result.attrs["yearly_recovery"]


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
