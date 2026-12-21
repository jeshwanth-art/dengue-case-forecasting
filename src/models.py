"""Forecasting models and training-only ARIMA order selection."""

from __future__ import annotations

import logging
import warnings
from itertools import product

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

SEED = 42
HORIZON = 4
SEASON = 52
TEST_WEEKS = 52
MODEL_NAMES = ("Naive", "Seasonal naive", "ARIMA", "Prophet")


def naive(history: np.ndarray, steps: int) -> np.ndarray:
    """Carry the most recent observation forward."""
    return np.repeat(float(history[-1]), steps)


def seasonal_naive(history: np.ndarray, steps: int) -> np.ndarray:
    """Repeat the corresponding observations from one fixed 52-week cycle ago."""
    if len(history) < SEASON or steps > SEASON:
        raise ValueError("Seasonal naive requires one full season and at most one season ahead")
    return np.asarray(history[-SEASON:][:steps], dtype=float)


def _fit_arima(history: np.ndarray, order: tuple[int, int, int]):
    """Fit a log-scale ARIMA and reject nonconverged optimizations."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ARIMA(np.log1p(history), order=order).fit(method_kwargs={"maxiter": 100})
    if not fit.mle_retvals.get("converged", True) or not np.isfinite(fit.aic):
        raise ValueError("ARIMA did not converge to a finite AIC")
    return fit


def select_arima_order(history: np.ndarray) -> tuple[tuple[int, int, int] | None, list[dict]]:
    """Choose the lowest AIC among converged candidates using only supplied history."""
    records = []
    best_order, best_aic = None, np.inf
    for order in product(range(4), range(2), range(3)):
        try:
            aic = float(_fit_arima(history, order).aic)
            records.append(dict(p=order[0], d=order[1], q=order[2], aic=aic, status="converged"))
            if aic < best_aic:
                best_order, best_aic = order, aic
        except Exception as exc:
            records.append(dict(p=order[0], d=order[1], q=order[2], aic=np.nan,
                                status=f"skipped: {type(exc).__name__}"))
    return best_order, records


def back_transform(values: np.ndarray) -> np.ndarray:
    """Return nonnegative point forecasts on the original count scale."""
    with np.errstate(over="ignore", invalid="ignore"):
        result = np.maximum(0.0, np.expm1(np.asarray(values, dtype=float)))
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite forecast")
    return result


def arima_forecast(history: np.ndarray, steps: int, order: tuple[int, int, int] | None) -> np.ndarray:
    """Refit the selected ARIMA order at the current origin."""
    if order is None:
        raise ValueError("No converged ARIMA order")
    return back_transform(_fit_arima(history, order).forecast(steps))


def prophet_forecast(dates: pd.DatetimeIndex, history: np.ndarray,
                     future: pd.DatetimeIndex) -> np.ndarray:
    """Fit Prophet on log counts and return point forecasts for the given dates."""
    from prophet import Prophet

    logging.getLogger("cmdstanpy").setLevel(logging.CRITICAL)
    logging.getLogger("prophet").setLevel(logging.CRITICAL)
    train = pd.DataFrame({"ds": dates, "y": np.log1p(history)})
    model = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
    model.fit(train, seed=SEED)
    # Point forecasts do not need simulated uncertainty intervals.
    model.uncertainty_samples = 0
    prediction = model.predict(pd.DataFrame({"ds": future}))["yhat"].to_numpy()
    return back_transform(prediction)


