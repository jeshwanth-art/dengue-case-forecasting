"""Time-ordered rolling backtests and original-scale forecast metrics."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from .models import (HORIZON, MODEL_NAMES, SEASON, TEST_WEEKS, arima_forecast,
                     naive, prophet_forecast, seasonal_naive, select_arima_order)


def split_origins(n: int, quick: bool = False) -> list[int]:
    """Return exclusive training endpoints, with all forecast targets inside the test window."""
    start = n - TEST_WEEKS
    if start < SEASON:
        raise ValueError("Insufficient history for the test window and seasonal baseline")
    origins = list(range(start, n - HORIZON + 1, HORIZON))
    return origins[:3] if quick else origins


def history_at_origin(y: np.ndarray, dates: pd.DatetimeIndex, end: int, area: str,
                      imputed_weeks: set[tuple[str, str]]) -> np.ndarray:
    """Prevent a boundary interpolation from using an unobserved future week."""
    history = y[:end].copy()
    if (area, str(dates[end - 1].date())) in imputed_weeks:
        history[-1] = history[-2]
    return history


def backtest(panel: pd.DataFrame, quick: bool = False):
    """Fit each model on expanding history and record all forecasts and failures."""
    forecasts, orders, candidates, failures = [], [], [], []
    imputed_weeks = panel.attrs.get("imputed_weeks", set())
    areas: Iterable[str] = list(panel["area"].drop_duplicates())
    if quick:
        areas = list(areas)[:2]
    for area in areas:
        data = panel[panel["area"].eq(area)].sort_values("week_start")
        dates = pd.DatetimeIndex(data["week_start"])
        y = data["cases"].to_numpy(dtype=float)
        origins = split_origins(len(y), quick)
        initial = history_at_origin(y, dates, origins[0], area, imputed_weeks)
        order, search = select_arima_order(initial)
        orders.append(dict(area=area, p=order[0] if order else None,
                           d=order[1] if order else None, q=order[2] if order else None))
        candidates.extend(dict(area=area, **row) for row in search)
        print(f"Backtesting {area}, ARIMA {order}, {len(origins)} origins", flush=True)
        for end in origins:
            history = history_at_origin(y, dates, end, area, imputed_weeks)
            future = dates[end:end + HORIZON]
            baseline = naive(history, HORIZON)
            for name in MODEL_NAMES:
                failed = False
                try:
                    if name == "Naive":
                        prediction = baseline
                    elif name == "Seasonal naive":
                        prediction = seasonal_naive(history, HORIZON)
                    elif name == "ARIMA":
                        prediction = arima_forecast(history, HORIZON, order)
                    else:
                        prediction = prophet_forecast(dates[:end], history, future)
                    if len(prediction) != HORIZON or not np.isfinite(prediction).all():
                        raise ValueError("Invalid forecast")
                except Exception as exc:
                    prediction = baseline
                    failed = True
                    failures.append(dict(area=area, origin=str(dates[end - 1].date()),
                                         model=name, error=f"{type(exc).__name__}: {exc}"))
                for h, (date, value) in enumerate(zip(future, prediction), start=1):
                    forecasts.append(dict(area=area, origin=dates[end - 1], week_start=date,
                                          horizon=h, model=name, actual=y[end + h - 1],
                                          forecast=float(value), fallback=failed))
    return (pd.DataFrame(forecasts), pd.DataFrame(orders), pd.DataFrame(candidates),
            pd.DataFrame(failures, columns=["area", "origin", "model", "error"]))


def score(actual: np.ndarray, predicted: np.ndarray) -> dict:
    """Calculate RMSE and MAPE, excluding zero actuals only from MAPE."""
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    positive = actual > 0
    return dict(n=len(actual), zero_weeks=int((~positive).sum()),
                rmse=float(np.sqrt(np.mean((actual - predicted) ** 2))),
                mape=float(np.mean(np.abs(actual[positive] - predicted[positive]) / actual[positive]) * 100)
                if positive.any() else np.nan)


def grouped_metrics(forecasts: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Compute metrics and fallback counts for each grouping."""
    rows = []
    for key, group in forecasts.groupby(keys, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip(keys, key)), **score(group.actual, group.forecast),
                     "fallback_points": int(group.fallback.sum())})
    return pd.DataFrame(rows)


def summarize(forecasts: pd.DataFrame):
    """Return area, horizon, and model summaries with equal-area and pooled scores."""
    by_area = grouped_metrics(forecasts, ["area", "model"])
    by_horizon = grouped_metrics(forecasts, ["horizon", "model"])
    naive_rmse = by_area[by_area.model.eq("Naive")].set_index("area")["rmse"]
    by_area["rmse_relative_to_naive"] = by_area["rmse"] / by_area["area"].map(
        naive_rmse.replace(0, np.nan))
    winners = by_area.groupby("area")["rmse"].transform("min")
    by_area["lowest_rmse"] = np.isclose(by_area["rmse"], winners, rtol=1e-10, atol=1e-10)
    pooled = grouped_metrics(forecasts, ["model"]).set_index("model")
    rows = []
    for model in MODEL_NAMES:
        area = by_area[by_area.model.eq(model)]
        overall = pooled.loc[model]
        rows.append(dict(model=model, mean_mape=area.mape.mean(), mean_rmse=area.rmse.mean(),
                         mean_rmse_relative_to_naive=area.rmse_relative_to_naive.mean(),
                         areas_lowest_rmse=int(area.lowest_rmse.sum()), areas=len(area),
                         pooled_rmse=overall.rmse, pooled_mape=overall.mape,
                         n=int(overall.n), zero_weeks=int(overall.zero_weeks),
                         fallback_points=int(overall.fallback_points)))
    return by_area, by_horizon, pd.DataFrame(rows)
