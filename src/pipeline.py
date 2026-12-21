"""Write the forecast, metric, audit, and figure outputs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .data import load_panel
from .evaluate import backtest, summarize
from .models import TEST_WEEKS
from .plots import eda_summary, plot_forecasts, plot_scores, plot_seasonality, plot_series


def write_csv(frame: pd.DataFrame, path: Path):
    """Write stable, readable CSV output."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, float_format="%.10f", date_format="%Y-%m-%d")


def run_forecast(quick: bool = False, refresh: bool = False, out: Path | None = None,
                 panel: pd.DataFrame | None = None):
    """Run the original comparison into a separate output directory when supplied."""
    import prophet  # noqa: F401 - Prophet is required for the comparison.

    panel = load_panel(refresh=refresh) if panel is None else panel
    out = out or (Path("results/quick") if quick else Path("results"))
    figures = out / "figures"
    forecasts, orders, candidates, failures = backtest(panel, quick=quick)
    by_area, by_horizon, summary = summarize(forecasts)
    for frame, name in (
        (forecasts, "forecasts"), (orders, "arima_orders"), (candidates, "arima_aic"),
        (failures, "fallbacks"), (by_area, "metrics_by_area"),
        (by_horizon, "metrics_by_horizon"), (summary, "metrics_summary"),
        (eda_summary(panel), "eda_summary"),
    ):
        write_csv(frame, out / f"{name}.csv")
    boundary = sorted(panel.week_start.unique())[-TEST_WEEKS]
    plot_series(panel, pd.Timestamp(boundary), figures)
    plot_seasonality(panel, figures)
    plot_forecasts(forecasts, by_area, summary, figures)
    plot_scores(summary, by_horizon, figures)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"), flush=True)
    return summary
