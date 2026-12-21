"""Diagnose the original Prophet forecasts without selecting configurations."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load_panel
from .evaluate import score
from .models import HORIZON, SEED, TEST_WEEKS, back_transform
from .pipeline import write_csv


def period_origins(n: int, period: str, stride: int = HORIZON) -> list[int]:
    """Return exclusive training endpoints for a complete validation or test year."""
    if period not in ("validation", "test"):
        raise ValueError("Unknown period")
    end = n - TEST_WEEKS if period == "validation" else n
    start = end - TEST_WEEKS
    if start < TEST_WEEKS:
        raise ValueError("Insufficient training history")
    return list(range(start, end - HORIZON + 1, stride))


def fit_components(dates: pd.DatetimeIndex, history: np.ndarray,
                   future: pd.DatetimeIndex, options: dict | None = None) -> pd.DataFrame:
    """Fit on history and return log-scale components for exactly the future dates."""
    from prophet import Prophet

    if len(dates) != len(history) or len(future) != HORIZON or not (future > dates[-1]).all():
        raise ValueError("Forecast dates must be the next forecast horizon")
    expected = pd.date_range(dates[-1] + pd.Timedelta(days=7), periods=HORIZON, freq="7D")
    if not future.equals(expected):
        raise ValueError("Forecast dates must be consecutive weeks after training")
    logging.getLogger("cmdstanpy").setLevel(logging.CRITICAL)
    logging.getLogger("prophet").setLevel(logging.CRITICAL)
    settings = dict(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
    settings.update(options or {})
    model = Prophet(**settings)
    model.fit(pd.DataFrame({"ds": dates, "y": np.log1p(history)}), seed=SEED)
    model.uncertainty_samples = 0
    predicted = model.predict(pd.DataFrame({"ds": future}))
    if not pd.DatetimeIndex(predicted.ds).equals(future):
        raise AssertionError("Prophet changed the forecast dates")
    origin_trend = float(model.predict(pd.DataFrame({"ds": [dates[-1]]})).trend.iloc[0])
    result = predicted[["ds", "yhat", "trend", "yearly"]].copy()
    result["trend_at_origin"] = origin_trend
    result["forecast"] = back_transform(result.yhat.to_numpy())
    # The default additive model has only trend and yearly components.
    np.testing.assert_allclose(result.yhat, result.trend + result.yearly, rtol=1e-9, atol=1e-9)
    return result


def diagnose(panel: pd.DataFrame, original: pd.DataFrame, out: Path = Path("results")):
    """Reproduce default forecasts and quantify errors by area and origin."""
    rows = []
    saved = original[original.model.eq("Prophet")].copy()
    saved["origin"] = pd.to_datetime(saved.origin)
    saved["week_start"] = pd.to_datetime(saved.week_start)
    for area, group in panel.groupby("area"):
        group = group.sort_values("week_start")
        dates = pd.DatetimeIndex(group.week_start)
        y = group.cases.to_numpy(dtype=float)
        for period in ("validation", "test"):
            for end in period_origins(len(y), period):
                future = dates[end:end + HORIZON]
                parts = fit_components(dates[:end], y[:end], future)
                if period == "test":
                    reference = saved[saved.area.eq(area) & saved.origin.eq(dates[end - 1])].sort_values("horizon")
                    assert len(reference) == HORIZON
                    assert pd.DatetimeIndex(reference.week_start).equals(future)
                    np.testing.assert_array_equal(reference.horizon, np.arange(1, HORIZON + 1))
                    np.testing.assert_allclose(reference.actual, y[end:end + HORIZON])
                    np.testing.assert_allclose(reference.forecast, parts.forecast, rtol=1e-7, atol=1e-6)
                for h, row in enumerate(parts.itertuples(), 1):
                    actual = y[end + h - 1]
                    rows.append(dict(period=period, area=area, origin=dates[end - 1],
                                     week_start=row.ds, horizon=h, actual=actual, forecast=row.forecast,
                                     naive=y[end - 1], log_yhat=row.yhat, log_trend=row.trend,
                                     log_yearly=row.yearly, log_trend_at_origin=row.trend_at_origin,
                                     squared_error=(row.forecast - actual) ** 2,
                                     naive_squared_error=(y[end - 1] - actual) ** 2))
    points = pd.DataFrame(rows)
    origin_rows, area_rows = [], []
    for keys, dest in ((["period", "area", "origin"], origin_rows), (["period", "area"], area_rows)):
        for key, group in points.groupby(keys, sort=True):
            stats = score(group.actual, group.forecast)
            naive_stats = score(group.actual, group.naive)
            dest.append(dict(zip(keys, key)) | stats | dict(naive_rmse=naive_stats["rmse"],
                        sse=group.squared_error.sum(), naive_sse=group.naive_squared_error.sum(),
                        max_forecast=group.forecast.max(),
                        max_trend_change=(group.log_trend - group.log_trend_at_origin).max(),
                        max_yearly=group.log_yearly.max()))
    origins, areas = pd.DataFrame(origin_rows), pd.DataFrame(area_rows)
    for frame, name in ((points, "prophet_diagnostics_points"), (origins, "prophet_diagnostics_by_origin"),
                        (areas, "prophet_diagnostics_by_area")):
        write_csv(frame, out / f"{name}.csv")
    print(origins.to_string(index=False, float_format=lambda x: f"{x:.3f}"), flush=True)
    print(areas.to_string(index=False, float_format=lambda x: f"{x:.3f}"), flush=True)
    plot_worst(points, origins, out / "figures" / "06_prophet_worst_origins.png")
    write_diagnosis(panel, original, points, origins, out)
    return points, origins, areas


def plot_worst(points: pd.DataFrame, origins: pd.DataFrame, path: Path):
    """Plot the five origin blocks with the largest summed squared error."""
    import matplotlib.pyplot as plt
    from .plots import save_figure

    worst = origins.nlargest(5, "sse")
    fig, axes = plt.subplots(len(worst), 1, figsize=(10, 12))
    for ax, row in zip(axes, worst.itertuples()):
        group = points[points.period.eq(row.period) & points.area.eq(row.area)
                       & points.origin.eq(row.origin)].sort_values("horizon")
        ax.plot(group.week_start, group.actual, "o-", color="#111827", label="Actual")
        ax.plot(group.week_start, group.forecast, "o-", color="#8055ad", label="Prophet")
        ax.set_title(f"{row.period} · {row.area} · origin {row.origin.date()}", loc="left", fontsize=10)
        ax.set_ylabel("Cases")
        ax.grid(axis="y", alpha=0.2)
    axes[0].legend(frameon=False)
    fig.suptitle("Largest default Prophet errors by origin block")
    fig.tight_layout()
    save_figure(fig, path)


def check_alignment(panel: pd.DataFrame, original: pd.DataFrame, points: pd.DataFrame) -> pd.DataFrame:
    """Check stored targets, cutoffs, horizons and the single inverse transform."""
    original = original.copy()
    original["origin"] = pd.to_datetime(original.origin)
    original["week_start"] = pd.to_datetime(original.week_start)
    lookup = panel.set_index(["area", "week_start"]).cases
    actual = lookup.reindex(pd.MultiIndex.from_frame(original[["area", "week_start"]])).to_numpy()
    np.testing.assert_allclose(original.actual, actual)
    np.testing.assert_array_equal((original.week_start - original.origin).dt.days, original.horizon * 7)
    assert original.horizon.between(1, HORIZON).all()
    keys = ["area", "origin", "week_start", "horizon"]
    reference = original[original.model.eq("Naive")][keys].sort_values(keys).reset_index(drop=True)
    for _, group in original.groupby("model"):
        pd.testing.assert_frame_equal(group[keys].sort_values(keys).reset_index(drop=True), reference)
    test = points[points.period.eq("test")].copy()
    test["origin"] = pd.to_datetime(test.origin)
    test["week_start"] = pd.to_datetime(test.week_start)
    saved = original[original.model.eq("Prophet")].sort_values(keys).reset_index(drop=True)
    test = test.sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(test[keys], saved[keys], check_dtype=False)
    np.testing.assert_allclose(test.forecast, saved.forecast, rtol=1e-7, atol=1e-6)
    np.testing.assert_allclose(points.forecast, np.maximum(0, np.expm1(points.log_yhat)),
                               rtol=1e-8, atol=1e-6)
    return pd.DataFrame([
        dict(check="actuals_match_panel", rows=len(original), passed=True),
        dict(check="future_horizons_match_dates", rows=len(original), passed=True),
        dict(check="models_share_cutoffs_and_targets", rows=len(original), passed=True),
        dict(check="default_matches_saved_test", rows=len(test), passed=True),
        dict(check="inverse_transform_applied_once", rows=len(points), passed=True),
    ])


def write_diagnosis(panel: pd.DataFrame, original: pd.DataFrame, points: pd.DataFrame,
                    origins: pd.DataFrame, out: Path = Path("results")):
    """Write diagnostic evidence and a narrative derived from the default model only."""
    checks = check_alignment(panel, original, points)
    summaries = []
    for period, group in points.groupby("period"):
        blocks = origins[origins.period.eq(period)]
        growth = group.log_trend - group.log_trend_at_origin
        summaries.append(dict(period=period, points=len(group), origins=len(blocks),
            worse_origins=int((blocks.sse > blocks.naive_sse).sum()),
            pooled_rmse=np.sqrt(group.squared_error.mean()),
            naive_pooled_rmse=np.sqrt(group.naive_squared_error.mean()),
            top1_sse_share=blocks.nlargest(1, "sse").sse.sum() / blocks.sse.sum(),
            top5_sse_share=blocks.nlargest(5, "sse").sse.sum() / blocks.sse.sum(),
            max_abs_log_trend_change=growth.abs().max(), max_log_trend_change=growth.max(),
            median_abs_log_yearly=group.log_yearly.abs().median(),
            max_log_yearly=group.log_yearly.max()))
    summary = pd.DataFrame(summaries)
    write_csv(checks, out / "prophet_alignment_checks.csv")
    write_csv(summary, out / "prophet_diagnosis_summary.csv")
    test = summary.set_index("period").loc["test"]
    validation = summary.set_index("period").loc["validation"]
    worst = points[points.period.eq("test")].sort_values("forecast", ascending=False).iloc[0]
    recent = panel[panel.area.eq(worst.area) & (panel.week_start <= pd.Timestamp(worst.origin))]
    recent = recent.sort_values("week_start").tail(TEST_WEEKS)
    docs = Path("docs")
    docs.mkdir(exist_ok=True)
    text = f"""# Default Prophet diagnosis

## Scope

The default model was refitted on expanding history at each origin in the validation and test years. Each forecast contains only the next {HORIZON} weeks. The validation year immediately precedes the test year. The test forecasts matched the original saved forecasts. These diagnostics describe the default model and were not used to rank alternatives.

## Alignment checks

[Alignment checks](../results/prophet_alignment_checks.csv) confirm that the saved actuals match the panel, forecast dates match their horizons, all original models share cutoffs and targets, and the inverse log transform is applied once. The original fitting code passes only the history ending at each origin.

## Failure pattern

| Period | Default pooled RMSE | Naive pooled RMSE | Origins worse than naive | Share of squared error in worst five origins |
|---|---:|---:|---:|---:|
| Validation | {validation.pooled_rmse:,.2f} | {validation.naive_pooled_rmse:,.2f} | {int(validation.worse_origins)}/{int(validation.origins)} | {validation.top5_sse_share:.1%} |
| Test | {test.pooled_rmse:,.2f} | {test.naive_pooled_rmse:,.2f} | {int(test.worse_origins)}/{int(test.origins)} | {test.top5_sse_share:.1%} |

The errors are widespread across origins, with a few blocks dominating squared error. The largest test forecast was {worst.forecast:,.0f} cases for {worst.area} on {pd.Timestamp(worst.week_start).date()}, against {worst.actual:,.0f} notified cases. Its log trend at the origin was {worst.log_trend_at_origin:.3f}, the forecast-week trend was {worst.log_trend:.3f}, and the yearly contribution was {worst.log_yearly:.3f}. On the count-plus-one scale, the yearly term multiplied the trend-only forecast by {np.exp(worst.log_yearly):.2f}. The preceding {len(recent)} weeks included a peak of {recent.cases.max():,.0f} cases, with {recent.cases.iloc[-1]:,.0f} at the origin.

The largest absolute change in the log trend over a test forecast horizon was {test.max_abs_log_trend_change:.3f}. The largest positive yearly contribution was {test.max_log_yearly:.3f} log units. The short-horizon trend extrapolation itself was modest. The fitted trend level and positive seasonal contribution combine before exponentiation, which amplifies high forecasts. The pattern is consistent with a flexible trend and a high-order yearly component responding to irregular epidemic peaks. The decomposition alone cannot establish which component caused the errors.

The default yearly component uses {10} sine/cosine pairs. A restricted trend and lower Fourier order are candidates for validation. Only the validation year will select a configuration.

![Five largest default error blocks](../results/figures/06_prophet_worst_origins.png)

The five blocks are ranked by summed squared error across the next {HORIZON} weeks, pooling validation and test origins. See [per-origin errors](../results/prophet_diagnostics_by_origin.csv), [per-area errors](../results/prophet_diagnostics_by_area.csv), [point components](../results/prophet_diagnostics_points.csv) and [period summaries](../results/prophet_diagnosis_summary.csv).
"""
    (docs / "prophet_diagnosis.md").write_text(text, encoding="utf-8")
