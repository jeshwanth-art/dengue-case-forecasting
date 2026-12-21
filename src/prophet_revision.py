"""Validation-only Prophet selection and paired test-year comparison."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate import grouped_metrics, history_at_origin, score
from .data import REPORTING_LAG_WEEKS
from .models import HORIZON, SEASON, SEED, TEST_WEEKS
from .pipeline import write_csv
from .prophet_diagnostics import fit_components, period_origins

CONFIGURATIONS = {
    "flat_f3": dict(growth="flat", yearly_seasonality=3),
    "flat_f10": dict(growth="flat", yearly_seasonality=True),
    "linear_cp001_f3": dict(growth="linear", changepoint_prior_scale=0.01, yearly_seasonality=3),
    "linear_cp001_f10": dict(growth="linear", changepoint_prior_scale=0.01, yearly_seasonality=True),
    "linear_cp005_f3": dict(growth="linear", changepoint_prior_scale=0.05, yearly_seasonality=3),
    "linear_cp005_f10": dict(growth="linear", changepoint_prior_scale=0.05, yearly_seasonality=True),
}
COMPARISON_MODELS = ("Naive", "Seasonal naive", "ARIMA", "Prophet (default)", "Prophet (revised)")
BOOTSTRAP_RESAMPLES = 2000


def write_study_metadata(panel: pd.DataFrame, out: Path):
    """Save the dates and protocol counts used in the report."""
    dates = pd.DatetimeIndex(panel.week_start.unique()).sort_values()
    metadata = dict(areas=panel.area.nunique(), weeks_per_area=len(dates),
                    panel_start=dates[0].date(), panel_end=dates[-1].date(),
                    validation_start=dates[-2 * TEST_WEEKS].date(),
                    validation_end=dates[-TEST_WEEKS - 1].date(),
                    test_start=dates[-TEST_WEEKS].date(), test_end=dates[-1].date(),
                    test_weeks=TEST_WEEKS, horizon=HORIZON, season_weeks=SEASON,
                    origins_per_area=len(period_origins(len(dates), "test")),
                    reporting_lag_weeks=REPORTING_LAG_WEEKS, candidates=len(CONFIGURATIONS))
    write_csv(pd.DataFrame([metadata]), out / "study_metadata.csv")


def before_test(panel: pd.DataFrame) -> pd.DataFrame:
    """Remove the entire test year before passing data to configuration selection."""
    training = panel.sort_values(["area", "week_start"]).groupby("area", group_keys=False).head(-TEST_WEEKS)
    training = training.copy()
    training.attrs = panel.attrs.copy()
    return training


def configured_backtest(panel: pd.DataFrame, configurations: dict, quick: bool = False):
    """Forecast the final year of the supplied panel using fixed configurations."""
    rows, failures = [], []
    areas = sorted(panel.area.unique())[:2] if quick else sorted(panel.area.unique())
    imputed = panel.attrs.get("imputed_weeks", set())
    for area in areas:
        group = panel[panel.area.eq(area)].sort_values("week_start")
        dates = pd.DatetimeIndex(group.week_start)
        y = group.cases.to_numpy(dtype=float)
        ends = period_origins(len(y), "test")
        if quick:
            ends = ends[:3]
        for name, options in configurations.items():
            print(f"Prophet {name}: {area}, {len(ends)} origins", flush=True)
            for end in ends:
                history = history_at_origin(y, dates, end, area, imputed)
                future = dates[end:end + HORIZON]
                fallback = False
                try:
                    forecast = fit_components(dates[:end], history, future, options).forecast.to_numpy()
                except Exception as exc:
                    fallback = True
                    forecast = np.repeat(history[-1], HORIZON)
                    failures.append(dict(config=name, area=area, origin=dates[end - 1],
                                         error=f"{type(exc).__name__}: {exc}"))
                for h, (date, value) in enumerate(zip(future, forecast), 1):
                    rows.append(dict(config=name, area=area, origin=dates[end - 1], week_start=date,
                                     horizon=h, actual=y[end + h - 1], forecast=float(value),
                                     naive=history[-1], fallback=fallback))
    return pd.DataFrame(rows), pd.DataFrame(failures, columns=["config", "area", "origin", "error"])


def selection_scores(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Score candidates by equal-area RMSE ratios on validation forecasts only."""
    rows = []
    for name, group in forecasts.groupby("config"):
        ratios = []
        for _, area in group.groupby("area"):
            denominator = score(area.actual, area.naive)["rmse"]
            if denominator == 0:
                raise ValueError("Naive RMSE is zero in a validation area")
            ratios.append(score(area.actual, area.forecast)["rmse"] / denominator)
        rows.append(dict(config=name, mean_relative_rmse=np.mean(ratios),
                         pooled_rmse=score(group.actual, group.forecast)["rmse"],
                         fallback_points=int(group.fallback.sum()), areas=len(ratios), points=len(group)))
    return pd.DataFrame(rows).sort_values(["mean_relative_rmse", "pooled_rmse", "config"]).reset_index(drop=True)


def select_configuration(training_panel: pd.DataFrame, out: Path, quick: bool = False) -> dict:
    """Freeze the winning configuration before any revised test forecasts are made."""
    predictions, failures = configured_backtest(training_panel, CONFIGURATIONS, quick)
    scores = selection_scores(predictions)
    if (scores.fallback_points == scores.points).any():
        raise RuntimeError("A candidate failed at every validation origin. Inspect validation failures.")
    winner = str(scores.iloc[0].config)
    dates = pd.DatetimeIndex(training_panel.week_start.unique()).sort_values()
    selection = dict(config=winner, options=CONFIGURATIONS[winner], seed=SEED,
                     validation_start=str(dates[-TEST_WEEKS].date()), validation_end=str(dates[-1].date()),
                     criterion="mean area RMSE / naive RMSE; ties by pooled RMSE then name",
                     quick=quick)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(predictions, out / "prophet_validation_forecasts.csv")
    write_csv(failures, out / "prophet_validation_failures.csv")
    write_csv(scores, out / "prophet_selection_scores.csv")
    (out / "prophet_selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    print(scores.to_string(index=False, float_format=lambda x: f"{x:.4f}"), flush=True)
    return selection


def comparison_summary(forecasts: pd.DataFrame):
    """Calculate pooled and equal-area summaries for all five test models."""
    by_area = grouped_metrics(forecasts, ["area", "model"])
    by_horizon = grouped_metrics(forecasts, ["horizon", "model"])
    naive = by_area[by_area.model.eq("Naive")].set_index("area").rmse
    by_area["relative_rmse"] = by_area.rmse / by_area.area.map(naive.replace(0, np.nan))
    minimum = by_area.groupby("area").rmse.transform("min")
    by_area["lowest_rmse"] = np.isclose(by_area.rmse, minimum, rtol=1e-10, atol=1e-10)
    rows = []
    for model in COMPARISON_MODELS:
        area = by_area[by_area.model.eq(model)]
        all_points = forecasts[forecasts.model.eq(model)]
        pooled = score(all_points.actual, all_points.forecast)
        rows.append(dict(model=model, pooled_rmse=pooled["rmse"], mean_area_rmse=area.rmse.mean(),
                         mean_relative_rmse=area.relative_rmse.mean(), mean_mape=area.mape.mean(),
                         pooled_mape=pooled["mape"], areas_lowest_rmse=int(area.lowest_rmse.sum()),
                         areas=len(area), n=pooled["n"], zero_weeks=pooled["zero_weeks"],
                         fallback_points=int(all_points.fallback.sum())))
    return by_area, by_horizon, pd.DataFrame(rows)


def paired_bootstrap(forecasts: pd.DataFrame, resamples: int = BOOTSTRAP_RESAMPLES, seed: int = SEED):
    """Resample paired area-origin blocks and return pooled ARIMA minus naive RMSE."""
    pair = forecasts[forecasts.model.isin(["ARIMA", "Naive"])].copy()
    keys = ["area", "origin", "week_start", "horizon"]
    wide = pair.pivot(index=keys, columns="model", values="forecast")
    actual = pair.pivot(index=keys, columns="model", values="actual")
    if wide.isna().any().any() or not np.allclose(actual.ARIMA, actual.Naive):
        raise ValueError("Bootstrap requires complete paired forecasts and matching actuals")
    errors = pd.DataFrame({"arima_sse": (wide.ARIMA - actual.ARIMA) ** 2,
                           "naive_sse": (wide.Naive - actual.Naive) ** 2})
    blocks = errors.groupby(level=["area", "origin"]).agg(["sum", "count"])
    counts = blocks[("arima_sse", "count")].to_numpy()
    if not (counts == HORIZON).all():
        raise ValueError("Each bootstrap block must contain the full forecast horizon")
    arima = blocks[("arima_sse", "sum")].to_numpy()
    naive = blocks[("naive_sse", "sum")].to_numpy()
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(blocks), size=(resamples, len(blocks)))
    differences = np.sqrt(arima[draws].sum(axis=1) / counts[draws].sum(axis=1)) - np.sqrt(
        naive[draws].sum(axis=1) / counts[draws].sum(axis=1))
    lo, hi = np.quantile(differences, [0.025, 0.975])
    point = np.sqrt(arima.sum() / counts.sum()) - np.sqrt(naive.sum() / counts.sum())
    summary = pd.DataFrame([dict(difference_arima_minus_naive=point, ci_lower=lo, ci_upper=hi,
                                 confidence=0.95, resamples=resamples, blocks=len(blocks), seed=seed,
                                 excludes_zero=bool(hi < 0 or lo > 0))])
    return pd.DataFrame({"resample": np.arange(1, resamples + 1), "rmse_difference": differences}), summary


def run_revision(panel: pd.DataFrame, original: pd.DataFrame, out: Path = Path("results"), quick: bool = False):
    """Select on the validation year, then evaluate only the frozen winner on the test year."""
    selection = select_configuration(before_test(panel), out, quick)
    frozen = json.loads((out / "prophet_selection.json").read_text(encoding="utf-8"))
    assert frozen == selection
    revised, failures = configured_backtest(panel, {frozen["config"]: frozen["options"]}, quick)
    if revised.fallback.all():
        raise RuntimeError("The selected Prophet configuration failed at every test origin.")
    revised["model"] = "Prophet (revised)"
    revised = revised.drop(columns=["config", "naive"])
    original = original.copy()
    if quick:
        areas = sorted(panel.area.unique())[:2]
        original = original[original.area.isin(areas)].copy()
        for area in areas:
            origins = sorted(original[original.area.eq(area)].origin.unique())[:3]
            original = original[~original.area.eq(area) | original.origin.isin(origins)]
    original["model"] = original.model.replace({"Prophet": "Prophet (default)"})
    combined = pd.concat([original, revised[original.columns]], ignore_index=True)
    by_area, by_horizon, summary = comparison_summary(combined)
    draws, bootstrap = paired_bootstrap(combined)
    for frame, name in ((revised, "prophet_revised_forecasts"), (failures, "prophet_revised_failures"),
                        (combined, "comparison_forecasts"), (by_area, "comparison_by_area"),
                        (by_horizon, "comparison_by_horizon"), (summary, "comparison_summary"),
                        (draws, "bootstrap_arima_vs_naive"), (bootstrap, "bootstrap_arima_vs_naive_summary")):
        write_csv(frame, out / f"{name}.csv")
    write_study_metadata(panel, out)
    from .plots import plot_revision

    plot_revision(summary, draws, bootstrap, out / "figures")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"), flush=True)
    print(bootstrap.to_string(index=False, float_format=lambda x: f"{x:.3f}"), flush=True)
    return summary
