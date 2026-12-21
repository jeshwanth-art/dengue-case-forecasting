"""Tests for validation isolation, forecast alignment and paired uncertainty."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models import HORIZON, TEST_WEEKS
from src.prophet_diagnostics import fit_components, period_origins
from src.prophet_revision import (CONFIGURATIONS, before_test, comparison_summary,
                                  paired_bootstrap, selection_scores)


def test_validation_is_excluded_from_test_and_origins_are_future_only():
    dates = pd.date_range("2010-01-03", periods=200, freq="7D")
    panel = pd.concat([pd.DataFrame({"area": area, "week_start": dates, "cases": range(200)})
                       for area in ("A", "B")], ignore_index=True)
    training = before_test(panel)
    assert training.groupby("area").size().eq(200 - TEST_WEEKS).all()
    assert training.week_start.max() == dates[-TEST_WEEKS - 1]
    assert len(period_origins(200, "validation")) == TEST_WEEKS // HORIZON
    assert period_origins(200, "validation")[-1] + HORIZON == 200 - TEST_WEEKS
    assert period_origins(200, "test")[-1] + HORIZON == 200


def test_prophet_rejects_history_in_forecast_dates():
    dates = pd.date_range("2010-01-03", periods=100, freq="7D")
    with pytest.raises(ValueError, match="Forecast dates"):
        fit_components(dates, np.ones(100), dates[-HORIZON:])


def test_paired_bootstrap_preserves_blocks_and_is_seeded():
    rows = []
    for area in ("A", "B"):
        for origin in ("2020-01-05", "2020-02-02"):
            for h in range(1, HORIZON + 1):
                for model, prediction in (("ARIMA", 1), ("Naive", 2)):
                    rows.append(dict(area=area, origin=origin, week_start=f"{origin}-{h}",
                                     horizon=h, model=model, actual=1, forecast=prediction))
    forecasts = pd.DataFrame(rows)
    draws, summary = paired_bootstrap(forecasts)
    assert len(draws) == 2000
    assert summary.iloc[0].blocks == 4
    assert summary.iloc[0].difference_arima_minus_naive == -1
    assert summary.iloc[0].ci_lower == summary.iloc[0].ci_upper == -1
    pd.testing.assert_frame_equal(draws, paired_bootstrap(forecasts)[0])
    with pytest.raises(ValueError):
        paired_bootstrap(forecasts.iloc[:-1])


def test_grid_and_selection_score_use_equal_area_ratios():
    assert len(CONFIGURATIONS) <= 8
    rows = []
    for config in ("a", "b"):
        for area, scale in (("A", 1), ("B", 100)):
            rows.append(dict(config=config, area=area, actual=scale, naive=2 * scale,
                             forecast=scale * (1.5 if config == "a" else 2), fallback=False))
    scores = selection_scores(pd.DataFrame(rows)).set_index("config")
    assert scores.loc["a", "mean_relative_rmse"] == pytest.approx(0.5)
    assert scores.loc["b", "mean_relative_rmse"] == pytest.approx(1)


def test_saved_results_and_readme_match():
    forecasts = pd.read_csv("results/comparison_forecasts.csv")
    _, _, recalculated = comparison_summary(forecasts)
    saved = pd.read_csv("results/comparison_summary.csv")
    pd.testing.assert_frame_equal(recalculated, saved, check_dtype=False, rtol=1e-8, atol=1e-7)
    _, bootstrap = paired_bootstrap(forecasts)
    stored = pd.read_csv("results/bootstrap_arima_vs_naive_summary.csv")
    pd.testing.assert_frame_equal(bootstrap, stored, check_dtype=False, rtol=1e-8, atol=1e-7)
    selection = json.loads(Path("results/prophet_selection.json").read_text(encoding="utf-8"))
    scores = pd.read_csv("results/prophet_selection_scores.csv")
    assert selection["config"] == scores.iloc[0].config
    validation = pd.read_csv("results/prophet_validation_forecasts.csv", parse_dates=["week_start"])
    assert validation.week_start.max() == pd.Timestamp(selection["validation_end"])
    assert validation.week_start.max() < pd.to_datetime(forecasts.week_start).min()
    readme = Path("README.md").read_text(encoding="utf-8")
    for row in saved.itertuples():
        assert f"| {row.model} | {row.pooled_rmse:,.2f} | {row.mean_area_rmse:,.2f} | " \
               f"{row.mean_relative_rmse:.3f} | {row.mean_mape:.2f}% |" in readme
    boot = stored.iloc[0]
    assert f"[{boot.ci_lower:,.2f}, {boot.ci_upper:,.2f}]" in readme
    assert f"{boot.difference_arima_minus_naive:,.2f}" in readme
    study = pd.read_csv("results/study_metadata.csv").iloc[0]
    assert str(study.panel_start) in readme and str(study.panel_end) in readme
    assert f"{int(study.weeks_per_area)} weeks per area" in readme
