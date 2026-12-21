"""Descriptive summaries and reproducible figures for the backtest."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .models import MODEL_NAMES

COLORS = dict(zip(MODEL_NAMES, ["#6b7280", "#d97706", "#087e8b", "#8055ad"]))


def save_figure(fig, path: Path):
    """Save a figure with a consistent white background."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=145, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def eda_summary(panel: pd.DataFrame) -> pd.DataFrame:
    """Summarize counts and the month with the largest mean for each area."""
    rows = []
    for area, group in panel.groupby("area"):
        month_means = group.groupby(group.week_start.dt.month).cases.mean()
        rows.append(dict(area=area, weeks=len(group), zero_weeks=int(group.cases.eq(0).sum()),
                         mean_cases=group.cases.mean(), max_cases=int(group.cases.max()),
                         peak_mean_month=int(month_means.idxmax())))
    return pd.DataFrame(rows)


def plot_series(panel: pd.DataFrame, boundary: pd.Timestamp, folder: Path):
    """Plot the complete series with the held-out period shaded."""
    areas = sorted(panel.area.unique())
    fig, axes = plt.subplots(int(np.ceil(len(areas) / 2)), 2, figsize=(13, 10), squeeze=False)
    for ax, area in zip(axes.flat, areas):
        group = panel[panel.area.eq(area)].sort_values("week_start")
        ax.plot(group.week_start, group.cases, color="#087e8b", linewidth=0.9)
        ax.axvspan(boundary, group.week_start.max(), color="#f5d9a8", alpha=0.7)
        ax.axvline(boundary, color="#a16207", linewidth=0.8)
        ax.set_title(area, loc="left", fontsize=10, fontweight="bold")
        ax.xaxis.set_major_locator(mdates.YearLocator(5))
        ax.grid(axis="y", alpha=0.2)
    for ax in list(axes.flat)[len(areas):]:
        ax.set_visible(False)
    fig.suptitle("Weekly notified dengue cases", fontsize=15, fontweight="bold")
    fig.text(0.5, 0.01, "Shaded period is the held-out test window", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    save_figure(fig, folder / "01_series.png")


def plot_seasonality(panel: pd.DataFrame, folder: Path):
    """Show mean monthly counts normalized by each area's overall mean."""
    fig, ax = plt.subplots(figsize=(10, 5))
    for area, group in panel.groupby("area"):
        means = group.groupby(group.week_start.dt.month).cases.mean()
        ax.plot(means.index, means / group.cases.mean(), marker="o", markersize=3, label=area)
    ax.axhline(1, color="#777777", linewidth=0.8, linestyle="--")
    ax.set(xticks=range(1, 13), xlabel="Calendar month", ylabel="Monthly mean / area mean",
           title="Seasonal pattern of notified cases")
    ax.grid(alpha=0.2)
    ax.legend(ncol=2, fontsize=8, frameon=False)
    fig.tight_layout()
    save_figure(fig, folder / "05_seasonality.png")


def plot_forecasts(forecasts: pd.DataFrame, by_area: pd.DataFrame,
                   summary: pd.DataFrame, folder: Path):
    """Compare actuals and forecasts for the best and worst areas of the leading model."""
    leader = summary.sort_values("mean_rmse").iloc[0]["model"]
    rank = by_area[by_area.model.eq(leader)].sort_values("rmse")
    areas = [rank.iloc[0].area, rank.iloc[-1].area]
    fig, axes = plt.subplots(2, 1, figsize=(12, 7))
    for ax, area, label in zip(axes, areas, ("Lowest", "Highest")):
        group = forecasts[forecasts.area.eq(area)]
        actual = group.drop_duplicates("week_start").sort_values("week_start")
        ax.plot(actual.week_start, actual.actual, color="#111827", linewidth=2.2, label="Actual")
        for model in MODEL_NAMES:
            values = group[group.model.eq(model)].sort_values("week_start")
            ax.plot(values.week_start, values.forecast, color=COLORS[model], linewidth=1.1,
                    alpha=0.9, label=model)
        ax.set_title(f"{label} RMSE for {leader} · {area}", loc="left", fontsize=10)
        ax.set_ylabel("Cases")
        ax.grid(axis="y", alpha=0.2)
    axes[0].legend(ncol=5, fontsize=8, frameon=False)
    fig.tight_layout()
    save_figure(fig, folder / "02_forecast_vs_actual.png")


def plot_scores(summary: pd.DataFrame, by_horizon: pd.DataFrame, folder: Path):
    """Plot equal-area mean scores and pooled errors by forecast horizon."""
    ordered = summary.set_index("model").loc[list(MODEL_NAMES)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, column, title in zip(axes, ("mean_rmse", "mean_mape"), ("Mean RMSE", "Mean MAPE (%)")):
        bars = ax.bar(range(len(ordered)), ordered[column], color=[COLORS[m] for m in MODEL_NAMES])
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
        ax.margins(y=0.12)
        ax.set_xticks(range(len(ordered)), MODEL_NAMES, rotation=20, ha="right")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Backtest scores, equal weight per area")
    fig.tight_layout()
    save_figure(fig, folder / "03_model_metrics.png")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for model in MODEL_NAMES:
        values = by_horizon[by_horizon.model.eq(model)].sort_values("horizon")
        for ax, column in zip(axes, ("rmse", "mape")):
            ax.plot(values.horizon, values[column], marker="o", color=COLORS[model], label=model)
    for ax, title in zip(axes, ("Pooled RMSE", "Pooled MAPE (%)")):
        ax.set(xticks=[1, 2, 3, 4], xlabel="Weeks ahead", title=title)
        ax.grid(alpha=0.2)
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    save_figure(fig, folder / "04_error_by_horizon.png")
