"""Generate the README from the saved analysis outputs."""

from __future__ import annotations

import json
from calendar import month_name
from pathlib import Path

import pandas as pd

from .data import REPORTING_LAG_WEEKS, load_panel
from .models import HORIZON, SEASON, TEST_WEEKS


def write_readme():
    """Write the narrative and tables using the current result files."""
    results = Path("results")
    summary = pd.read_csv(results / "metrics_summary.csv").set_index("model")
    areas = pd.read_csv(results / "metrics_by_area.csv")
    horizons = pd.read_csv(results / "metrics_by_horizon.csv")
    eda = pd.read_csv(results / "eda_summary.csv")
    failures = pd.read_csv(results / "fallbacks.csv")
    audit = pd.read_csv("data/processed/quality_log.csv")
    metadata = json.loads(Path("data/processed/panel_metadata.json").read_text(encoding="utf-8"))
    panel = load_panel()
    dates = panel.week_start.drop_duplicates().sort_values().reset_index(drop=True)
    test_start, test_end = dates.iloc[-TEST_WEEKS], dates.iloc[-1]
    train_end = dates.iloc[-TEST_WEEKS - 1]
    n_areas = panel.area.nunique()
    leader = summary.mean_rmse.idxmin()
    naive = summary.loc["Naive"]
    leading = summary.loc[leader]
    pivot = areas.pivot(index="area", columns="model", values="rmse")

    def comparison(model):
        wins = int((pivot[model] < pivot["Naive"]).sum())
        diff = (summary.loc[model, "mean_rmse"] / naive.mean_rmse - 1) * 100
        direction = "lower" if diff < 0 else "higher" if diff > 0 else "different by"
        return (f"{model} had {abs(diff):.1f}% {direction} mean RMSE than naive "
                f"and beat it in {wins} of {n_areas} areas.")

    lines = ["| Model | Mean RMSE | Mean MAPE | Relative RMSE | Areas with lowest RMSE |",
             "|---|---:|---:|---:|---:|"]
    for model, row in summary.iterrows():
        lines.append(f"| {model} | {row.mean_rmse:,.2f} | {row.mean_mape:.2f}% | "
                     f"{row.mean_rmse_relative_to_naive:.3f} | {int(row.areas_lowest_rmse)}/{n_areas} |")
    table = "\n".join(lines)
    leader_h = horizons[horizons.model.eq(leader)].set_index("horizon")
    zero = int(summary.loc["Naive", "zero_weeks"])
    points = int(summary.loc["Naive", "n"])
    fallback_points = int(summary.fallback_points.sum())
    peak = eda.loc[eda.mean_cases.idxmax()]
    gap_count = int(audit.issue.eq("isolated_gap_interpolated").sum())
    duplicate_count = int(audit.issue.eq("duplicate_removed").sum())
    findings = [
        f"**{leader}** had the lowest mean area RMSE at {leading.mean_rmse:,.2f} cases.",
        comparison("ARIMA"),
        comparison("Prophet"),
        (f"For {leader}, pooled RMSE was {leader_h.loc[1, 'rmse']:,.2f} at one week "
         f"and {leader_h.loc[HORIZON, 'rmse']:,.2f} at {HORIZON} weeks."),
        (f"{peak.area} had the highest historical mean at {peak.mean_cases:,.1f} cases per week. "
         f"Its highest average calendar month was {month_name[int(peak.peak_mean_month)]}."),
    ]
    findings_text = "\n".join(f"- {item}" for item in findings)
    readme = f"""# Dengue case forecasting

Weekly notified dengue cases were forecast for {n_areas} Brazilian municipalities using expanding-window backtests. **{leader}** had the lowest mean area RMSE, at **{leading.mean_rmse:,.2f} cases**, compared with **{naive.mean_rmse:,.2f}** for the naive baseline. Results describe this historical test period.

## Public-health context

Short-horizon forecasts can help local teams plan staffing and surveillance capacity. Performance can vary substantially with outbreak size, reporting practices and location. This project evaluates a simple, reproducible forecasting workflow using aggregated public counts.

## Data and exploratory analysis

The source is [InfoDengue](https://info.dengue.mat.br/services/api), accessed through its [CSV API](https://info.dengue.mat.br/services/api/doc). The target is `casos`, the notified count, indexed by the Sunday start of the epidemiological week. The panel spans **{dates.iloc[0].date()}** through **{dates.iloc[-1].date()}** and contains **{len(dates)} weeks per area**. The source common end was {metadata['source_common_last_week']}, with the latest {REPORTING_LAG_WEEKS} weeks removed for reporting delay.

The processed snapshot contains only area, week and notified counts. Full API responses are not stored. The API documentation did not identify a formal data licence when reviewed. The snapshot is attributed to InfoDengue, and the code licence does not grant rights in third-party data. The [source citation](https://info.dengue.mat.br/informacoes/) is Codeço, Coelho, Cruz, Oliveira, Castro and Bastos, *Infodengue: A nowcasting system for the surveillance of arboviruses in Brazil*, 2018, [doi:10.1016/j.respe.2018.05.408](https://doi.org/10.1016/j.respe.2018.05.408).

The data check recorded {duplicate_count} duplicate removals and {gap_count} isolated-gap interpolations. [EDA summary](results/eda_summary.csv) includes zero counts and the peak mean month for each area.

![Weekly case series and held-out period](results/figures/01_series.png)

![Normalized monthly seasonal patterns](results/figures/05_seasonality.png)

## Method and evaluation

- The initial training window ends on **{train_end.date()}**. The final **{TEST_WEEKS} weeks**, from **{test_start.date()}** to **{test_end.date()}**, form the test period.
- Every {HORIZON} weeks, each model is fitted using the expanding history and forecasts the next {HORIZON} weeks. This produces {TEST_WEEKS // HORIZON} origins per area.
- Naive carries forward the latest count. Seasonal naive uses the observation {SEASON} weeks earlier.
- ARIMA uses log1p counts. The lowest-AIC converged order is selected per area on the initial training window, searching p from 0 to 3, d from 0 to 1 and q from 0 to 2. The selected order is refitted at each origin.
- Prophet uses log1p counts with yearly seasonality enabled and weekly and daily seasonality disabled. Both fitted models use expm1 to return to the count scale and clip negative predictions to zero.
- Failed fits use the naive forecast and are logged. There were **{len(failures)} failed model-origin fits** and **{fallback_points} fallback forecast points**. MAPE excludes **{zero} zero actuals** out of **{points} area-week targets** per model.

RMSE is the square root of the mean squared error. MAPE is the mean absolute percentage error over positive actuals. The table averages each metric across areas with equal weight. Relative RMSE is the mean of each area’s RMSE divided by its naive RMSE. Ties count for each model with the lowest area RMSE. Pooled metrics and horizon scores are also available in the results.

## Results

{table}

{findings_text}

![Forecasts and actuals for the lowest and highest RMSE areas of the leading model](results/figures/02_forecast_vs_actual.png)

![Model scores](results/figures/03_model_metrics.png)

![Errors by horizon](results/figures/04_error_by_horizon.png)

Detailed outputs are in [area metrics](results/metrics_by_area.csv), [horizon metrics](results/metrics_by_horizon.csv), [summary metrics](results/metrics_summary.csv) and [forecasts](results/forecasts.csv). The [AIC search](results/arima_aic.csv), [selected orders](results/arima_orders.csv) and [fallback log](results/fallbacks.csv) support inspection.

## Limitations

- Notified cases can be delayed, revised or undercounted. The historical snapshot contains retrospective revisions and cannot reproduce the data available in real time at each origin.
- Forecasts use case history alone. Climate, intervention and other covariates are outside the scope.
- One test year provides limited evidence about performance in other outbreak conditions.
- MAPE can be unstable for small positive counts and excludes zero counts. RMSE is scale-dependent.
- Back-transformed point forecasts have no bias correction or uncertainty intervals.

## Assumptions

- A fixed {SEASON}-week lag approximates annual seasonality despite occasional extra epidemiological weeks.
- Isolated missing weeks are linearly interpolated and rounded. At a forecast boundary, an interpolated final training value is replaced by the preceding observed value to avoid using future information. Areas with longer gaps are excluded and replacements are tried.
- The processed snapshot is the default input for reproducibility. A refresh uses the same source cutoff and may change results as historical counts are revised.
- Model settings are fixed before evaluation. No test-period tuning or random split is used.

## Reproduce

Use Python 3.11 and run these commands from the repository root.

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_all.py
.\.venv\Scripts\python.exe -m pytest -q
```

**macOS or Linux**

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run_all.py
.venv/bin/python -m pytest -q
```

The pipeline writes results, figures, the executed [walkthrough](notebooks/walkthrough.ipynb) and this README. Use `python run_all.py --quick` for a separate smoke test. Use `python run_all.py --refresh` to download the fixed source period again. A refresh can change the snapshot and scores.

## Repository layout

```text
data/processed/       Attributed panel, source metadata and quality log
src/data.py           Download and validation
src/models.py         Baselines, ARIMA and Prophet
src/evaluate.py       Rolling evaluation and metrics
src/plots.py          Exploratory and evaluation figures
src/pipeline.py       Output generation
src/notebook.py       Walkthrough execution
src/report.py         README generation
notebooks/            Executed walkthrough
results/              Forecasts, metrics and figures
tests/                Metric and time-order tests
run_all.py            Pipeline entry point
```

## Next steps

Evaluate multiple held-out years and collect historical data vintages for real-time backtests. Consider prediction intervals and additional covariates once a comparable baseline is established.

Code is available under the [MIT licence](LICENSE).
"""
    Path("README.md").write_text(readme, encoding="utf-8")
