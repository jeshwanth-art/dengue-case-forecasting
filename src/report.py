"""Generate the README from the preserved and revised result tables."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .data import load_panel
from .models import HORIZON, SEASON, TEST_WEEKS
from .prophet_revision import CONFIGURATIONS


def write_readme():
    """Write reproducible claims, including the uncertainty of the ARIMA comparison."""
    out = Path("results")
    summary = pd.read_csv(out / "comparison_summary.csv").set_index("model")
    original = pd.read_csv(out / "metrics_summary.csv").set_index("model")
    bootstrap = pd.read_csv(out / "bootstrap_arima_vs_naive_summary.csv").iloc[0]
    selection = json.loads((out / "prophet_selection.json").read_text(encoding="utf-8"))
    scores = pd.read_csv(out / "prophet_selection_scores.csv").set_index("config")
    study = pd.read_csv(out / "study_metadata.csv").iloc[0]
    panel = load_panel()
    dates = pd.DatetimeIndex(panel.week_start.unique()).sort_values()
    assert str(dates[0].date()) == study.panel_start and str(dates[-1].date()) == study.panel_end
    assert len(dates) == study.weeks_per_area and panel.area.nunique() == study.areas
    n_areas = panel.area.nunique()
    naive, arima = summary.loc["Naive"], summary.loc["ARIMA"]
    pooled_change = (1 - arima.pooled_rmse / naive.pooled_rmse) * 100
    relative_change = (1 - arima.mean_relative_rmse) * 100
    noise = ("distinguishable from zero under this block bootstrap" if bootstrap.excludes_zero else
             "not distinguishable from noise under this block bootstrap")
    options = selection["options"]
    fourier = 10 if options["yearly_seasonality"] is True else options["yearly_seasonality"]
    growth = options["growth"]
    cp = options.get("changepoint_prior_scale")
    settings = f"{growth} growth and yearly Fourier order {fourier}"
    if cp is not None:
        settings += f", with changepoint prior scale {cp:g}"
    revised = summary.loc["Prophet (revised)"]
    selected_score = scores.loc[selection["config"]]
    default_score = scores.loc["linear_cp005_f10"]
    default_options = CONFIGURATIONS["linear_cp005_f10"]
    default_fourier = 10 if default_options["yearly_seasonality"] is True else default_options["yearly_seasonality"]
    table = ["| Model | Pooled RMSE | Mean area RMSE | Mean relative RMSE | Mean MAPE |",
             "|---|---:|---:|---:|---:|"]
    for model, row in summary.iterrows():
        table.append(f"| {model} | {row.pooled_rmse:,.2f} | {row.mean_area_rmse:,.2f} | "
                     f"{row.mean_relative_rmse:.3f} | {row.mean_mape:.2f}% |")
    table_text = "\n".join(table)
    old = original.loc["Prophet"]
    default = summary.loc["Prophet (default)"]
    assert abs(old.mean_rmse - default.mean_area_rmse) < 1e-6
    readme = f"""# Dengue case forecasting

This project compares rolling forecasts of notified dengue cases across {n_areas} Brazilian municipalities. ARIMA's observed pooled RMSE was **{arima.pooled_rmse:,.2f}** versus **{naive.pooled_rmse:,.2f}** for naive forecasting. Its mean relative RMSE was **{arima.mean_relative_rmse:.3f}** versus **{naive.mean_relative_rmse:.3f}**. The paired bootstrap difference was {bootstrap.difference_arima_minus_naive:,.2f} cases with a 95% interval of [{bootstrap.ci_lower:,.2f}, {bootstrap.ci_upper:,.2f}], so the difference was **{noise}**.

## Data

[InfoDengue](https://info.dengue.mat.br/services/api) provides weekly notified counts through its [CSV API](https://info.dengue.mat.br/services/api/doc). The target is `casos`, indexed by the Sunday start of the epidemiological week. The processed snapshot spans {study.panel_start} to {study.panel_end} and contains {int(study.weeks_per_area)} weeks per area. The latest {int(study.reporting_lag_weeks)} source weeks were removed for reporting delay.

The snapshot contains only area, week and notified counts. Full API responses are not stored. The API documentation did not identify a formal data licence when reviewed. The data are attributed to InfoDengue and the code licence does not grant rights in third-party data. The [source citation](https://info.dengue.mat.br/informacoes/) is Codeço, Coelho, Cruz, Oliveira, Castro and Bastos, *Infodengue: A nowcasting system for the surveillance of arboviruses in Brazil*, 2018, [doi:10.1016/j.respe.2018.05.408](https://doi.org/10.1016/j.respe.2018.05.408).

![Weekly series with test period shaded](results/figures/01_series.png)

![Monthly seasonal patterns](results/figures/05_seasonality.png)

## Evaluation

The final {TEST_WEEKS} weeks, from {dates[-TEST_WEEKS].date()} to {dates[-1].date()}, form the test year. Every {HORIZON} weeks, models use the expanding history to forecast the next {HORIZON} weeks. The preceding {TEST_WEEKS} weeks form the validation year. ARIMA order selection uses only the initial training window. ARIMA and Prophet use log1p counts, followed by one expm1 transformation and clipping at zero. Failed fits use naive forecasts and are logged.

Pooled RMSE is the square root of mean squared error across all area-week targets. Large count errors carry more weight, so large cities can dominate it. Mean relative RMSE first divides each city's RMSE by its naive RMSE, then averages those ratios equally across cities. A value below one favors the model on this scale-free measure. Mean MAPE averages area-level percentage errors and excludes zero actuals. Mean area RMSE is also shown to preserve the original reporting measure.

## Test results

{table_text}

The default Prophet results are preserved in [the original metrics](results/metrics_summary.csv) and [original forecasts](results/forecasts.csv). The table adds the validation-selected revision. [Comparison data](results/comparison_summary.csv), [area scores](results/comparison_by_area.csv), [horizon scores](results/comparison_by_horizon.csv) and [forecasts](results/comparison_forecasts.csv) support the figures.

![Pooled and relative RMSE by model](results/figures/07_comparison.png)

## Prophet diagnosis and revision

The [diagnosis](docs/prophet_diagnosis.md) verified the target dates, horizons, cutoffs and inverse transformation. The default model combined an elevated fitted log trend with a positive yearly contribution. Exponentiation amplified the resulting forecasts. Short-horizon trend extrapolation was modest. The largest errors clustered in a few origins, and errors exceeded naive at most origins.

The default used {default_options['growth']} growth, changepoint prior scale {default_options['changepoint_prior_scale']:g} and yearly Fourier order {default_fourier}. The [selection protocol](docs/prophet_selection_protocol.md) fixed the candidate settings before validation. The selected configuration used {settings}. Validation pooled and mean relative RMSE were {selected_score.pooled_rmse:,.2f} and {selected_score.mean_relative_rmse:.3f} for the selection, compared with {default_score.pooled_rmse:,.2f} and {default_score.mean_relative_rmse:.3f} for the default. Selection used only the validation year, with the chosen settings evaluated on the test year. See [validation scores](results/prophet_selection_scores.csv) and [the frozen selection](results/prophet_selection.json).

The revised model's test pooled RMSE was {revised.pooled_rmse:,.2f} and its mean relative RMSE was {revised.mean_relative_rmse:.3f}. Naive scored {naive.pooled_rmse:,.2f} and {naive.mean_relative_rmse:.3f}. The revision remained worse than naive on both measures.

![Five largest default Prophet error blocks](results/figures/06_prophet_worst_origins.png)

## Uncertainty and seasonal naive

The paired bootstrap resamples {int(bootstrap.blocks)} area-origin blocks with replacement, retaining all horizons and both models in each block. Across {int(bootstrap.resamples):,} resamples, the pooled RMSE difference is ARIMA minus naive. The observed relative RMSE is {arima.mean_relative_rmse:.3f} for ARIMA and {naive.mean_relative_rmse:.3f} for naive. The observed pooled reduction is {pooled_change:.1f}% and the reduction in mean relative RMSE is {relative_change:.1f}%. The interval above is conditional on this test year and treats blocks as independent. Dependence across origins and cities can make it optimistic.

![Paired bootstrap distribution](results/figures/08_bootstrap.png)

Seasonal naive repeats the count from {SEASON} weeks earlier. Epidemics can begin at different times and reach different sizes across years. A fixed lag can therefore carry a large outbreak into a quiet period or miss a new surge. The original [model scores](results/metrics_by_area.csv) show the area-level variation.

## Limitations

- Notified cases can be delayed, revised or undercounted. The snapshot contains retrospective revisions and cannot reconstruct the data available in real time.
- One validation year and one test year provide limited evidence about other epidemic conditions. The revised setting was selected on the validation year.
- RMSE depends on scale. MAPE is sensitive to small counts and excludes zero counts.
- Forecasts use case history alone and have no bias correction or uncertainty intervals.

## Assumptions

- A {SEASON}-week lag approximates annual seasonality despite occasional extra epidemiological weeks.
- Isolated gaps are interpolated and rounded. A final imputed training value is replaced by the preceding observation at an origin.
- The committed snapshot and original results are preserved for reproducibility. The full pipeline checks the original results in a separate output directory.

## Reproduce

Use Python 3.11 from the repository root.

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

The pipeline reproduces the original comparison, diagnoses the default model, selects on validation data, evaluates the frozen choice and executes the [walkthrough](notebooks/walkthrough.ipynb). Use `python run_all.py --quick` for a separate smoke test. The original default figures and tables remain in `results/`.

## Repository layout

```text
data/processed/                 Attributed panel and quality log
src/models.py                   Original models
src/evaluate.py                 Time-ordered evaluation
src/prophet_diagnostics.py       Default model checks
src/prophet_revision.py          Validation selection and bootstrap
src/plots.py                    Figures
src/report.py                   README generation
docs/                           Diagnosis and selection protocol
notebooks/                      Executed walkthrough
results/                        Original and revised results
tests/                          Automated checks
run_all.py                      Pipeline entry point
```

## Next steps

Evaluate additional held-out years and historical data vintages. Consider forecast intervals and additional covariates after establishing comparable baselines.

Code is available under the [MIT licence](LICENSE).
"""
    Path("README.md").write_text(readme, encoding="utf-8")
