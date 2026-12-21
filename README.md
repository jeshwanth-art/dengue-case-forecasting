# Dengue case forecasting

This project compares rolling forecasts of notified dengue cases across 8 Brazilian municipalities. ARIMA's observed pooled RMSE was **166.98** versus **184.16** for naive forecasting. Its mean relative RMSE was **0.964** versus **1.000**. The paired bootstrap difference was -17.18 cases with a 95% interval of [-54.50, 23.63], so the difference was **not distinguishable from noise under this block bootstrap**.

## Data

[InfoDengue](https://info.dengue.mat.br/services/api) provides weekly notified counts through its [CSV API](https://info.dengue.mat.br/services/api/doc). The target is `casos`, indexed by the Sunday start of the epidemiological week. The processed snapshot spans 2010-01-03 to 2026-10-11 and contains 876 weeks per area. The latest 8 source weeks were removed for reporting delay.

The snapshot contains only area, week and notified counts. Full API responses are not stored. The API documentation did not identify a formal data licence when reviewed. The data are attributed to InfoDengue and the code licence does not grant rights in third-party data. The [source citation](https://info.dengue.mat.br/informacoes/) is Codeço, Coelho, Cruz, Oliveira, Castro and Bastos, *Infodengue: A nowcasting system for the surveillance of arboviruses in Brazil*, 2018, [doi:10.1016/j.respe.2018.05.408](https://doi.org/10.1016/j.respe.2018.05.408).

![Weekly series with test period shaded](results/figures/01_series.png)

![Monthly seasonal patterns](results/figures/05_seasonality.png)

## Evaluation

The final 52 weeks, from 2025-10-19 to 2026-10-11, form the test year. Every 4 weeks, models use the expanding history to forecast the next 4 weeks. The preceding 52 weeks form the validation year. ARIMA order selection uses only the initial training window. ARIMA and Prophet use log1p counts, followed by one expm1 transformation and clipping at zero. Failed fits use naive forecasts and are logged.

Pooled RMSE is the square root of mean squared error across all area-week targets. Large count errors carry more weight, so large cities can dominate it. Mean relative RMSE first divides each city's RMSE by its naive RMSE, then averages those ratios equally across cities. A value below one favors the model on this scale-free measure. Mean MAPE averages area-level percentage errors and excludes zero actuals. Mean area RMSE is also shown to preserve the original reporting measure.

## Test results

| Model | Pooled RMSE | Mean area RMSE | Mean relative RMSE | Mean MAPE |
|---|---:|---:|---:|---:|
| Naive | 184.16 | 114.23 | 1.000 | 22.58% |
| Seasonal naive | 2,210.71 | 951.87 | 4.971 | 90.70% |
| ARIMA | 166.98 | 105.97 | 0.964 | 21.92% |
| Prophet (default) | 5,497.94 | 2,494.63 | 13.295 | 244.33% |
| Prophet (revised) | 808.85 | 420.35 | 3.179 | 67.78% |

The default Prophet results are preserved in [the original metrics](results/metrics_summary.csv) and [original forecasts](results/forecasts.csv). The table adds the validation-selected revision. [Comparison data](results/comparison_summary.csv), [area scores](results/comparison_by_area.csv), [horizon scores](results/comparison_by_horizon.csv) and [forecasts](results/comparison_forecasts.csv) support the figures.

![Pooled and relative RMSE by model](results/figures/07_comparison.png)

## Prophet diagnosis and revision

The [diagnosis](docs/prophet_diagnosis.md) verified the target dates, horizons, cutoffs and inverse transformation. The default model combined an elevated fitted log trend with a positive yearly contribution. Exponentiation amplified the resulting forecasts. Short-horizon trend extrapolation was modest. The largest errors clustered in a few origins, and errors exceeded naive at most origins.

The default used linear growth, changepoint prior scale 0.05 and yearly Fourier order 10. The [selection protocol](docs/prophet_selection_protocol.md) fixed the candidate settings before validation. The selected configuration used flat growth and yearly Fourier order 3. Validation pooled and mean relative RMSE were 2,876.31 and 3.212 for the selection, compared with 4,132.86 and 9.692 for the default. Selection used only the validation year, with the chosen settings evaluated on the test year. See [validation scores](results/prophet_selection_scores.csv) and [the frozen selection](results/prophet_selection.json).

The revised model's test pooled RMSE was 808.85 and its mean relative RMSE was 3.179. Naive scored 184.16 and 1.000. The revision remained worse than naive on both measures.

![Five largest default Prophet error blocks](results/figures/06_prophet_worst_origins.png)

## Uncertainty and seasonal naive

The paired bootstrap resamples 104 area-origin blocks with replacement, retaining all horizons and both models in each block. Across 2,000 resamples, the pooled RMSE difference is ARIMA minus naive. The observed relative RMSE is 0.964 for ARIMA and 1.000 for naive. The observed pooled reduction is 9.3% and the reduction in mean relative RMSE is 3.6%. The interval above is conditional on this test year and treats blocks as independent. Dependence across origins and cities can make it optimistic.

![Paired bootstrap distribution](results/figures/08_bootstrap.png)

Seasonal naive repeats the count from 52 weeks earlier. Epidemics can begin at different times and reach different sizes across years. A fixed lag can therefore carry a large outbreak into a quiet period or miss a new surge. The original [model scores](results/metrics_by_area.csv) show the area-level variation.

## Limitations

- Notified cases can be delayed, revised or undercounted. The snapshot contains retrospective revisions and cannot reconstruct the data available in real time.
- One validation year and one test year provide limited evidence about other epidemic conditions. The revised setting was selected on the validation year.
- RMSE depends on scale. MAPE is sensitive to small counts and excludes zero counts.
- Forecasts use case history alone and have no bias correction or uncertainty intervals.

## Assumptions

- A 52-week lag approximates annual seasonality despite occasional extra epidemiological weeks.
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
