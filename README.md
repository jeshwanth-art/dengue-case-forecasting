# Dengue case forecasting

Weekly notified dengue cases were forecast for 8 Brazilian municipalities using expanding-window backtests. **ARIMA** had the lowest mean area RMSE, at **105.97 cases**, compared with **114.23** for the naive baseline. Results describe this historical test period.

## Public-health context

Short-horizon forecasts can help local teams plan staffing and surveillance capacity. Performance can vary substantially with outbreak size, reporting practices and location. This project evaluates a simple, reproducible forecasting workflow using aggregated public counts.

## Data and exploratory analysis

The source is [InfoDengue](https://info.dengue.mat.br/services/api), accessed through its [CSV API](https://info.dengue.mat.br/services/api/doc). The target is `casos`, the notified count, indexed by the Sunday start of the epidemiological week. The panel spans **2010-01-03** through **2026-10-11** and contains **876 weeks per area**. The source common end was 2026-12-06, with the latest 8 weeks removed for reporting delay.

The processed snapshot contains only area, week and notified counts. Full API responses are not stored. The API documentation did not identify a formal data licence when reviewed. The snapshot is attributed to InfoDengue, and the code licence does not grant rights in third-party data. The [source citation](https://info.dengue.mat.br/informacoes/) is Codeço, Coelho, Cruz, Oliveira, Castro and Bastos, *Infodengue: A nowcasting system for the surveillance of arboviruses in Brazil*, 2018, [doi:10.1016/j.respe.2018.05.408](https://doi.org/10.1016/j.respe.2018.05.408).

The data check recorded 0 duplicate removals and 0 isolated-gap interpolations. [EDA summary](results/eda_summary.csv) includes zero counts and the peak mean month for each area.

![Weekly case series and held-out period](results/figures/01_series.png)

![Normalized monthly seasonal patterns](results/figures/05_seasonality.png)

## Method and evaluation

- The initial training window ends on **2025-10-12**. The final **52 weeks**, from **2025-10-19** to **2026-10-11**, form the test period.
- Every 4 weeks, each model is fitted using the expanding history and forecasts the next 4 weeks. This produces 13 origins per area.
- Naive carries forward the latest count. Seasonal naive uses the observation 52 weeks earlier.
- ARIMA uses log1p counts. The lowest-AIC converged order is selected per area on the initial training window, searching p from 0 to 3, d from 0 to 1 and q from 0 to 2. The selected order is refitted at each origin.
- Prophet uses log1p counts with yearly seasonality enabled and weekly and daily seasonality disabled. Both fitted models use expm1 to return to the count scale and clip negative predictions to zero.
- Failed fits use the naive forecast and are logged. There were **0 failed model-origin fits** and **0 fallback forecast points**. MAPE excludes **0 zero actuals** out of **416 area-week targets** per model.

RMSE is the square root of the mean squared error. MAPE is the mean absolute percentage error over positive actuals. The table averages each metric across areas with equal weight. Relative RMSE is the mean of each area’s RMSE divided by its naive RMSE. Ties count for each model with the lowest area RMSE. Pooled metrics and horizon scores are also available in the results.

## Results

| Model | Mean RMSE | Mean MAPE | Relative RMSE | Areas with lowest RMSE |
|---|---:|---:|---:|---:|
| Naive | 114.23 | 22.58% | 1.000 | 3/8 |
| Seasonal naive | 951.87 | 90.70% | 4.971 | 0/8 |
| ARIMA | 105.97 | 21.92% | 0.964 | 5/8 |
| Prophet | 2,494.63 | 244.33% | 13.295 | 0/8 |

- **ARIMA** had the lowest mean area RMSE at 105.97 cases.
- ARIMA had 7.2% lower mean RMSE than naive and beat it in 5 of 8 areas.
- Prophet had 2083.9% higher mean RMSE than naive and beat it in 0 of 8 areas.
- For ARIMA, pooled RMSE was 131.47 at one week and 210.17 at 4 weeks.
- São Paulo had the highest historical mean at 2,479.6 cases per week. Its highest average calendar month was April.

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

- A fixed 52-week lag approximates annual seasonality despite occasional extra epidemiological weeks.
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
