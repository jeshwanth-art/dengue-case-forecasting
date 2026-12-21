# Default Prophet diagnosis

## Scope

The default model was refitted on expanding history at each origin in the validation and test years. Each forecast contains only the next 4 weeks. The validation year immediately precedes the test year. The test forecasts matched the original saved forecasts. These diagnostics describe the default model and were not used to rank alternatives.

## Alignment checks

[Alignment checks](../results/prophet_alignment_checks.csv) confirm that the saved actuals match the panel, forecast dates match their horizons, all original models share cutoffs and targets, and the inverse log transform is applied once. The original fitting code passes only the history ending at each origin.

## Failure pattern

| Period | Default pooled RMSE | Naive pooled RMSE | Origins worse than naive | Share of squared error in worst five origins |
|---|---:|---:|---:|---:|
| Validation | 4,132.86 | 913.42 | 97/104 | 78.9% |
| Test | 5,497.94 | 184.16 | 89/104 | 92.6% |

The errors are widespread across origins, with a few blocks dominating squared error. The largest test forecast was 41,705 cases for São Paulo on 2026-04-19, against 3,935 notified cases. Its log trend at the origin was 9.136, the forecast-week trend was 9.175, and the yearly contribution was 1.463. On the count-plus-one scale, the yearly term multiplied the trend-only forecast by 4.32. The preceding 52 weeks included a peak of 18,471 cases, with 4,518 at the origin.

The largest absolute change in the log trend over a test forecast horizon was 0.072. The largest positive yearly contribution was 1.463 log units. The short-horizon trend extrapolation itself was modest. The fitted trend level and positive seasonal contribution combine before exponentiation, which amplifies high forecasts. The pattern is consistent with a flexible trend and a high-order yearly component responding to irregular epidemic peaks. The decomposition alone cannot establish which component caused the errors.

The default yearly component uses 10 sine/cosine pairs. A restricted trend and lower Fourier order are candidates for validation. Only the validation year will select a configuration.

![Five largest default error blocks](../results/figures/06_prophet_worst_origins.png)

The five blocks are ranked by summed squared error across the next 4 weeks, pooling validation and test origins. See [per-origin errors](../results/prophet_diagnostics_by_origin.csv), [per-area errors](../results/prophet_diagnostics_by_area.csv), [point components](../results/prophet_diagnostics_points.csv) and [period summaries](../results/prophet_diagnosis_summary.csv).
