# Prophet configuration selection

The default-model diagnosis motivated a restricted trend and a lower yearly Fourier order. The following candidates are fixed before evaluating alternatives.

| Name | Growth | Changepoint prior scale | Yearly Fourier order |
|---|---|---:|---:|
| flat_f3 | Flat | Unused | 3 |
| flat_f10 | Flat | Unused | 10 |
| linear_cp001_f3 | Linear | 0.01 | 3 |
| linear_cp001_f10 | Linear | 0.01 | 10 |
| linear_cp005_f3 | Linear | 0.05 | 3 |
| linear_cp005_f10 | Linear | 0.05 | 10 |

All candidates use the full expanding history, log1p counts, additive yearly seasonality, and no weekly or daily seasonality. All other Prophet settings retain their defaults. Forecasts use one inverse transformation and are clipped at zero.

Selection uses only the 52 weeks immediately before the test year. At each origin, fit on the history available then and forecast the next four weeks. Origins advance by four weeks. Select the lowest mean of the area-level RMSE ratios to naive. Break ties by pooled RMSE, then by candidate name. A failed fit uses the naive forecast and is counted.

The selected configuration is written to a selection file before the test backtest. Its test-year results are reported alongside the unchanged default results. Reproduction runs repeat this fixed procedure without using test-year errors for selection.
