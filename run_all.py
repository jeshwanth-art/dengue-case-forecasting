"""Run the weekly dengue forecasting project from the repository root."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

# Avoid oversubscribing numerical libraries during repeated model fits.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

from src.data import load_panel
from src.models import SEED
from src.pipeline import run_forecast
import numpy as np
import pandas as pd


def verify_original():
    """Check the rerun against the preserved original results."""
    for name in ("forecasts", "metrics_by_area", "metrics_by_horizon", "metrics_summary",
                 "arima_orders", "arima_aic", "fallbacks"):
        saved = pd.read_csv(Path("results") / f"{name}.csv")
        rerun = pd.read_csv(Path("results/reproduction") / f"{name}.csv")
        pd.testing.assert_frame_equal(saved, rerun, check_dtype=False, rtol=1e-7, atol=1e-6)
    print("Original results reproduced without modifying the saved files.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Run two areas and three origins in results/quick")
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    np.random.seed(SEED)
    started = time.monotonic()
    panel = load_panel()
    from src.prophet_revision import run_revision

    if args.quick:
        run_forecast(quick=True, panel=panel)
        original = pd.read_csv("results/quick/forecasts.csv", parse_dates=["origin", "week_start"])
        run_revision(panel, original, Path("results/quick/revision"), quick=True)
    else:
        from src.prophet_diagnostics import diagnose
        from src.notebook import execute_notebook
        from src.report import write_readme

        run_forecast(out=Path("results/reproduction"), panel=panel)
        verify_original()
        original = pd.read_csv("results/forecasts.csv", parse_dates=["origin", "week_start"])
        diagnose(panel, original)
        run_revision(panel, original)
        execute_notebook()
        write_readme()
    print(f"Completed in {time.monotonic() - started:.1f} seconds.", flush=True)


if __name__ == "__main__":
    main()
