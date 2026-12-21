"""Run the weekly dengue forecasting project from the repository root."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

# Avoid oversubscribing numerical libraries during repeated model fits.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

from src.models import SEED
from src.pipeline import run_forecast
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Run two areas and three origins in results/quick")
    parser.add_argument("--refresh", action="store_true", help="Download a new snapshot of the fixed source period")
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    np.random.seed(SEED)
    started = time.monotonic()
    run_forecast(quick=args.quick, refresh=args.refresh)
    if not args.quick:
        from src.notebook import execute_notebook
        from src.report import write_readme

        execute_notebook()
        write_readme()
    print(f"Completed in {time.monotonic() - started:.1f} seconds.", flush=True)


if __name__ == "__main__":
    main()
