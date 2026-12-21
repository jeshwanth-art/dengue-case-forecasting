"""Select Prophet settings on validation data and evaluate the frozen winner."""

import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd

from src.data import load_panel
from src.models import SEED
from src.prophet_revision import run_revision

if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    np.random.seed(SEED)
    original = pd.read_csv("results/forecasts.csv", parse_dates=["origin", "week_start"])
    run_revision(load_panel(), original)
