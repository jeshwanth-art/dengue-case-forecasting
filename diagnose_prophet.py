"""Run the original Prophet diagnostics and print errors for every origin."""

import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd

from src.data import load_panel
from src.models import SEED
from src.prophet_diagnostics import diagnose

if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    np.random.seed(SEED)
    diagnose(load_panel(), pd.read_csv("results/forecasts.csv"))
