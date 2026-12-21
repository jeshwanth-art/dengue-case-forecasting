"""Build and execute the results walkthrough from the project root."""

from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

NOTEBOOK = Path("notebooks/walkthrough.ipynb")


def build_notebook():
    """Create a concise notebook that calls the same functions as the pipeline."""
    notebook = nbf.v4.new_notebook()
    notebook.metadata.kernelspec = {"display_name": "Python 3", "language": "python", "name": "python3"}
    markdown = nbf.v4.new_markdown_cell
    code = nbf.v4.new_code_cell
    notebook.cells = [
        markdown("# Weekly dengue forecasting\n\nThis walkthrough follows the processed municipal panel through descriptive analysis, model selection and rolling forecast evaluation."),
        code("from pathlib import Path\nimport os\nimport sys\nimport pandas as pd\nfrom IPython.display import Image, display\n\nroot = Path.cwd()\nif not (root / 'src').is_dir():\n    root = root.parent\nsys.path.insert(0, str(root))\nos.chdir(root)\nfrom src.data import load_panel\nfrom src.plots import eda_summary\nfrom src.evaluate import split_origins, summarize\n\npanel = load_panel()\nfigures = Path('results/figures')"),
        markdown("## Data and seasonality\n\nCounts are notified cases by epidemiological week. The panel uses a fixed historical snapshot and excludes the latest reporting weeks."),
        code("display(eda_summary(panel).round(2))"),
        code("display(Image(filename=str(figures / '01_series.png')))\ndisplay(Image(filename=str(figures / '05_seasonality.png')))"),
        markdown("## Models and evaluation\n\nThe naive and seasonal naive forecasts use observed history. ARIMA orders are selected using the initial training period. ARIMA and Prophet are refitted at each expanding origin. The models use log-transformed counts and return forecasts on the original scale."),
        code("area = panel.area.iloc[0]\nseries = panel[panel.area.eq(area)].sort_values('week_start')\norigins = split_origins(len(series))\nprint(f'{len(origins)} origins for {area}; first training endpoint: {series.week_start.iloc[origins[0] - 1].date()}')\norders = pd.read_csv('results/arima_orders.csv')\ndisplay(orders)"),
        markdown("## Results\n\nScores are calculated from the saved rolling forecasts. MAPE excludes zero actuals. The summary gives each area equal weight."),
        code("forecasts = pd.read_csv('results/forecasts.csv', parse_dates=['origin', 'week_start'])\nby_area, by_horizon, summary = summarize(forecasts)\ndisplay(summary.round(3))"),
        code("display(Image(filename=str(figures / '03_model_metrics.png')))\ndisplay(Image(filename=str(figures / '04_error_by_horizon.png')))"),
        code("display(Image(filename=str(figures / '02_forecast_vs_actual.png')))"),
        markdown("## Interpretation\n\nCompare the model rankings with the area-level results before drawing planning conclusions. Reporting revisions, changes in surveillance and the absence of climate inputs limit operational interpretation."),
        code("display(by_area.sort_values(['area', 'rmse'])[['area', 'model', 'rmse', 'mape', 'zero_weeks', 'fallback_points']].round(3))"),
    ]
    NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, NOTEBOOK)


def execute_notebook():
    """Execute the walkthrough and save its outputs in place."""
    if not NOTEBOOK.exists():
        build_notebook()
    notebook = nbf.read(NOTEBOOK, as_version=4)
    executor = ExecutePreprocessor(timeout=180, kernel_name="python3")
    executor.preprocess(notebook, {"metadata": {"path": str(Path.cwd())}})
    nbf.write(notebook, NOTEBOOK)
