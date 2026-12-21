"""Build and execute the results walkthrough from the project root."""

from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

NOTEBOOK = Path("notebooks/walkthrough.ipynb")


def build_notebook():
    """Create the walkthrough from the current analysis template."""
    notebook = nbf.v4.new_notebook()
    notebook.metadata.kernelspec = {"display_name": "Python 3", "language": "python", "name": "python3"}
    markdown, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    notebook.cells = [
        markdown("# Weekly dengue forecasting\n\nThis walkthrough follows the municipal panel through diagnosis, validation and rolling test evaluation."),
        code("from pathlib import Path\nimport os\nimport sys\nimport pandas as pd\nfrom IPython.display import Image, display\n\nroot = Path.cwd()\nif not (root / 'src').is_dir():\n    root = root.parent\nsys.path.insert(0, str(root))\nos.chdir(root)\nfrom src.data import load_panel\nfrom src.plots import eda_summary\n\npanel = load_panel()\nfigures = Path('results/figures')"),
        markdown("## Data and seasonality\n\nCounts are notified cases by epidemiological week. The snapshot excludes the latest reporting weeks."),
        code("display(eda_summary(panel).round(2))\ndisplay(Image(filename=str(figures / '01_series.png')))\ndisplay(Image(filename=str(figures / '05_seasonality.png')))"),
        markdown("## Diagnose the original Prophet model\n\nCheck alignment and inspect the largest origin-level errors before selecting settings."),
        code("display(pd.read_csv('results/prophet_alignment_checks.csv'))\ndisplay(pd.read_csv('results/prophet_diagnosis_summary.csv').round(3))\ndisplay(Image(filename=str(figures / '06_prophet_worst_origins.png')))"),
        markdown("## Validation and selection\n\nThe candidate grid was fixed in the selection protocol. Scores use only the validation year. The chosen setting is frozen before the test backtest."),
        code("import json\nselection = json.loads(Path('results/prophet_selection.json').read_text(encoding='utf-8'))\nprint('Selected configuration:', selection['config'])\ndisplay(pd.read_csv('results/prophet_selection_scores.csv').round(3))"),
        markdown("## Test results\n\nPooled RMSE gives more weight to large errors. Mean relative RMSE gives each area equal weight after scaling by its naive RMSE."),
        code("summary = pd.read_csv('results/comparison_summary.csv')\ndisplay(summary.round(3))\ndisplay(Image(filename=str(figures / '07_comparison.png')))"),
        markdown("## Paired uncertainty\n\nThe bootstrap retains each area-origin block and pairs ARIMA with naive forecasts."),
        code("display(pd.read_csv('results/bootstrap_arima_vs_naive_summary.csv').round(3))\ndisplay(Image(filename=str(figures / '08_bootstrap.png')))"),
        markdown("## Area-level results\n\nInspect the differences across areas before drawing planning conclusions. Historical revisions and the limited evaluation period constrain interpretation."),
        code("display(pd.read_csv('results/comparison_by_area.csv')[['area', 'model', 'rmse', 'mape', 'relative_rmse']].round(3))"),
    ]
    for index, cell in enumerate(notebook.cells):
        cell.id = f"cell-{index:02d}"
    NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, NOTEBOOK)


def execute_notebook():
    """Execute and save the current walkthrough with its outputs."""
    build_notebook()
    notebook = nbf.read(NOTEBOOK, as_version=4)
    executor = ExecutePreprocessor(timeout=180, kernel_name="python3", record_timing=False)
    executor.preprocess(notebook, {"metadata": {"path": str(Path.cwd())}})
    nbf.write(notebook, NOTEBOOK)
