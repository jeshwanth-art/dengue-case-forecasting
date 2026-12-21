"""Download and validate a weekly municipal panel from InfoDengue."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

PANEL_PATH = Path("data/processed/panel.csv")
AUDIT_PATH = Path("data/processed/quality_log.csv")
METADATA_PATH = Path("data/processed/panel_metadata.json")
API_URL = "https://info.dengue.mat.br/api/alertcity"
FIRST_YEAR = 2010
LAST_YEAR = 2026
SOURCE_CUTOFF = pd.Timestamp("2026-12-06")
REPORTING_LAG_WEEKS = 8
MIN_WEEKS = 8 * 52
CITIES = {
    "Rio de Janeiro": "3304557",
    "São Paulo": "3550308",
    "Belo Horizonte": "3106200",
    "Salvador": "2927408",
    "Fortaleza": "2304400",
    "Recife": "2611606",
    "Brasília": "5300108",
    "Curitiba": "4106902",
}
REPLACEMENTS = {"Porto Alegre": "4314902", "Campinas": "3509502", "Manaus": "1302603"}


def make_session() -> requests.Session:
    """Retry transient API errors without repeatedly requesting successful data."""
    session = requests.Session()
    retry = Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504],
                  allowed_methods=["GET"], respect_retry_after_header=True)
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def fetch_range(session: requests.Session, code: str, first: int, last: int) -> pd.DataFrame:
    """Fetch reported cases by epidemiological-week start, excluding submunicipal rows."""
    params = dict(geocode=code, disease="dengue", format="csv", ew_start=1,
                  ew_end=53, ey_start=first, ey_end=last)
    response = session.get(API_URL, params=params, timeout=120)
    response.raise_for_status()
    frame = pd.read_csv(io.StringIO(response.content.decode("utf-8-sig")))
    date_col = next((c for c in ("data_iniSE", "data_ini_SE") if c in frame), None)
    if date_col is None or "casos" not in frame:
        raise ValueError(f"Unexpected InfoDengue columns for {code}: {list(frame.columns)}")
    if "Localidade_id" in frame:
        frame = frame[pd.to_numeric(frame["Localidade_id"], errors="coerce").fillna(0).eq(0)]
    data = pd.DataFrame({
        "week_start": pd.to_datetime(frame[date_col], errors="raise"),
        "cases": pd.to_numeric(frame["casos"], errors="raise"),
    })
    data = data[data["week_start"] <= SOURCE_CUTOFF].sort_values("week_start")
    if data["cases"].isna().any() or (data["cases"] < 0).any():
        raise ValueError(f"Missing or negative case values for {code}")
    if not data["week_start"].dt.dayofweek.eq(6).all():
        raise ValueError(f"Non-Sunday week start for {code}")
    return data


def fetch_city(session: requests.Session, code: str) -> pd.DataFrame:
    """Retry a failed or truncated multi-year response one year at a time."""
    try:
        data = fetch_range(session, code, FIRST_YEAR, LAST_YEAR)
        years = set(data["week_start"].dt.year)
        if (set(range(FIRST_YEAR, LAST_YEAR + 1)) <= years and not data.empty
                and data["week_start"].max() >= SOURCE_CUTOFF - pd.Timedelta(weeks=2)):
            return data
    except (requests.RequestException, ValueError):
        pass
    parts = [fetch_range(session, code, year, year) for year in range(FIRST_YEAR, LAST_YEAR + 1)]
    data = pd.concat(parts, ignore_index=True).sort_values("week_start")
    data.attrs["yearly_recovery"] = True
    return data


def clean_city(data: pd.DataFrame, area: str, weeks: pd.DatetimeIndex,
               audit: list[dict]) -> pd.DataFrame:
    """Remove identical duplicates and fill isolated gaps without bridging long gaps."""
    duplicate = data.duplicated("week_start", keep=False)
    for date, group in data[duplicate].groupby("week_start"):
        if group["cases"].nunique() != 1:
            raise ValueError(f"Conflicting duplicate for {area} on {date.date()}")
        audit.append(dict(area=area, issue="duplicate_removed", week_start=str(date.date()),
                          detail=f"{len(group) - 1} identical row(s)"))
    values = data.drop_duplicates("week_start").set_index("week_start")["cases"].reindex(weeks)
    missing = values.isna()
    if (missing & (missing.shift(1, fill_value=False) | missing.shift(-1, fill_value=False))).any():
        raise ValueError("Long gap")
    if missing.iloc[0] or missing.iloc[-1]:
        raise ValueError("Missing boundary week")
    filled = values.interpolate(method="linear").round()
    for date in values.index[missing]:
        audit.append(dict(area=area, issue="isolated_gap_interpolated",
                          week_start=str(date.date()), detail=f"rounded to {int(filled.loc[date])}"))
    return pd.DataFrame({"area": area, "week_start": weeks, "cases": filled.to_numpy(dtype=int)})


def download_panel() -> pd.DataFrame:
    """Select eight eligible areas and save their longest common, lagged weekly panel."""
    audit: list[dict] = []
    selected: dict[str, pd.DataFrame] = {}
    codes: dict[str, str] = {}
    with make_session() as session:
        for area, code in (CITIES | REPLACEMENTS).items():
            if len(selected) == len(CITIES):
                break
            try:
                data = fetch_city(session, code)
                if data.attrs.get("yearly_recovery"):
                    audit.append(dict(area=area, issue="yearly_download", week_start="",
                                      detail="Recovered a failed or incomplete multi-year response"))
                if len(data) < MIN_WEEKS:
                    raise ValueError("Insufficient history")
                # Screen the entire series for conflicting duplicates or long gaps.
                unique_dates = data["week_start"].drop_duplicates().sort_values()
                weeks = pd.date_range(unique_dates.iloc[0], unique_dates.iloc[-1], freq="7D")
                clean_city(data, area, weeks, [])
                selected[area], codes[area] = data, code
            except (ValueError, requests.RequestException, pd.errors.ParserError) as exc:
                audit.append(dict(area=area, issue="area_excluded", week_start="", detail=str(exc)))
    if len(selected) != len(CITIES):
        raise RuntimeError(f"Only {len(selected)} eligible cities. See source availability and retry.")
    start = max(d["week_start"].min() for d in selected.values())
    end = min(d["week_start"].max() for d in selected.values())
    weeks = pd.date_range(start, end, freq="7D")[:-REPORTING_LAG_WEEKS]
    if len(weeks) < MIN_WEEKS:
        raise RuntimeError("Common history is shorter than the required minimum.")
    panel = pd.concat([clean_city(d, area, weeks, audit) for area, d in selected.items()],
                      ignore_index=True)
    PANEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(PANEL_PATH, index=False, date_format="%Y-%m-%d")
    pd.DataFrame(audit, columns=["area", "issue", "week_start", "detail"]).to_csv(AUDIT_PATH, index=False)
    metadata = {
        "source": API_URL, "source_cutoff": str(SOURCE_CUTOFF.date()),
        "source_common_last_week": str(end.date()), "reporting_lag_weeks": REPORTING_LAG_WEEKS,
        "ibge_codes": codes, "start": str(weeks[0].date()), "end": str(weeks[-1].date()),
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return panel


def load_panel(refresh: bool = False) -> pd.DataFrame:
    """Load the attributed processed snapshot, or fetch it when absent or requested."""
    if refresh or not PANEL_PATH.exists():
        panel = download_panel()
    else:
        panel = pd.read_csv(PANEL_PATH, parse_dates=["week_start"])
    if panel.duplicated(["area", "week_start"]).any() or panel["cases"].isna().any():
        raise ValueError("Invalid processed panel")
    if (panel["cases"] < 0).any():
        raise ValueError("Negative case count")
    panel = panel.sort_values(["area", "week_start"]).reset_index(drop=True)
    if AUDIT_PATH.exists():
        audit = pd.read_csv(AUDIT_PATH)
        gaps = audit[audit.issue.eq("isolated_gap_interpolated")]
        panel.attrs["imputed_weeks"] = {(row.area, str(row.week_start)) for row in gaps.itertuples()}
    return panel
