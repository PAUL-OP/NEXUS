"""Historical market data ingestion using yfinance with local raw persistence."""

from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd
import yfinance as yf

from src.utils.helpers import ensure_directories, get_project_root, load_yaml_config
from src.utils.logging import get_logger

logger = get_logger(__name__)


def _normalize_yfinance_df(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize yfinance output to a clean, timezone-naive Date-indexed DataFrame."""
    if df is None or df.empty:
        return pd.DataFrame()

    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)

    out.columns = [str(c).strip() for c in out.columns]
    if not isinstance(out.index, pd.DatetimeIndex):
        out.index = pd.to_datetime(out.index)

    if out.index.tz is not None:
        out.index = out.index.tz_localize(None)

    out.index = out.index.normalize()
    out.index.name = "Date"
    out = out.sort_index()
    return out


def download_symbol(
    symbol: str,
    start_date: str,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    """Download daily historical OHLCV data for a symbol via yfinance."""
    logger.info("Downloading %s from %s to %s", symbol, start_date, end_date or "latest")
    df = yf.download(
        tickers=symbol,
        start=start_date,
        end=end_date,
        interval="1d",
        auto_adjust=False,
        progress=False,
        threads=False,
    )
    return _normalize_yfinance_df(df)


def ingest_market_data(
    years: Optional[int] = None,
    end_date: Optional[str] = None,
    save_raw: bool = True,
) -> dict[str, pd.DataFrame]:
    """Download RELIANCE.NS, NIFTY 50, and India VIX raw datasets."""
    settings = load_yaml_config("config/settings.yaml")
    data_cfg = settings["data"]

    target_years = years if years is not None else int(data_cfg.get("target_years", 5))
    end_dt = pd.Timestamp(end_date) if end_date else pd.Timestamp(datetime.now().date())
    start_dt = end_dt - timedelta(days=int(target_years * 365.25) + 30)
    start_str = start_dt.strftime("%Y-%m-%d")
    end_str = (end_dt + timedelta(days=1)).strftime("%Y-%m-%d")

    symbols = {
        "reliance": data_cfg["primary_symbol"],
        "nifty": data_cfg["benchmark_symbol"],
        "indiavix": data_cfg["vix_symbol"],
    }

    raw_dir = get_project_root() / data_cfg["raw_dir"]
    if save_raw:
        ensure_directories([raw_dir])

    datasets: dict[str, pd.DataFrame] = {}
    for key, sym in symbols.items():
        try:
            df = download_symbol(sym, start_date=start_str, end_date=end_str)
        except Exception as exc:
            logger.warning("Failed to download %s (%s): %s", key, sym, exc)
            df = pd.DataFrame()

        datasets[key] = df
        if save_raw and not df.empty:
            out_path = raw_dir / f"{key}_raw.csv"
            df.to_csv(out_path, index=True)
            logger.info("Saved raw %s (%d rows) to %s", key, len(df), out_path)

    return datasets
