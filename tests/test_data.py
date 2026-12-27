"""Automated tests for Phase 2 data validation and preprocessing."""

import numpy as np
import pandas as pd

from src.data.preprocessing import compute_adjusted_ohlc, preprocess_market_data
from src.data.validation import validate_ohlcv


def _make_sample_ohlcv(n: int = 40, start: str = "2024-01-01", seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, periods=n)
    close = 2500.0 + np.cumsum(rng.normal(0, 15, size=n))
    open_p = close + rng.normal(0, 5, size=n)
    high = np.maximum(open_p, close) + np.abs(rng.normal(5, 3, size=n))
    low = np.minimum(open_p, close) - np.abs(rng.normal(5, 3, size=n))
    vol = rng.integers(100_000, 1_000_000, size=n)
    return pd.DataFrame(
        {
            "Open": open_p,
            "High": high,
            "Low": low,
            "Close": close,
            "Adj Close": close * 0.99,
            "Volume": vol,
        },
        index=pd.DatetimeIndex(dates, name="Date"),
    )


def test_validate_detects_duplicates_and_ohlc_violations() -> None:
    df = _make_sample_ohlcv(10)
    # Introduce duplicate date and OHLC violation
    bad = pd.concat([df, df.iloc[[0]]])
    bad.iloc[2, bad.columns.get_loc("High")] = bad.iloc[2]["Low"] - 10.0
    bad.iloc[3, bad.columns.get_loc("Volume")] = -50

    report = validate_ohlcv(bad, name="TEST")
    assert not report["is_valid"]
    assert report["duplicate_dates"] == 1
    assert report["ohlc_violations"] >= 1
    assert report["negative_volume_rows"] == 1


def test_no_forward_fill_for_tradable_stock() -> None:
    rel = _make_sample_ohlcv(30)
    rel.iloc[5, rel.columns.get_loc("Close")] = np.nan
    nifty = _make_sample_ohlcv(30, seed=11)

    merged, report = preprocess_market_data(rel, nifty, vix_df=None, save_outputs=False)
    assert report["dropped_reliance_rows"] == 1
    assert len(merged) == 29
    assert rel.index[5] not in merged.index


def test_vix_fallback_when_unavailable() -> None:
    rel = _make_sample_ohlcv(40)
    nifty = _make_sample_ohlcv(40, seed=13)

    merged, report = preprocess_market_data(rel, nifty, vix_df=None, save_outputs=False)
    assert report["vix_fallback_pct"] == 100.0
    assert merged["vix_is_fallback"].all()
    assert merged["India_VIX"].notna().sum() > 0


def test_corporate_action_preserves_raw_execution_prices() -> None:
    df = _make_sample_ohlcv(10)
    df["Adj Close"] = df["Close"] * 0.5
    adj = compute_adjusted_ohlc(df)
    assert np.allclose(adj["Open"], df["Open"])
    assert np.allclose(adj["Adj Open"], df["Open"] * 0.5)
