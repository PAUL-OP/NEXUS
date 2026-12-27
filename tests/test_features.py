"""Automated tests for Phase 3 five-factor feature engineering."""

import numpy as np
import pandas as pd

from src.data.preprocessing import preprocess_market_data
from src.features.feature_pipeline import FACTOR_COLUMNS, build_features, explain_factors


def _make_synthetic_market(n: int = 300, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n)
    rel_close = 2400.0 + np.cumsum(rng.normal(0.5, 18.0, size=n))
    rel = pd.DataFrame(
        {
            "Open": rel_close + rng.normal(0, 6, size=n),
            "High": rel_close + np.abs(rng.normal(12, 5, size=n)) + 5,
            "Low": rel_close - np.abs(rng.normal(12, 5, size=n)) - 5,
            "Close": rel_close,
            "Adj Close": rel_close,
            "Volume": rng.integers(500_000, 3_000_000, size=n),
        },
        index=pd.DatetimeIndex(dates, name="Date"),
    )
    rel["High"] = np.maximum(rel["High"], np.maximum(rel["Open"], rel["Close"]))
    rel["Low"] = np.minimum(rel["Low"], np.minimum(rel["Open"], rel["Close"]))

    nifty_close = 18000.0 + np.cumsum(rng.normal(2.0, 90.0, size=n))
    nifty = pd.DataFrame(
        {
            "Open": nifty_close,
            "High": nifty_close + 50,
            "Low": nifty_close - 50,
            "Close": nifty_close,
            "Adj Close": nifty_close,
        },
        index=rel.index,
    )
    merged, _ = preprocess_market_data(rel, nifty, vix_df=None, save_outputs=False)
    return merged


def test_factor_bounds_and_warmup() -> None:
    merged = _make_synthetic_market(300)
    feats = build_features(merged, save_output=False)

    ready = feats[feats["warmup_complete"]]
    assert len(ready) > 200
    for col in FACTOR_COLUMNS:
        assert ready[col].notna().all()
        assert (ready[col] >= -1.0).all()
        assert (ready[col] <= 1.0).all()

    explanation = explain_factors(ready.iloc[-1])
    assert len(explanation) == 5


def test_no_future_leakage_in_features() -> None:
    base = _make_synthetic_market(260, seed=99)
    perturbed = base.copy()
    cutoff = 200
    # Mutate all future rows after cutoff
    perturbed.iloc[cutoff + 1 :, perturbed.columns.get_loc("Close")] *= 2.5
    perturbed.iloc[cutoff + 1 :, perturbed.columns.get_loc("Adj Close")] *= 2.5
    perturbed.iloc[cutoff + 1 :, perturbed.columns.get_loc("Volume")] *= 10

    f_base = build_features(base, save_output=False)
    f_pert = build_features(perturbed, save_output=False)

    for col in FACTOR_COLUMNS:
        pd.testing.assert_series_equal(
            f_base[col].iloc[: cutoff + 1],
            f_pert[col].iloc[: cutoff + 1],
        )


def test_clv_handles_zero_range_safely() -> None:
    merged = _make_synthetic_market(60, seed=5)
    merged.iloc[-1, merged.columns.get_loc("High")] = merged.iloc[-1]["Close"]
    merged.iloc[-1, merged.columns.get_loc("Low")] = merged.iloc[-1]["Close"]
    merged.iloc[-1, merged.columns.get_loc("Adj High")] = merged.iloc[-1]["Adj Close"]
    merged.iloc[-1, merged.columns.get_loc("Adj Low")] = merged.iloc[-1]["Adj Close"]

    feats = build_features(merged, save_output=False)
    assert feats["CLV"].iloc[-1] == 0.0
    assert np.isfinite(feats["factor_volume_pressure"].iloc[-1])
