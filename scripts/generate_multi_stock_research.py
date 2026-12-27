"""Generate non-production walk-forward research decision logs for the 4 cached NSE basket stocks.

STRICT ISOLATION:
- Never modifies models/, config/*.yaml, or data/reports/nexus_*.csv (RELIANCE.NS v1_base).
- Uses the exact corrected label-maturity-aware monthly retraining engine.
- Writes outputs strictly to data/reports/multi_stock_research/.
"""

import json
from pathlib import Path

import pandas as pd

from src.backtesting.engine import run_backtest
from src.data.preprocessing import preprocess_market_data
from src.features.feature_pipeline import build_features
from src.labels.target_generator import chronological_split_with_purge, generate_forward_labels
from src.models.ensemble import NexusEnsemble
from src.utils.helpers import ensure_directories, get_project_root, load_all_configs

EXTRA_STOCKS = [
    ("HDFCBANK.NS", "hdfcbank"),
    ("INFY.NS", "infy"),
    ("TCS.NS", "tcs"),
    ("ICICIBANK.NS", "icicibank"),
]


def main() -> None:
    root = get_project_root()
    raw_dir = root / "data" / "raw"
    cache_dir = root / "data" / "cache" / "phase21"
    out_dir = root / "data" / "reports" / "multi_stock_research"
    ensure_directories([out_dir])

    configs = load_all_configs()
    nifty_df = pd.read_csv(raw_dir / "nifty_raw.csv", index_col="Date", parse_dates=True)
    vix_path = raw_dir / "indiavix_raw.csv"
    vix_df = pd.read_csv(vix_path, index_col="Date", parse_dates=True) if vix_path.exists() else None

    summary: dict[str, dict] = {}
    for symbol, slug in EXTRA_STOCKS:
        stock_path = cache_dir / f"{slug}_raw.csv"
        if not stock_path.exists():
            print(f"[SKIP] Missing {stock_path}")
            continue

        print(f"=== Running non-production walk-forward for {symbol} ===")
        stock_df = pd.read_csv(stock_path, index_col="Date", parse_dates=True)
        aligned_df, _ = preprocess_market_data(stock_df, nifty_df, vix_df, save_outputs=False)
        feat_df = build_features(aligned_df, save_output=False)
        labeled_df = generate_forward_labels(feat_df)

        # Evaluate on chronological post-warmup walk-forward test split (zero leakage)
        train_df, val_df, eval_df = chronological_split_with_purge(labeled_df)
        init_ensemble = NexusEnsemble(configs["model"]).fit(train_df, val_df=val_df, calibrate=True)
        bt = run_backtest(
            eval_df,
            strategy_mode="full_nexus",
            strategy_name=f"Research Walk-Forward ({symbol})",
            ensemble=init_ensemble,
            history_for_retrain=labeled_df,
            retrain_monthly=True,
            configs=configs,
        )

        # Save outputs (features tail 252 rows to keep repo lightweight, plus full decisions & trades)
        feat_df.to_csv(out_dir / f"{slug}_features.csv", index=True)
        bt.decisions_log.to_csv(out_dir / f"{slug}_decisions.csv", index=True)
        trades_df = pd.DataFrame([t.__dict__ for t in bt.trades])
        trades_df.to_csv(out_dir / f"{slug}_trades.csv", index=False)

        summary[symbol] = {
            "slug": slug,
            "data_start": feat_df.index[0].strftime("%Y-%m-%d"),
            "data_end": feat_df.index[-1].strftime("%Y-%m-%d"),
            "eval_start": eval_df.index[0].strftime("%Y-%m-%d"),
            "eval_end": eval_df.index[-1].strftime("%Y-%m-%d"),
            "eval_sessions": int(len(eval_df)),
            "metrics": bt.metrics,
        }
        print(
            f"  Done {symbol}: {eval_df.index[0].strftime('%Y-%m-%d')} -> {eval_df.index[-1].strftime('%Y-%m-%d')} | "
            f"Net {bt.metrics['total_net_return_pct']:+.2f}% | MaxDD {bt.metrics['max_drawdown_pct']:.2f}% | "
            f"Trades {bt.metrics['total_trades']}"
        )

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved multi-stock research summary to {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
