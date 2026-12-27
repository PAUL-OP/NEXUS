"""Backtest performance, risk, and target compliance metrics."""

from typing import Any

import numpy as np
import pandas as pd

from src.backtesting.portfolio import TradeRecord


def compute_backtest_metrics(
    equity_df: pd.DataFrame,
    trades: list[TradeRecord],
    initial_capital: float,
    daily_loss_breaches: int = 0,
    drawdown_breaches: int = 0,
    risk_free_rate_annual: float = 0.06,
    monthly_target_pct: float = 0.01,
) -> dict[str, Any]:
    """Compute comprehensive return, trade, risk, and target compliance metrics."""
    if equity_df.empty:
        return {}

    eq = equity_df["equity"].astype(float)
    final_capital = float(eq.iloc[-1])
    total_net_return = (final_capital / initial_capital) - 1.0

    n_sessions = len(eq)
    years = max(n_sessions / 252.0, 1.0 / 252.0)
    annualized_return = (final_capital / initial_capital) ** (1.0 / years) - 1.0 if final_capital > 0 else -1.0

    daily_rets = eq.pct_change().dropna()
    daily_vol = float(daily_rets.std() * np.sqrt(252)) if len(daily_rets) > 1 else 0.0

    rf_daily = risk_free_rate_annual / 252.0
    excess = daily_rets - rf_daily
    if len(excess) > 1 and excess.std() > 1e-10:
        sharpe = float((excess.mean() / excess.std()) * np.sqrt(252))
    else:
        sharpe = 0.0

    downside = excess[excess < 0]
    if len(downside) > 1 and downside.std() > 1e-10:
        sortino = float((excess.mean() / downside.std()) * np.sqrt(252))
    else:
        sortino = 0.0

    running_peak = eq.cummax()
    dd_series = (running_peak - eq) / running_peak.replace(0.0, np.nan)
    max_drawdown = float(dd_series.max()) if not dd_series.empty else 0.0

    # Monthly & yearly returns
    monthly_eq = eq.resample("ME").last()
    monthly_rets = monthly_eq.pct_change().dropna()
    if not monthly_eq.empty:
        first_m = (monthly_eq.iloc[0] / initial_capital) - 1.0
        monthly_rets = pd.concat([pd.Series([first_m], index=[monthly_eq.index[0]]), monthly_rets])
    monthly_target_hit_pct = (
        float((monthly_rets >= monthly_target_pct).mean() * 100.0) if not monthly_rets.empty else 0.0
    )

    # Trade stats
    total_trades = len(trades)
    pnls = [t.net_pnl for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]

    win_rate = (len(wins) / total_trades * 100.0) if total_trades > 0 else 0.0
    avg_win = float(np.mean(wins)) if wins else 0.0
    avg_loss = float(np.mean(losses)) if losses else 0.0
    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else (float("inf") if gross_profit > 0 else 0.0)
    avg_holding = float(np.mean([t.holding_sessions for t in trades])) if total_trades > 0 else 0.0
    largest_loss = float(min(losses)) if losses else 0.0

    max_consec_losses = 0
    curr_streak = 0
    for p in pnls:
        if p <= 0:
            curr_streak += 1
            max_consec_losses = max(max_consec_losses, curr_streak)
        else:
            curr_streak = 0

    return {
        "initial_capital": round(initial_capital, 2),
        "final_capital": round(final_capital, 2),
        "total_net_return_pct": round(total_net_return * 100.0, 2),
        "annualized_return_pct": round(annualized_return * 100.0, 2),
        "max_drawdown_pct": round(max_drawdown * 100.0, 2),
        "sharpe_ratio": round(sharpe, 3),
        "sortino_ratio": round(sortino, 3),
        "daily_volatility_pct": round(daily_vol * 100.0, 2),
        "total_trades": total_trades,
        "winning_trades": len(wins),
        "losing_trades": len(losses),
        "win_rate_pct": round(win_rate, 2),
        "avg_winning_trade_inr": round(avg_win, 2),
        "avg_losing_trade_inr": round(avg_loss, 2),
        "profit_factor": round(profit_factor, 3) if np.isfinite(profit_factor) else 999.0,
        "avg_holding_sessions": round(avg_holding, 2),
        "largest_loss_inr": round(largest_loss, 2),
        "max_consecutive_losses": max_consec_losses,
        "monthly_target_hit_pct": round(monthly_target_hit_pct, 2),
        "daily_loss_breaches": int(daily_loss_breaches),
        "drawdown_breaches": int(drawdown_breaches),
        "risk_compliant": bool(drawdown_breaches == 0),
        "risk_free_rate_annual": risk_free_rate_annual,
    }
