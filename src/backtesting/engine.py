"""Event-driven historical backtesting engine with next-open execution and realistic costs."""

from dataclasses import dataclass
import math
from typing import Any, Optional

import pandas as pd

from src.backtesting.costs import compute_nse_delivery_cost
from src.backtesting.metrics import compute_backtest_metrics
from src.backtesting.portfolio import OpenPosition, Portfolio, TradeRecord
from src.features.feature_pipeline import FACTOR_COLUMNS
from src.intelligence.decision_engine import make_trading_decision
from src.intelligence.performance_adapter import PerformanceAdapter
from src.intelligence.regime_adapter import adapt_for_regime
from src.models.baseline import WeightedFiveFactorBaseline
from src.models.ensemble import NexusEnsemble
from src.risk.risk_monitor import RiskMonitor
from src.risk.stop_loss import check_stop_trigger, compute_initial_stop, update_trailing_stop
from src.utils.helpers import load_all_configs
from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class BacktestResult:
    """Complete output of an event-driven backtest run."""

    strategy_name: str
    equity_curve: pd.DataFrame
    trades: list[TradeRecord]
    decisions_log: pd.DataFrame
    metrics: dict[str, Any]
    cost_breakdown: dict[str, float]
    risk_breach_log: list[str]


def run_backtest(
    df: pd.DataFrame,
    strategy_mode: str = "full_nexus",
    strategy_name: str | None = None,
    ensemble: Optional[NexusEnsemble] = None,
    history_for_retrain: Optional[pd.DataFrame] = None,
    retrain_monthly: bool = False,
    configs: Optional[dict[str, Any]] = None,
) -> BacktestResult:
    """Run strictly causal event-driven backtest over df.

    Supported strategy_mode values:
    - 'buy_and_hold': Buy max affordable on first session open, hold until end.
    - 'baseline': Weighted five-factor baseline.
    - 'static_xgb': Ensemble mean probabilities with fixed 0.55 threshold, no uncertainty/adaptation.
    - 'xgb_uncertainty': Ensemble + uncertainty gates, fixed 0.55 threshold, no adaptation.
    - 'xgb_regime': Ensemble + uncertainty + regime adaptation, no performance adaptation.
    - 'full_nexus': Full dual-adaptive system + dynamic risk + optional monthly retraining.
    """
    cfg = configs if configs is not None else load_all_configs()
    risk_cfg = cfg["risk"]
    model_cfg = cfg["model"]

    initial_cap = float(risk_cfg["capital"]["initial_capital_inr"])
    cost_cfg = risk_cfg["costs"]
    slippage_rate = float(cost_cfg.get("slippage_bps", 5.0)) / 10000.0
    atr_mult = float(risk_cfg["position_sizing"].get("atr_stop_multiplier", 2.0))
    max_hold = int(risk_cfg["position_sizing"].get("max_holding_sessions", 15))
    monthly_target = float(risk_cfg["limits"].get("monthly_profit_target_pct", 0.01))

    portfolio = Portfolio(initial_capital=initial_cap)
    risk_monitor = RiskMonitor.from_config(risk_cfg)
    perf_adapter = PerformanceAdapter(model_cfg["adaptation"])
    baseline_model = WeightedFiveFactorBaseline(model_cfg) if strategy_mode == "baseline" else None

    active_ensemble = ensemble
    last_retrain_month: Optional[tuple[int, int]] = None

    data = df.sort_index().copy()
    if data.empty:
        raise ValueError("Cannot run backtest on empty DataFrame.")

    # Precompute model predictions in batch only when not retraining monthly (purely row-wise causal)
    preds_df: Optional[pd.DataFrame] = None
    if strategy_mode in ("static_xgb", "xgb_uncertainty", "xgb_regime", "full_nexus") and not retrain_monthly:
        if active_ensemble is None:
            raise ValueError(f"strategy_mode='{strategy_mode}' requires an ensemble.")
        preds_df = active_ensemble.predict_with_uncertainty(data)

    pending_order: Optional[dict[str, Any]] = None
    decisions_rows: list[dict[str, Any]] = []
    closed_returns: list[float] = []

    for i in range(len(data)):
        row = data.iloc[i]
        dt = data.index[i]
        dt_str = dt.strftime("%Y-%m-%d")

        open_px = float(row["Open"])
        high_px = float(row["High"])
        low_px = float(row["Low"])
        close_px = float(row["Close"])
        atr_val = float(row["ATR_14_raw"]) if "ATR_14_raw" in row and pd.notna(row["ATR_14_raw"]) else float(row.get("ATR_14", 20.0))

        # Start of session: mark equity at previous close
        prev_close = float(data.iloc[i - 1]["Close"]) if i > 0 else open_px
        risk_monitor.start_new_session(portfolio.current_equity(prev_close))

        # 1. Execute pending order from t-1 at Open[t]
        exited_today = False
        if pending_order is not None:
            order_side = pending_order["side"]
            if order_side == "BUY" and portfolio.position is None:
                fill_px = open_px * (1.0 + slippage_rate)
                qty = int(pending_order["quantity"])
                # Re-verify affordability at actual Open[t]
                while qty > 0:
                    notional = qty * fill_px
                    cb = compute_nse_delivery_cost(notional, "BUY", cost_cfg)
                    if notional + cb.total_cost_with_slippage <= portfolio.cash:
                        portfolio.cash -= notional + cb.total_charges  # slippage already in fill_px
                        portfolio.record_costs(cb)
                        init_stop = compute_initial_stop(fill_px, atr_val, atr_mult)
                        portfolio.position = OpenPosition(
                            entry_date=dt_str,
                            entry_price=fill_px,
                            quantity=qty,
                            stop_price=init_stop,
                            highest_since_entry=max(fill_px, high_px),
                            entry_cost=cb.total_cost_with_slippage,
                            holding_sessions=0,
                        )
                        break
                    qty -= 1

            elif order_side == "SELL" and portfolio.position is not None:
                pos = portfolio.position
                fill_px = open_px * (1.0 - slippage_rate)
                notional = pos.quantity * fill_px
                cb = compute_nse_delivery_cost(notional, "SELL", cost_cfg)
                portfolio.cash += notional - cb.total_charges
                portfolio.record_costs(cb)

                gross_pnl = (fill_px - pos.entry_price) * pos.quantity
                total_cost = pos.entry_cost + cb.total_cost_with_slippage
                net_pnl = (notional - cb.total_charges) - (pos.entry_price * pos.quantity + (pos.entry_cost - pos.quantity * pos.entry_price * slippage_rate))
                # Exact cash-flow PnL:
                entry_outflow = pos.entry_price * pos.quantity + (pos.entry_cost - pos.quantity * pos.entry_price * slippage_rate)
                exit_inflow = notional - cb.total_charges
                net_pnl = exit_inflow - entry_outflow
                net_ret = net_pnl / max(entry_outflow, 1e-9)

                portfolio.trades.append(
                    TradeRecord(
                        entry_date=pos.entry_date,
                        exit_date=dt_str,
                        entry_price=round(pos.entry_price, 2),
                        exit_price=round(fill_px, 2),
                        quantity=pos.quantity,
                        gross_pnl=round(gross_pnl, 2),
                        total_costs=round(total_cost, 2),
                        net_pnl=round(net_pnl, 2),
                        net_return_pct=round(net_ret * 100.0, 4),
                        holding_sessions=pos.holding_sessions,
                        exit_reason=pending_order.get("reason", "signal_exit"),
                    )
                )
                closed_returns.append(net_ret)
                portfolio.position = None
                exited_today = True

            pending_order = None

        # 2. Intraday stop-loss & trailing stop check on open position (not buy_and_hold)
        if portfolio.position is not None and strategy_mode != "buy_and_hold":
            pos = portfolio.position
            stop_hit = check_stop_trigger(open_px, low_px, pos.stop_price)
            if stop_hit is not None:
                raw_stop_px, stop_reason = stop_hit
                fill_px = raw_stop_px * (1.0 - slippage_rate)
                notional = pos.quantity * fill_px
                cb = compute_nse_delivery_cost(notional, "SELL", cost_cfg)
                portfolio.cash += notional - cb.total_charges
                portfolio.record_costs(cb)

                entry_outflow = pos.entry_price * pos.quantity + (pos.entry_cost - pos.quantity * pos.entry_price * slippage_rate)
                exit_inflow = notional - cb.total_charges
                net_pnl = exit_inflow - entry_outflow
                net_ret = net_pnl / max(entry_outflow, 1e-9)

                portfolio.trades.append(
                    TradeRecord(
                        entry_date=pos.entry_date,
                        exit_date=dt_str,
                        entry_price=round(pos.entry_price, 2),
                        exit_price=round(fill_px, 2),
                        quantity=pos.quantity,
                        gross_pnl=round((fill_px - pos.entry_price) * pos.quantity, 2),
                        total_costs=round(pos.entry_cost + cb.total_cost_with_slippage, 2),
                        net_pnl=round(net_pnl, 2),
                        net_return_pct=round(net_ret * 100.0, 4),
                        holding_sessions=pos.holding_sessions,
                        exit_reason=stop_reason,
                    )
                )
                closed_returns.append(net_ret)
                portfolio.position = None
                exited_today = True
            else:
                pos.highest_since_entry = max(pos.highest_since_entry, high_px)
                pos.stop_price = update_trailing_stop(pos.stop_price, pos.highest_since_entry, atr_val, atr_mult)
                pos.holding_sessions += 1

        # 3. Mark-to-market equity at Close[t]
        equity = portfolio.current_equity(close_px)
        rm_state = risk_monitor.update(equity, dt_str)
        portfolio.equity_history.append(
            {
                "Date": dt,
                "cash": round(portfolio.cash, 2),
                "position_qty": portfolio.position.quantity if portfolio.position else 0,
                "close": round(close_px, 2),
                "equity": round(equity, 2),
                "drawdown": round(rm_state["drawdown"] * 100.0, 4),
            }
        )

        # 4. Monthly retraining check (only using matured historical labels <= t - 7 sessions)
        if retrain_monthly and strategy_mode == "full_nexus" and history_for_retrain is not None:
            ym = (dt.year, dt.month)
            if last_retrain_month is None:
                last_retrain_month = ym
            elif ym != last_retrain_month:
                # Only rows whose 5-session forward label (Open(T+1)->Open(T+6)) matured strictly before dt
                if "label_maturity_date" in history_for_retrain.columns:
                    maturity_ts = pd.to_datetime(history_for_retrain["label_maturity_date"])
                    eligible_hist = history_for_retrain[
                        (history_for_retrain.index < dt)
                        & (maturity_ts < dt)
                        & (history_for_retrain["target"].notna())
                    ]
                else:
                    prior_rows = history_for_retrain[history_for_retrain.index < dt]
                    eligible_hist = prior_rows.iloc[:-6] if len(prior_rows) > 6 else prior_rows.iloc[0:0]
                    eligible_hist = eligible_hist[eligible_hist["target"].notna()]
                if len(eligible_hist) >= int(model_cfg["adaptation"]["retraining"].get("min_train_rows", 250)):
                    split_pt = int(len(eligible_hist) * 0.8)
                    va_sub = eligible_hist.iloc[split_pt:]
                    if "label_maturity_date" in eligible_hist.columns and not va_sub.empty:
                        val_start_dt = va_sub.index.min()
                        tr_pool = eligible_hist.iloc[:split_pt]
                        tr_mat = pd.to_datetime(tr_pool["label_maturity_date"])
                        tr_sub = tr_pool[tr_mat < val_start_dt]
                    else:
                        tr_sub = eligible_hist.iloc[: max(0, split_pt - 5)]
                    active_ensemble = NexusEnsemble(model_cfg).fit(tr_sub, val_df=va_sub, calibrate=True)
                    last_retrain_month = ym

        # 5. Generate signal after close of session t for session t+1 (skip on last bar)
        if i == len(data) - 1:
            continue

        if strategy_mode == "buy_and_hold":
            if i == 0 and portfolio.position is None and not exited_today:
                qty = math.floor((portfolio.cash * 0.99) / close_px)
                if qty > 0:
                    pending_order = {"side": "BUY", "quantity": qty, "reason": "buy_and_hold_entry"}
            decisions_rows.append(
                {
                    "Date": dt,
                    "action": "BUY" if i == 0 else "HOLD",
                    "prob_buy": 1.0,
                    "prob_hold": 0.0,
                    "prob_sell": 0.0,
                    "disagreement": 0.0,
                    "entropy": 0.0,
                    "regime": str(row.get("market_regime", "unknown")),
                    "adaptive_threshold": 0.0,
                    "risk_status": "BUY_AND_HOLD",
                    "equity": round(equity, 2),
                    "reasoning": "Buy-and-hold benchmark.",
                }
            )
            continue

        if strategy_mode == "baseline":
            b_pred = baseline_model.predict(data.iloc[[i]]).iloc[0]
            b_act = str(b_pred["baseline_decision"])
            if b_act == "BUY" and portfolio.position is None and rm_state["can_open_new_position"]:
                from src.risk.position_sizing import calculate_position_size
                sizing = calculate_position_size(equity, portfolio.cash, close_px, atr_val, 1.0, risk_cfg)
                if int(sizing["quantity"]) > 0:
                    pending_order = {"side": "BUY", "quantity": int(sizing["quantity"]), "reason": "baseline_buy"}
            elif b_act == "SELL" and portfolio.position is not None:
                pending_order = {"side": "SELL", "reason": "baseline_sell"}
            decisions_rows.append(
                {
                    "Date": dt,
                    "action": b_act,
                    "prob_buy": 0.0,
                    "prob_hold": 0.0,
                    "prob_sell": 0.0,
                    "disagreement": 0.0,
                    "entropy": 0.0,
                    "regime": str(row.get("market_regime", "unknown")),
                    "adaptive_threshold": 0.0,
                    "risk_status": "ACTIVE" if rm_state["can_open_new_position"] else "LOCKED",
                    "equity": round(equity, 2),
                    "reasoning": f"Baseline score={b_pred['baseline_score']:.3f}",
                }
            )
            continue

        # ML modes
        if preds_df is not None:
            p_row = preds_df.iloc[i]
        else:
            p_row = active_ensemble.predict_with_uncertainty(data.iloc[[i]]).iloc[0]

        regime_str = str(row.get("market_regime", "sideways"))
        if strategy_mode in ("static_xgb", "xgb_uncertainty"):
            reg_adapt = adapt_for_regime("bullish", model_cfg["adaptation"])  # 0.00 penalty, 1.0 risk
        else:
            reg_adapt = adapt_for_regime(regime_str, model_cfg["adaptation"])

        if strategy_mode == "full_nexus":
            perf_adapt = perf_adapter.evaluate(closed_returns, rm_state["drawdown"])
        else:
            perf_adapt = perf_adapter.evaluate([], 0.0)  # inactive

        adaptive_thr = perf_adapter.combine_thresholds(reg_adapt.threshold_penalty, perf_adapt.threshold_penalty)

        # For static_xgb, relax disagreement & entropy gates to isolate pure XGBoost
        unc_cfg = dict(model_cfg["uncertainty"])
        if strategy_mode == "static_xgb":
            unc_cfg["max_disagreement"] = 1.0
            unc_cfg["max_normalized_entropy"] = 1.0

        factor_scores = {c.replace("factor_", ""): float(row[c]) for c in FACTOR_COLUMNS}
        dec = make_trading_decision(
            factor_scores=factor_scores,
            prob_sell=float(p_row["prob_sell"]),
            prob_hold=float(p_row["prob_hold"]),
            prob_buy=float(p_row["prob_buy"]),
            disagreement=float(p_row["disagreement"]),
            regime_adaptation=reg_adapt,
            perf_adaptation=perf_adapt,
            adaptive_threshold=adaptive_thr,
            has_open_position=(portfolio.position is not None),
            holding_sessions=portfolio.position.holding_sessions if portfolio.position else 0,
            max_holding_sessions=max_hold,
            equity=equity,
            available_cash=portfolio.cash,
            reference_price=close_px,
            atr=atr_val,
            can_open_new_position=rm_state["can_open_new_position"],
            risk_disabled=rm_state["risk_disabled"],
            daily_loss_breached=rm_state["daily_loss_breached"],
            uncertainty_cfg=unc_cfg,
            risk_cfg=risk_cfg,
        )

        if dec.action == "BUY" and portfolio.position is None and dec.quantity > 0:
            pending_order = {"side": "BUY", "quantity": dec.quantity, "reason": "ml_buy"}
        elif dec.action == "SELL" and portfolio.position is not None:
            pending_order = {"side": "SELL", "reason": "ml_sell"}

        decisions_rows.append(
            {
                "Date": dt,
                "action": dec.action,
                "prob_buy": round(dec.uncertainty.prob_buy, 4),
                "prob_hold": round(dec.uncertainty.prob_hold, 4),
                "prob_sell": round(dec.uncertainty.prob_sell, 4),
                "disagreement": round(dec.uncertainty.disagreement, 4),
                "entropy": round(dec.uncertainty.normalized_entropy, 4),
                "regime": regime_str,
                "adaptive_threshold": round(dec.adaptive_threshold, 4),
                "risk_status": dec.risk_status,
                "equity": round(equity, 2),
                "reasoning": dec.reasoning,
            }
        )

    eq_df = pd.DataFrame(portfolio.equity_history).set_index("Date")
    dec_df = pd.DataFrame(decisions_rows).set_index("Date") if decisions_rows else pd.DataFrame()
    metrics = compute_backtest_metrics(
        equity_df=eq_df,
        trades=portfolio.trades,
        initial_capital=initial_cap,
        daily_loss_breaches=risk_monitor.daily_loss_breaches,
        drawdown_breaches=risk_monitor.drawdown_breaches,
        monthly_target_pct=monthly_target,
    )
    return BacktestResult(
        strategy_name=strategy_name or strategy_mode,
        equity_curve=eq_df,
        trades=portfolio.trades,
        decisions_log=dec_df,
        metrics=metrics,
        cost_breakdown={k: round(v, 2) for k, v in portfolio.cost_totals.items()},
        risk_breach_log=risk_monitor.breach_log,
    )
