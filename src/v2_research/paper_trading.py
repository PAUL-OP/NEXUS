"""Frozen prospective paper-trading engine for NEXUS v2 (simulation only, no live broker)."""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.utils.helpers import load_yaml_config
from src.v2_research.risk_controller import compute_dynamic_risk_adjustment


@dataclass(frozen=True)
class PaperOrderAudit:
    """Hard-limit audit recorded on every simulated paper order."""

    passed: bool
    violations: list[str]
    planned_risk_pct: float
    exposure_multiplier: float
    cash_required: float
    cash_available: float


@dataclass(frozen=True)
class PaperDecisionRecord:
    """Immutable audit record for one prospective paper-trading decision."""

    recorded_at_utc: str
    market_date: str
    symbol: str
    model_version: str
    config_sha256: str
    is_simulated: bool
    data_status: str
    features_snapshot: dict[str, float]
    q10_pct: Optional[float]
    q50_pct: Optional[float]
    q90_pct: Optional[float]
    interval_width_pct: Optional[float]
    predicted_regime_research_only: Optional[str]
    entry_signal: str
    final_action: str
    rejection_reason: str
    risk_multiplier: float
    planned_quantity: int
    planned_risk_pct: float
    audit: PaperOrderAudit


def config_sha256(path: str | Path = "config/paper_trading_v2.yaml") -> str:
    p = Path(path)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "MISSING"


def audit_paper_order(
    quantity: int,
    entry_price: float,
    atr: float,
    atr_multiplier: float,
    equity: float,
    available_cash: float,
    exposure_multiplier: float,
    daily_loss_breached: bool,
    risk_disabled: bool,
    max_risk_pct: float = 0.005,
    max_multiplier: float = 1.0,
) -> PaperOrderAudit:
    """Verify every hard risk invariant before accepting a simulated paper order."""
    violations: list[str] = []
    if risk_disabled:
        violations.append("DRAWDOWN_LOCK_ACTIVE")
    if daily_loss_breached:
        violations.append("DAILY_LOSS_LOCK_ACTIVE")
    if exposure_multiplier > max_multiplier + 1e-9:
        violations.append(f"MULTIPLIER_EXCEEDED ({exposure_multiplier:.4f} > {max_multiplier})")

    planned_risk_pct = (quantity * atr_multiplier * atr) / max(equity, 1e-9) if quantity > 0 else 0.0
    if planned_risk_pct > max_risk_pct + 1e-6:
        violations.append(f"RISK_BUDGET_EXCEEDED ({planned_risk_pct:.4%} > {max_risk_pct:.4%})")

    cash_req = quantity * entry_price
    if cash_req > available_cash + 1e-6:
        violations.append(f"CASH_EXCEEDED ({cash_req:.2f} > {available_cash:.2f})")

    return PaperOrderAudit(
        passed=(len(violations) == 0),
        violations=violations,
        planned_risk_pct=round(float(planned_risk_pct * 100.0), 4),
        exposure_multiplier=round(float(exposure_multiplier), 4),
        cash_required=round(float(cash_req), 2),
        cash_available=round(float(available_cash), 2),
    )


def evaluate_paper_decision(
    symbol: str,
    market_date: str,
    reference_date: str,
    features_snapshot: dict[str, float],
    entry_signal: str,
    entry_price: float,
    atr: float,
    equity: float,
    available_cash: float,
    current_drawdown: float,
    daily_loss_breached: bool,
    risk_disabled: bool,
    q10_pct: Optional[float],
    q50_pct: Optional[float],
    q90_pct: Optional[float],
    baseline_width_pct: float,
    predicted_regime_research_only: Optional[str],
    paper_cfg: dict[str, Any] | None = None,
) -> PaperDecisionRecord:
    """Produce one strictly causal, audited prospective paper-trading decision."""
    cfg = paper_cfg if paper_cfg is not None else load_yaml_config("config/paper_trading_v2.yaml")
    r_cfg = cfg["risk_sizing"]
    dq_cfg = cfg["data_quality"]
    cfg_hash = config_sha256()

    # Data-quality checks (missing, stale, or NaN features -> reject and log)
    staleness_days = (pd.Timestamp(reference_date) - pd.Timestamp(market_date)).days
    has_nan = any(v is None or not np.isfinite(float(v)) for v in features_snapshot.values())
    data_issues = []
    if staleness_days > int(dq_cfg.get("max_staleness_calendar_days", 5)):
        data_issues.append(f"STALE_DATA ({staleness_days}d old)")
    if has_nan and bool(dq_cfg.get("reject_on_nan_features", True)):
        data_issues.append("NAN_OR_INVALID_FEATURES")
    if entry_price <= 0 or atr <= 0:
        data_issues.append("INVALID_PRICE_OR_ATR")

    width_pct = (q90_pct - q10_pct) if (q10_pct is not None and q90_pct is not None) else None

    if data_issues:
        empty_audit = PaperOrderAudit(False, data_issues, 0.0, 0.0, 0.0, round(float(available_cash), 2))
        return PaperDecisionRecord(
            recorded_at_utc=datetime.now(timezone.utc).isoformat(),
            market_date=market_date,
            symbol=symbol,
            model_version=str(cfg["model_version"]),
            config_sha256=cfg_hash,
            is_simulated=True,
            data_status="INVALID",
            features_snapshot={k: float(v) if v is not None and np.isfinite(float(v)) else 0.0 for k, v in features_snapshot.items()},
            q10_pct=q10_pct,
            q50_pct=q50_pct,
            q90_pct=q90_pct,
            interval_width_pct=width_pct,
            predicted_regime_research_only=predicted_regime_research_only,
            entry_signal=entry_signal,
            final_action="HOLD",
            rejection_reason="; ".join(data_issues),
            risk_multiplier=0.0,
            planned_quantity=0,
            planned_risk_pct=0.0,
            audit=empty_audit,
        )

    if entry_signal != "BUY":
        ok_audit = PaperOrderAudit(True, [], 0.0, 0.0, 0.0, round(float(available_cash), 2))
        return PaperDecisionRecord(
            recorded_at_utc=datetime.now(timezone.utc).isoformat(),
            market_date=market_date,
            symbol=symbol,
            model_version=str(cfg["model_version"]),
            config_sha256=cfg_hash,
            is_simulated=True,
            data_status="OK",
            features_snapshot={k: round(float(v), 6) for k, v in features_snapshot.items()},
            q10_pct=q10_pct,
            q50_pct=q50_pct,
            q90_pct=q90_pct,
            interval_width_pct=width_pct,
            predicted_regime_research_only=predicted_regime_research_only,
            entry_signal=entry_signal,
            final_action=entry_signal if entry_signal == "SELL" else "HOLD",
            rejection_reason="No BUY entry signal",
            risk_multiplier=0.0,
            planned_quantity=0,
            planned_risk_pct=0.0,
            audit=ok_audit,
        )

    # Note: use_regime_for_sizing is FALSE per Phase 25 finding (regime did not beat persistence)
    adj = compute_dynamic_risk_adjustment(
        predicted_regime=str(predicted_regime_research_only or "low_volatility"),
        interval_width_pct=float(width_pct or baseline_width_pct),
        baseline_width_pct=baseline_width_pct,
        equity=equity,
        available_cash=available_cash,
        entry_price=entry_price,
        atr=atr,
        atr_multiplier=float(r_cfg["atr_stop_multiplier"]),
        risk_per_trade_pct=float(r_cfg["risk_per_trade_pct"]),
        max_exposure_pct=float(r_cfg["max_portfolio_exposure_pct"]),
        current_drawdown=current_drawdown,
        daily_loss_breached=daily_loss_breached,
        risk_disabled=risk_disabled,
        use_regime=bool(r_cfg.get("use_regime_for_sizing", False)),
        use_uncertainty=bool(r_cfg.get("use_quantile_for_sizing", True)),
    )

    audit = audit_paper_order(
        quantity=adj.suggested_quantity,
        entry_price=entry_price,
        atr=atr,
        atr_multiplier=float(r_cfg["atr_stop_multiplier"]),
        equity=equity,
        available_cash=available_cash,
        exposure_multiplier=adj.exposure_multiplier,
        daily_loss_breached=daily_loss_breached,
        risk_disabled=risk_disabled,
        max_risk_pct=float(r_cfg["risk_per_trade_pct"]),
        max_multiplier=float(r_cfg["max_exposure_multiplier"]),
    )

    final_action = "BUY" if (adj.eligible and audit.passed) else "HOLD"
    rej_reason = "" if final_action == "BUY" else "; ".join(audit.violations or [adj.warning])

    return PaperDecisionRecord(
        recorded_at_utc=datetime.now(timezone.utc).isoformat(),
        market_date=market_date,
        symbol=symbol,
        model_version=str(cfg["model_version"]),
        config_sha256=cfg_hash,
        is_simulated=True,
        data_status="OK",
        features_snapshot={k: round(float(v), 6) for k, v in features_snapshot.items()},
        q10_pct=q10_pct,
        q50_pct=q50_pct,
        q90_pct=q90_pct,
        interval_width_pct=width_pct,
        predicted_regime_research_only=predicted_regime_research_only,
        entry_signal=entry_signal,
        final_action=final_action,
        rejection_reason=rej_reason,
        risk_multiplier=adj.exposure_multiplier,
        planned_quantity=adj.suggested_quantity if final_action == "BUY" else 0,
        planned_risk_pct=audit.planned_risk_pct if final_action == "BUY" else 0.0,
        audit=audit,
    )


def append_decision_log(record: PaperDecisionRecord, log_path: str | Path = "data/paper_trading_v2/decisions.jsonl") -> Path:
    """Append one JSONL paper-trading decision record safely."""
    out = Path(log_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(asdict(record)) + "\n")
    return out
