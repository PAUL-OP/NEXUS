"""ATR-based initial stop-loss, trailing stop, and OHLC stop trigger evaluation."""

from typing import Optional


def compute_initial_stop(entry_price: float, atr: float, atr_multiplier: float = 2.0) -> float:
    """Compute initial long-only stop-loss price."""
    return float(max(0.0, entry_price - atr_multiplier * atr))


def update_trailing_stop(
    current_stop: float,
    highest_since_entry: float,
    atr: float,
    atr_multiplier: float = 2.0,
) -> float:
    """Update trailing stop for a long position; never moves downward."""
    candidate = highest_since_entry - atr_multiplier * atr
    return float(max(current_stop, candidate))


def check_stop_trigger(
    open_price: float,
    low_price: float,
    stop_price: float,
) -> Optional[tuple[float, str]]:
    """Check if stop-loss is triggered on a daily OHLC bar.

    Returns (execution_price_before_slippage, trigger_type) or None.
    Handles gap-down opens conservatively at the open price.
    """
    if stop_price <= 0:
        return None
    if open_price <= stop_price:
        return float(open_price), "stop_gap_down"
    if low_price <= stop_price:
        return float(stop_price), "stop_intraday"
    return None
