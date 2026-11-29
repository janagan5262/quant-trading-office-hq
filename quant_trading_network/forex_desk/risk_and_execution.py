"""
Strict Forex Risk Engine, Position Sizing & Trade Setup Governance Module.

Enforces institutional FX capital preservation rules:
- Strictly paper-trading / evaluation mode by default (real-money hard-blocked unless explicit governance override)
- Fractional equity sizing (default 0.35%, clamped [0.10%, 1.00%])
- Portfolio circuit breakers: max daily loss (2%), weekly loss (4%), max drawdown (6%), max consecutive losses (4), minimum data quality (0.70)
- Hard bans on Martingale sizing (never increase risk % after a loss) and averaging down (never add to an open losing pair)
- Correlated single-currency directional leg limit (max 2 positions sharing LONG or SHORT exposure to the same currency)
- Gross notional exposure cap (300% of equity), spread-to-typical cap (2.2x), spread-to-stop cap (15%), mandatory stop-loss, min R:R (1.60)
- High-impact economic calendar news embargo (<= 20 minutes on Base or Quote currency)
- Frequent WAIT / NO TRADE discipline requiring >= 4 independent pillars, calibrated probability >= 0.54, low disagreement, and positive OOS expectancy

Decoupled from upstream intelligence classes (consumes plain dicts) to guarantee zero circular imports.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))


def _normalize_pair(pair: str) -> str:
    cleaned = str(pair or "").strip().upper().replace("_", "/").replace("-", "/")
    if "/" not in cleaned and len(cleaned) == 6:
        return f"{cleaned[:3]}/{cleaned[3:]}"
    return cleaned


def _split_pair(pair: str, pair_data: Optional[Dict[str, Any]] = None) -> Tuple[str, str]:
    if pair_data:
        base = str(pair_data.get("base") or "").strip().upper()
        quote = str(pair_data.get("quote") or "").strip().upper()
        if len(base) == 3 and len(quote) == 3:
            return base, quote
    norm = _normalize_pair(pair)
    parts = norm.split("/")
    if len(parts) == 2 and len(parts[0]) >= 3 and len(parts[1]) >= 3:
        return parts[0][:3], parts[1][:3]
    return "EUR", "USD"


def _normalize_direction(direction: Any) -> str:
    d = str(direction or "").strip().upper()
    if d in ("BUY", "LONG", "BULLISH"):
        return "BUY"
    if d in ("SELL", "SHORT", "BEARISH"):
        return "SELL"
    if d == "WAIT":
        return "WAIT"
    return "NO TRADE"


def _price_decimals(pip_size: float) -> int:
    if pip_size >= 0.01:
        return 3
    if pip_size >= 0.001:
        return 4
    return 5


# Approximate G10 USD conversion fallbacks (1 unit of CCY in USD) when cross pair is absent
_FALLBACK_CCY_TO_USD: Dict[str, float] = {
    "USD": 1.0,
    "EUR": 1.0850,
    "GBP": 1.2700,
    "AUD": 0.6550,
    "NZD": 0.6020,
    "CHF": 1.1300,
    "CAD": 0.7220,
    "JPY": 1.0 / 152.00,
}


def check_martingale_violation(
    proposed_risk_pct: float,
    last_trade_won: Optional[bool],
    prev_risk_pct: Optional[float],
) -> bool:
    """
    Hard anti-Martingale check: never increase risk percentage after a losing trade.

    Returns True if `last_trade_won` indicates a loss (False) and `proposed_risk_pct`
    exceeds `prev_risk_pct`.
    """
    if last_trade_won is None:
        return False
    if isinstance(last_trade_won, str):
        lost = last_trade_won.strip().upper() in ("FALSE", "LOSS", "LOST", "0", "NO")
    else:
        lost = not bool(last_trade_won)
    if not lost:
        return False
    if prev_risk_pct is None or float(prev_risk_pct) <= 0.0:
        return False
    return float(proposed_risk_pct) > float(prev_risk_pct) + 1e-9


def check_averaging_down_violation(
    pair: str,
    direction: str,
    open_trades: Optional[List[Dict[str, Any]]],
) -> bool:
    """
    Hard anti-averaging-down check: never add a new order to a pair that already
    has an open losing position.
    """
    norm_dir = _normalize_direction(direction)
    if norm_dir not in ("BUY", "SELL"):
        return False
    if not open_trades:
        return False

    target_pair = _normalize_pair(pair)
    for trade in open_trades:
        if not isinstance(trade, dict):
            continue
        status = str(trade.get("status", "OPEN")).strip().upper()
        if status not in ("OPEN", "ACTIVE", ""):
            continue
        trade_pair = _normalize_pair(str(trade.get("pair") or trade.get("instrument") or ""))
        if trade_pair != target_pair:
            continue

        is_losing = False
        if "is_losing" in trade and trade["is_losing"] is not None:
            is_losing = bool(trade["is_losing"])
        elif trade.get("unrealized_pnl_usd") is not None:
            is_losing = float(trade["unrealized_pnl_usd"]) < -1e-9
        elif trade.get("unrealized_pnl") is not None:
            is_losing = float(trade["unrealized_pnl"]) < -1e-9
        elif trade.get("pnl_usd") is not None:
            is_losing = float(trade["pnl_usd"]) < -1e-9
        elif trade.get("unrealized_r") is not None:
            is_losing = float(trade["unrealized_r"]) < -1e-9
        else:
            entry = trade.get("entry_price")
            curr = trade.get("current_price", trade.get("mark_price"))
            t_dir = _normalize_direction(trade.get("direction") or trade.get("action"))
            if entry is not None and curr is not None and t_dir in ("BUY", "SELL"):
                if t_dir == "BUY":
                    is_losing = float(curr) < float(entry) - 1e-12
                else:
                    is_losing = float(curr) > float(entry) + 1e-12

        if is_losing:
            return True

    return False


@dataclass
class StrictForexRiskConfig:
    """Immutable-by-default institutional Forex risk governance parameters."""

    paper_trading_only: bool = True
    risk_per_trade_pct: float = 0.35
    max_daily_loss_pct: float = 2.0
    max_weekly_loss_pct: float = 4.0
    max_total_exposure_pct: float = 300.0
    max_drawdown_pct: float = 6.0
    max_correlated_positions: int = 2
    max_consecutive_losses: int = 4
    mandatory_stop_loss: bool = True
    min_risk_reward: float = 1.60
    max_spread_to_typical: float = 2.20
    max_spread_to_stop_pct: float = 15.0
    no_martingale: bool = True
    no_averaging_down: bool = True
    min_data_quality_score: float = 0.70
    news_embargo_minutes: int = 20

    def __post_init__(self) -> None:
        self._sanitize(governance_override=False)

    def _sanitize(self, governance_override: bool = False) -> None:
        if not governance_override:
            self.paper_trading_only = True
        else:
            self.paper_trading_only = bool(self.paper_trading_only)

        self.risk_per_trade_pct = round(_clamp(self.risk_per_trade_pct, 0.10, 1.00), 4)
        self.max_daily_loss_pct = round(_clamp(self.max_daily_loss_pct, 0.25, 10.0), 4)
        self.max_weekly_loss_pct = round(
            _clamp(self.max_weekly_loss_pct, max(self.max_daily_loss_pct, 0.50), 15.0), 4
        )
        self.max_total_exposure_pct = round(_clamp(self.max_total_exposure_pct, 25.0, 1000.0), 2)
        self.max_drawdown_pct = round(_clamp(self.max_drawdown_pct, 1.0, 20.0), 4)
        self.max_correlated_positions = int(_clamp(self.max_correlated_positions, 1, 5))
        self.max_consecutive_losses = int(_clamp(self.max_consecutive_losses, 1, 10))
        # Non-negotiable safety invariants
        self.mandatory_stop_loss = True
        self.no_martingale = True
        self.no_averaging_down = True
        self.min_risk_reward = round(_clamp(self.min_risk_reward, 1.10, 5.0), 2)
        self.max_spread_to_typical = round(_clamp(self.max_spread_to_typical, 1.10, 5.0), 2)
        self.max_spread_to_stop_pct = round(_clamp(self.max_spread_to_stop_pct, 2.0, 35.0), 2)
        self.min_data_quality_score = round(_clamp(self.min_data_quality_score, 0.40, 0.99), 3)
        self.news_embargo_minutes = int(_clamp(self.news_embargo_minutes, 5, 120))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "paper_trading_only": self.paper_trading_only,
            "risk_per_trade_pct": self.risk_per_trade_pct,
            "max_daily_loss_pct": self.max_daily_loss_pct,
            "max_weekly_loss_pct": self.max_weekly_loss_pct,
            "max_total_exposure_pct": self.max_total_exposure_pct,
            "max_drawdown_pct": self.max_drawdown_pct,
            "max_correlated_positions": self.max_correlated_positions,
            "max_consecutive_losses": self.max_consecutive_losses,
            "mandatory_stop_loss": self.mandatory_stop_loss,
            "min_risk_reward": self.min_risk_reward,
            "max_spread_to_typical": self.max_spread_to_typical,
            "max_spread_to_stop_pct": self.max_spread_to_stop_pct,
            "no_martingale": self.no_martingale,
            "no_averaging_down": self.no_averaging_down,
            "min_data_quality_score": self.min_data_quality_score,
            "news_embargo_minutes": self.news_embargo_minutes,
        }

    def update_from_dict(
        self,
        updates: Dict[str, Any],
        governance_override: bool = False,
    ) -> "StrictForexRiskConfig":
        if not isinstance(updates, dict):
            return self
        explicit_override = bool(governance_override or updates.get("governance_override", False))
        allowed_fields = set(self.to_dict().keys())
        for key, val in updates.items():
            if key not in allowed_fields or val is None:
                continue
            if key == "paper_trading_only":
                if bool(val) is False and not explicit_override:
                    # Hard-block switching to real money without explicit governance override
                    self.paper_trading_only = True
                else:
                    self.paper_trading_only = bool(val)
            elif key in ("mandatory_stop_loss", "no_martingale", "no_averaging_down"):
                # Hard bans cannot be disabled
                setattr(self, key, True)
            elif key in ("max_correlated_positions", "max_consecutive_losses", "news_embargo_minutes"):
                setattr(self, key, int(val))
            else:
                setattr(self, key, float(val))
        self._sanitize(governance_override=explicit_override)
        return self


class ForexRiskManagementAgent:
    """
    Independent Forex Risk & Governance Gatekeeper with absolute veto power.

    Evaluates account-level circuit breakers, currency-leg correlation limits,
    news embargoes, spread quality, anti-Martingale, and anti-averaging-down rules.
    """

    def __init__(self, config: Optional[StrictForexRiskConfig] = None) -> None:
        self.config = config or StrictForexRiskConfig()

    @staticmethod
    def check_martingale_violation(
        proposed_risk_pct: float,
        last_trade_won: Optional[bool],
        prev_risk_pct: Optional[float],
    ) -> bool:
        return check_martingale_violation(proposed_risk_pct, last_trade_won, prev_risk_pct)

    @staticmethod
    def check_averaging_down_violation(
        pair: str,
        direction: str,
        open_trades: Optional[List[Dict[str, Any]]],
    ) -> bool:
        return check_averaging_down_violation(pair, direction, open_trades)

    @staticmethod
    def compute_data_quality_score(analysis: Dict[str, Any]) -> float:
        if "data_quality_score" in analysis and analysis["data_quality_score"] is not None:
            return round(_clamp(float(analysis["data_quality_score"]), 0.0, 1.0), 4)
        sources = analysis.get("data_sources_health") or []
        if not sources:
            return 0.92
        scores = [
            float(s.get("quality_score", 0.90))
            for s in sources
            if isinstance(s, dict) and s.get("quality_score") is not None
        ]
        if not scores:
            return 0.90
        return round(_clamp(sum(scores) / len(scores), 0.0, 1.0), 4)

    @staticmethod
    def compute_currency_leg_exposure(
        trades: List[Dict[str, Any]],
    ) -> Dict[str, int]:
        """
        Counts directional currency leg exposures across active trades/setups.
        Example: SELL EUR/USD + SELL GBP/USD -> {"EUR:SHORT": 1, "GBP:SHORT": 1, "USD:LONG": 2}.
        """
        counts: Dict[str, int] = {}
        for trade in trades:
            if not isinstance(trade, dict):
                continue
            status = str(trade.get("status", "OPEN")).strip().upper()
            if status not in ("OPEN", "ACTIVE", ""):
                continue
            direction = _normalize_direction(trade.get("direction") or trade.get("action"))
            if direction not in ("BUY", "SELL"):
                continue
            pair = str(trade.get("pair") or trade.get("instrument") or "")
            base, quote = _split_pair(pair, trade)
            if direction == "BUY":
                base_leg = f"{base}:LONG"
                quote_leg = f"{quote}:SHORT"
            else:
                base_leg = f"{base}:SHORT"
                quote_leg = f"{quote}:LONG"
            counts[base_leg] = counts.get(base_leg, 0) + 1
            counts[quote_leg] = counts.get(quote_leg, 0) + 1
        return counts

    def evaluate_account_risk(
        self,
        analysis: Dict[str, Any],
        account_state: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Evaluates portfolio-wide circuit breakers and current exposure state."""
        state = account_state or {}
        equity_usd = max(float(state.get("equity_usd", 100000.0)), 1.0)
        peak_equity_usd = max(float(state.get("peak_equity_usd", equity_usd)), equity_usd)
        daily_pnl_usd = float(state.get("daily_pnl_usd", 0.0))
        weekly_pnl_usd = float(state.get("weekly_pnl_usd", 0.0))
        consecutive_losses = int(state.get("consecutive_losses", 0))
        open_trades = list(state.get("open_trades") or [])

        daily_loss_pct = round(abs(min(0.0, daily_pnl_usd)) / equity_usd * 100.0, 4)
        weekly_loss_pct = round(abs(min(0.0, weekly_pnl_usd)) / equity_usd * 100.0, 4)
        drawdown_pct = round(
            max(0.0, (peak_equity_usd - equity_usd) / peak_equity_usd * 100.0), 4
        )
        data_quality_score = self.compute_data_quality_score(analysis)

        current_exposure_usd = sum(
            abs(float(t.get("notional_usd", 0.0)))
            for t in open_trades
            if isinstance(t, dict) and str(t.get("status", "OPEN")).upper() in ("OPEN", "ACTIVE", "")
        )
        current_exposure_pct = round(current_exposure_usd / equity_usd * 100.0, 2)
        leg_exposure = self.compute_currency_leg_exposure(open_trades)

        alerts: List[str] = list(state.get("alerts") or [])
        circuit_breaker_halted = bool(state.get("paper_trading_halted", False))

        if not self.config.paper_trading_only:
            # Extra visibility whenever governance override was explicitly invoked
            alerts.append("GOVERNANCE NOTICE: Paper-only lock overridden; verify broker mode.")

        if daily_loss_pct >= self.config.max_daily_loss_pct:
            circuit_breaker_halted = True
            alerts.append(
                f"CIRCUIT BREAKER HALT: Daily loss {daily_loss_pct:.2f}% >= "
                f"{self.config.max_daily_loss_pct:.2f}% daily limit."
            )

        if weekly_loss_pct >= self.config.max_weekly_loss_pct:
            circuit_breaker_halted = True
            alerts.append(
                f"CIRCUIT BREAKER HALT: Weekly loss {weekly_loss_pct:.2f}% >= "
                f"{self.config.max_weekly_loss_pct:.2f}% weekly limit."
            )

        if drawdown_pct >= self.config.max_drawdown_pct:
            circuit_breaker_halted = True
            alerts.append(
                f"CIRCUIT BREAKER HALT: Account drawdown {drawdown_pct:.2f}% >= "
                f"{self.config.max_drawdown_pct:.2f}% max drawdown limit."
            )

        if consecutive_losses >= self.config.max_consecutive_losses:
            circuit_breaker_halted = True
            alerts.append(
                f"CIRCUIT BREAKER HALT: {consecutive_losses} consecutive losses >= "
                f"{self.config.max_consecutive_losses} loss streak cap."
            )

        if data_quality_score < self.config.min_data_quality_score:
            circuit_breaker_halted = True
            alerts.append(
                f"CIRCUIT BREAKER HALT: Aggregate feed quality {data_quality_score:.2f} < "
                f"{self.config.min_data_quality_score:.2f} minimum threshold."
            )

        # Deduplicate alerts preserving order
        deduped_alerts: List[str] = []
        for msg in alerts:
            if msg not in deduped_alerts:
                deduped_alerts.append(msg)

        return {
            "timestamp": analysis.get("timestamp") or _utc_now_iso(),
            "paper_trading_only": self.config.paper_trading_only,
            "circuit_breaker_halted": circuit_breaker_halted,
            "alerts": deduped_alerts,
            "equity_usd": round(equity_usd, 2),
            "peak_equity_usd": round(peak_equity_usd, 2),
            "daily_pnl_usd": round(daily_pnl_usd, 2),
            "weekly_pnl_usd": round(weekly_pnl_usd, 2),
            "daily_loss_pct": daily_loss_pct,
            "weekly_loss_pct": weekly_loss_pct,
            "drawdown_pct": drawdown_pct,
            "consecutive_losses": consecutive_losses,
            "data_quality_score": data_quality_score,
            "open_positions_count": len(open_trades),
            "current_exposure_usd": round(current_exposure_usd, 2),
            "current_exposure_pct": current_exposure_pct,
            "remaining_exposure_pct": round(
                max(0.0, self.config.max_total_exposure_pct - current_exposure_pct), 2
            ),
            "currency_leg_exposure": leg_exposure,
            "config": self.config.to_dict(),
        }

    def find_embargo_events(
        self,
        base: str,
        quote: str,
        economic_calendar: List[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Returns `(relevant_upcoming_events, active_high_impact_embargo_events)`
        for `base` and `quote` currencies.
        """
        relevant: List[Dict[str, Any]] = []
        embargoed: List[Dict[str, Any]] = []

        for ev in economic_calendar or []:
            if not isinstance(ev, dict):
                continue
            ccy = str(ev.get("currency") or "").strip().upper()
            if ccy not in (base, quote, "ALL", "GLOBAL", "G10"):
                continue
            mins_raw = ev.get("minutes_until")
            mins = float(mins_raw) if mins_raw is not None else 9999.0
            if mins >= -30.0:
                relevant.append(ev)
            impact = str(ev.get("impact") or "").strip().upper()
            if impact in ("HIGH", "CRITICAL", "TIER_1", "3"):
                # Embargo new entries from 10 min post-release whipsaw up to news_embargo_minutes pre-release
                if -10.0 <= mins <= float(self.config.news_embargo_minutes):
                    embargoed.append(ev)

        relevant.sort(key=lambda e: float(e.get("minutes_until", 9999.0)))
        return relevant, embargoed

    def validate_setup(
        self,
        setup: Dict[str, Any],
        pair_data: Dict[str, Any],
        analysis: Dict[str, Any],
        account_state: Optional[Dict[str, Any]] = None,
        risk_summary: Optional[Dict[str, Any]] = None,
        pending_approved: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Runs all strict pre-trade risk checks on a candidate setup and populates
        `risk_approved`, `veto_exercised`, `veto_reasons`, and `risk_checks`.
        """
        state = account_state or {}
        summary = risk_summary or self.evaluate_account_risk(analysis, state)
        open_trades = list(state.get("open_trades") or [])
        extra_approved = list(pending_approved or [])
        combined_positions = open_trades + extra_approved

        pair = _normalize_pair(setup.get("pair") or pair_data.get("pair") or "EUR/USD")
        base, quote = _split_pair(pair, pair_data)
        action = _normalize_direction(setup.get("action"))
        is_order = action in ("BUY", "SELL")

        veto_reasons: List[str] = []

        # 1. Paper-trading lock check
        real_money_requested = bool(state.get("request_real_money_execution", False))
        paper_ok = bool(self.config.paper_trading_only and not real_money_requested)
        if not paper_ok:
            veto_reasons.append(
                "Real-money execution is hard-blocked: Forex desk operates strictly in PAPER TRADING mode."
            )

        # 2. Circuit breaker check
        cb_clear = not bool(summary["circuit_breaker_halted"])
        if not cb_clear:
            for alert in summary["alerts"]:
                if alert not in veto_reasons:
                    veto_reasons.append(alert)

        # 3. Data quality check
        dq_ok = float(summary["data_quality_score"]) >= self.config.min_data_quality_score
        if not dq_ok and cb_clear:
            veto_reasons.append(
                f"Data quality {summary['data_quality_score']:.2f} below {self.config.min_data_quality_score:.2f}."
            )

        # 4. Mandatory stop-loss check
        entry_price = float(setup.get("entry_price") or 0.0)
        stop_loss = setup.get("stop_loss")
        stop_dist = abs(entry_price - float(stop_loss)) if stop_loss is not None else 0.0
        sl_ok = stop_loss is not None and float(stop_loss) > 0.0 and stop_dist > 1e-9
        if is_order and self.config.mandatory_stop_loss and not sl_ok:
            veto_reasons.append("Mandatory stop-loss missing or zero-distance.")

        # 5. Minimum risk-reward check
        rr_ratio = float(setup.get("risk_reward_ratio") or 0.0)
        rr_ok = rr_ratio + 1e-6 >= self.config.min_risk_reward
        if is_order and not rr_ok:
            veto_reasons.append(
                f"Risk-reward ratio {rr_ratio:.2f} < minimum required {self.config.min_risk_reward:.2f}."
            )

        # 6. Spread checks (spread-to-typical & spread-to-stop %)
        spread_pips = float(setup.get("spread_pips") or 0.0)
        typical_spread_pips = max(float(setup.get("typical_spread_pips") or spread_pips or 0.1), 0.05)
        stop_distance_pips = max(float(setup.get("stop_distance_pips") or 1.0), 0.01)

        spread_ratio = spread_pips / typical_spread_pips
        spread_to_typical_ok = spread_ratio <= self.config.max_spread_to_typical + 1e-6
        if is_order and not spread_to_typical_ok:
            veto_reasons.append(
                f"Live spread {spread_pips:.2f} pips is {spread_ratio:.2f}x typical "
                f"(>{self.config.max_spread_to_typical:.2f}x limit)."
            )

        spread_to_stop_pct = (spread_pips / stop_distance_pips) * 100.0
        spread_to_stop_ok = spread_to_stop_pct <= self.config.max_spread_to_stop_pct + 1e-6
        if is_order and not spread_to_stop_ok:
            veto_reasons.append(
                f"Spread consumes {spread_to_stop_pct:.1f}% of stop distance "
                f"(>{self.config.max_spread_to_stop_pct:.1f}% max)."
            )

        # 7. High-impact news embargo check
        _, embargo_events = self.find_embargo_events(
            base, quote, analysis.get("economic_calendar") or []
        )
        news_embargo_clear = len(embargo_events) == 0
        if is_order and not news_embargo_clear:
            ev_desc = ", ".join(
                f"{e.get('currency')} {e.get('event')} ({int(float(e.get('minutes_until', 0)))}m)"
                for e in embargo_events[:2]
            )
            veto_reasons.append(
                f"High-impact news embargo active (<={self.config.news_embargo_minutes}m): {ev_desc}."
            )

        # 8. Anti-Martingale check
        consecutive_losses = int(state.get("consecutive_losses", 0))
        last_trade_won: Optional[bool] = state.get("last_trade_won")
        if last_trade_won is None and consecutive_losses > 0:
            last_trade_won = False
        prev_risk_pct = state.get("last_risk_pct")
        proposed_risk_pct = max(
            float(setup.get("account_risk_pct") or 0.0),
            float(self.config.risk_per_trade_pct),
        ) if is_order else float(self.config.risk_per_trade_pct)
        martingale_violated = check_martingale_violation(
            proposed_risk_pct, last_trade_won, prev_risk_pct
        )
        no_martingale_ok = not martingale_violated
        if is_order and martingale_violated:
            veto_reasons.append(
                f"Martingale ban violated: proposed risk {proposed_risk_pct:.2f}% > "
                f"previous losing trade risk {float(prev_risk_pct):.2f}%."
            )

        # 9. Anti-averaging-down check & duplicate open pair check
        avg_down_violated = check_averaging_down_violation(pair, action, open_trades)
        no_averaging_down_ok = not avg_down_violated
        if is_order and avg_down_violated:
            veto_reasons.append(
                f"Averaging-down ban violated: {pair} already has an open losing position."
            )

        pair_already_open = any(
            _normalize_pair(str(t.get("pair") or t.get("instrument") or "")) == pair
            and str(t.get("status", "OPEN")).upper() in ("OPEN", "ACTIVE", "")
            for t in combined_positions
            if isinstance(t, dict)
        )
        pair_not_open_ok = not pair_already_open
        if is_order and pair_already_open and not avg_down_violated:
            veto_reasons.append(f"Duplicate position blocked: {pair} already has an active open trade.")

        # 10. Correlated currency leg limit check
        leg_counts = self.compute_currency_leg_exposure(combined_positions)
        if action == "BUY":
            candidate_legs = [(f"{base}:LONG", f"LONG {base}"), (f"{quote}:SHORT", f"SHORT {quote}")]
        elif action == "SELL":
            candidate_legs = [(f"{base}:SHORT", f"SHORT {base}"), (f"{quote}:LONG", f"LONG {quote}")]
        else:
            candidate_legs = []

        correlated_legs_ok = True
        for leg_key, leg_label in candidate_legs:
            existing_count = leg_counts.get(leg_key, 0)
            if existing_count >= self.config.max_correlated_positions:
                correlated_legs_ok = False
                veto_reasons.append(
                    f"Correlated currency leg cap reached: {leg_label} already has "
                    f"{existing_count}/{self.config.max_correlated_positions} directional positions."
                )

        # 11. Gross notional exposure limit check
        equity_usd = max(float(summary["equity_usd"]), 1.0)
        existing_notional = sum(
            abs(float(t.get("notional_usd", 0.0)))
            for t in combined_positions
            if isinstance(t, dict) and str(t.get("status", "OPEN")).upper() in ("OPEN", "ACTIVE", "")
        )
        proposed_notional = abs(float(setup.get("notional_usd") or 0.0)) if is_order else 0.0
        projected_exposure_pct = ((existing_notional + proposed_notional) / equity_usd) * 100.0
        exposure_ok = projected_exposure_pct <= self.config.max_total_exposure_pct + 1e-6
        if is_order and not exposure_ok:
            veto_reasons.append(
                f"Total gross exposure {projected_exposure_pct:.1f}% exceeds "
                f"{self.config.max_total_exposure_pct:.1f}% equity cap."
            )

        signal_confluence_met = bool(setup.get("_signal_confluence_met", is_order))

        risk_checks: Dict[str, bool] = {
            "paper_trading_only": paper_ok,
            "circuit_breaker_clear": cb_clear,
            "data_quality_ok": dq_ok,
            "mandatory_stop_loss": sl_ok,
            "min_risk_reward": rr_ok,
            "spread_to_typical_ok": spread_to_typical_ok,
            "spread_to_stop_ok": spread_to_stop_ok,
            "news_embargo_clear": news_embargo_clear,
            "no_martingale": no_martingale_ok,
            "no_averaging_down": no_averaging_down_ok,
            "pair_not_already_open": pair_not_open_ok,
            "correlated_legs_ok": correlated_legs_ok,
            "exposure_within_limit": exposure_ok,
            "signal_confluence_met": signal_confluence_met,
        }

        all_risk_gates_pass = all(
            v for k, v in risk_checks.items() if k != "signal_confluence_met"
        )
        risk_approved = bool(is_order and signal_confluence_met and all_risk_gates_pass)
        veto_exercised = bool((is_order and not all_risk_gates_pass) or (not cb_clear) or (not paper_ok))

        setup["risk_checks"] = risk_checks
        setup["risk_approved"] = risk_approved
        setup["veto_exercised"] = veto_exercised
        setup["veto_reasons"] = veto_reasons
        setup.pop("_signal_confluence_met", None)
        return setup


class ForexTradeSetupEngine:
    """
    Constructs calibrated institutional FX setups across the 11-pair universe
    and enforces frequent WAIT / NO TRADE discipline + Risk Agent veto gates.
    """

    def __init__(
        self,
        risk_agent: Optional[ForexRiskManagementAgent] = None,
        config: Optional[StrictForexRiskConfig] = None,
    ) -> None:
        if risk_agent is not None:
            self.risk_agent = risk_agent
        else:
            self.risk_agent = ForexRiskManagementAgent(config=config)

    @property
    def config(self) -> StrictForexRiskConfig:
        return self.risk_agent.config

    @staticmethod
    def _extract_spread_and_atr(
        pair_data: Dict[str, Any],
    ) -> Tuple[float, float, float, float, float, float]:
        """
        Normalizes `pip_size`, `spread_price`, `spread_pips`, `typical_spread_pips`,
        `atr_h1_price`, and `atr_h4_price` regardless of whether upstream provided
        spreads/ATRs in price units or pips.
        """
        pair = _normalize_pair(pair_data.get("pair") or "EUR/USD")
        _, quote = _split_pair(pair, pair_data)
        default_pip = 0.01 if quote == "JPY" else 0.0001
        pip_size = float(pair_data.get("pip_size") or default_pip)
        if pip_size <= 0:
            pip_size = default_pip

        mid = float(pair_data.get("mid") or 0.0)
        bid = float(pair_data.get("bid") or 0.0)
        ask = float(pair_data.get("ask") or 0.0)
        if mid <= 0.0:
            if bid > 0.0 and ask > 0.0:
                mid = 0.5 * (bid + ask)
            else:
                mid = 152.00 if quote == "JPY" else 1.0850

        raw_ba = abs(ask - bid) if (ask > 0.0 and bid > 0.0) else 0.0
        raw_spread = float(pair_data.get("spread") if pair_data.get("spread") is not None else raw_ba)
        raw_typ = float(
            pair_data.get("typical_spread")
            if pair_data.get("typical_spread") is not None
            else (raw_spread if raw_spread > 0 else 1.0 * pip_size)
        )

        # Detect if `raw_spread` was supplied in pips vs price units
        if raw_ba > 0.0 and abs(raw_spread * pip_size - raw_ba) < abs(raw_spread - raw_ba):
            spread_pips = raw_spread
            spread_price = raw_spread * pip_size
        elif raw_ba == 0.0 and raw_spread >= 40.0 * pip_size:
            spread_pips = raw_spread
            spread_price = raw_spread * pip_size
        else:
            spread_price = raw_spread if raw_spread > 0.0 else (raw_ba if raw_ba > 0.0 else pip_size)
            spread_pips = spread_price / pip_size

        if raw_typ >= 40.0 * pip_size:
            typical_spread_pips = raw_typ
        else:
            typical_spread_pips = max(raw_typ / pip_size, 0.1)

        def _norm_atr(val: Any, fallback_pips: float) -> float:
            if val is None or float(val) <= 0.0:
                return fallback_pips * pip_size
            fval = float(val)
            # An hourly/4H ATR in FX is ~0.05%–2% of spot; if > 8% of spot it was given in pips
            if fval > mid * 0.08:
                return fval * pip_size
            return fval

        atr_h1_price = _norm_atr(pair_data.get("atr_h1"), 16.0)
        atr_h4_price = _norm_atr(pair_data.get("atr_h4"), 32.0)

        return (
            pip_size,
            spread_price,
            round(spread_pips, 3),
            round(typical_spread_pips, 3),
            atr_h1_price,
            atr_h4_price,
        )

    @staticmethod
    def _ccy_to_usd_rate(ccy: str, all_pairs: Dict[str, Any]) -> float:
        ccy = ccy.upper()
        if ccy == "USD":
            return 1.0
        direct_key = f"{ccy}/USD"
        inverse_key = f"USD/{ccy}"
        if direct_key in all_pairs and isinstance(all_pairs[direct_key], dict):
            mid = float(all_pairs[direct_key].get("mid") or 0.0)
            if mid > 0.0:
                return mid
        if inverse_key in all_pairs and isinstance(all_pairs[inverse_key], dict):
            mid = float(all_pairs[inverse_key].get("mid") or 0.0)
            if mid > 0.0:
                return 1.0 / mid
        return _FALLBACK_CCY_TO_USD.get(ccy, 1.0)

    @classmethod
    def _compute_position_sizing(
        cls,
        base: str,
        quote: str,
        entry_price: float,
        stop_loss: float,
        equity_usd: float,
        risk_pct: float,
        all_pairs: Dict[str, Any],
    ) -> Tuple[float, float, float]:
        """
        Computes `(position_size_units, risk_amount_usd, notional_usd)` with exact
        quote-to-USD and base-to-USD triangular conversion.
        """
        risk_amount_usd = round(equity_usd * (risk_pct / 100.0), 2)
        stop_dist_price = abs(entry_price - stop_loss)
        if stop_dist_price <= 1e-12 or entry_price <= 0.0:
            return 0.0, 0.0, 0.0

        if quote == "USD":
            quote_to_usd = 1.0
        elif base == "USD":
            quote_to_usd = 1.0 / entry_price
        else:
            quote_to_usd = cls._ccy_to_usd_rate(quote, all_pairs)

        risk_per_base_unit_usd = stop_dist_price * quote_to_usd
        if risk_per_base_unit_usd <= 1e-12:
            return 0.0, 0.0, 0.0

        raw_units = risk_amount_usd / risk_per_base_unit_usd
        if base == "USD":
            base_to_usd = 1.0
        elif quote == "USD":
            base_to_usd = entry_price
        else:
            base_to_usd = entry_price * quote_to_usd

        # Cap per-pair intrinsic leverage at 0.95x equity so tight intraday stops never over-leverage a single pair
        max_single_pair_notional = 0.95 * equity_usd
        if raw_units * base_to_usd > max_single_pair_notional and base_to_usd > 0.0:
            raw_units = max_single_pair_notional / base_to_usd

        # Round to nearest 100 units (micro-lot granularity) for clean institutional sizing
        units = max(100.0, round(raw_units / 100.0) * 100.0)
        actual_risk_usd = round(units * risk_per_base_unit_usd, 2)
        notional_usd = round(units * base_to_usd, 2)
        return float(units), actual_risk_usd, notional_usd

    @staticmethod
    def _derive_pillar_counts_fallback(
        pair_data: Dict[str, Any],
    ) -> Tuple[int, int]:
        bull = pair_data.get("independent_bullish_pillars")
        bear = pair_data.get("independent_bearish_pillars")
        if bull is not None and bear is not None:
            b_val = len(bull) if isinstance(bull, (list, tuple, set)) else int(bull)
            s_val = len(bear) if isinstance(bear, (list, tuple, set)) else int(bear)
            return b_val, s_val

        opinions = pair_data.get("agent_opinions") or []
        b_cnt = sum(
            1
            for op in opinions
            if isinstance(op, dict) and str(op.get("direction", "")).upper() in ("BULLISH", "BUY", "LONG")
        )
        s_cnt = sum(
            1
            for op in opinions
            if isinstance(op, dict) and str(op.get("direction", "")).upper() in ("BEARISH", "SELL", "SHORT")
        )
        return min(8, b_cnt), min(8, s_cnt)

    def _build_raw_setup(
        self,
        pair_key: str,
        pair_data: Dict[str, Any],
        analysis: Dict[str, Any],
        account_state: Dict[str, Any],
    ) -> Dict[str, Any]:
        pair = _normalize_pair(pair_data.get("pair") or pair_key)
        base, quote = _split_pair(pair, pair_data)
        (
            pip_size,
            spread_price,
            spread_pips,
            typical_spread_pips,
            atr_h1_price,
            atr_h4_price,
        ) = self._extract_spread_and_atr(pair_data)
        decimals = _price_decimals(pip_size)

        mid = float(pair_data.get("mid") or 0.0)
        bid = float(pair_data.get("bid") or (mid - 0.5 * spread_price))
        ask = float(pair_data.get("ask") or (mid + 0.5 * spread_price))
        if mid <= 0.0:
            mid = 0.5 * (bid + ask)

        forecasts = pair_data.get("forecasts") or {}
        f4h = forecasts.get("4H") or forecasts.get("H4") or {}
        f1h = forecasts.get("1H") or forecasts.get("H1") or f4h

        bull_4h = float(f4h.get("bullish_prob", 0.34))
        bear_4h = float(f4h.get("bearish_prob", 0.34))
        bull_1h = float(f1h.get("bullish_prob", bull_4h))
        bear_1h = float(f1h.get("bearish_prob", bear_4h))

        # Calibrated H4-led (65% 4H / 35% 1H) directional probabilities
        bull_prob = 0.65 * bull_4h + 0.35 * bull_1h
        bear_prob = 0.65 * bear_4h + 0.35 * bear_1h

        bull_pillars, bear_pillars = self._derive_pillar_counts_fallback(pair_data)
        if bull_prob > bear_prob + 1e-6 or (abs(bull_prob - bear_prob) <= 1e-6 and bull_pillars >= bear_pillars):
            lean_dir = "BUY"
            dominant_prob = max(bull_prob, bull_4h if bull_1h >= 0.50 else bull_prob)
            independent_pillars = bull_pillars
        else:
            lean_dir = "SELL"
            dominant_prob = max(bear_prob, bear_4h if bear_1h >= 0.50 else bear_prob)
            independent_pillars = bear_pillars

        disagreement_score = float(pair_data.get("disagreement_score", 0.45))
        quant_bt = pair_data.get("quant_backtest") or {}
        oos_expectancy_r = float(quant_bt.get("oos_expectancy_r", 0.0))
        best_strategy = str(quant_bt.get("best_strategy") or "Multi-Pillar FX Confluence")

        regime_obj = pair_data.get("market_regime")
        if isinstance(regime_obj, dict):
            primary_regime = str(regime_obj.get("primary_regime") or "MEAN_REVERTING_RANGE")
            vol_regime = str(regime_obj.get("volatility_regime") or "NORMAL")
        else:
            primary_regime = str(regime_obj or "MEAN_REVERTING_RANGE")
            vol_regime = "NORMAL"

        # Section 5 Frequent WAIT / NO TRADE Discipline
        signal_confluence_met = (
            independent_pillars >= 4
            and dominant_prob >= 0.54
            and disagreement_score <= 0.58
            and oos_expectancy_r > 0.04
        )

        if signal_confluence_met:
            action = lean_dir
            trigger_condition = (
                f"Active {action} signal aligned across {independent_pillars}/8 independent pillars "
                f"(p={dominant_prob:.2f}, OOS E[R]=+{oos_expectancy_r:.2f}R)."
            )
        elif independent_pillars >= 3 or dominant_prob >= 0.49:
            action = "WAIT"
            missing_parts: List[str] = []
            if independent_pillars < 4:
                missing_parts.append(f"4th independent pillar (currently {independent_pillars}/8)")
            if dominant_prob < 0.54:
                missing_parts.append(f"calibrated H4/H1 prob >= 0.54 (currently {dominant_prob:.2f})")
            if disagreement_score > 0.58:
                missing_parts.append(f"specialist disagreement <= 0.58 (currently {disagreement_score:.2f})")
            if oos_expectancy_r <= 0.04:
                missing_parts.append(f"walk-forward OOS expectancy > +0.04R (currently {oos_expectancy_r:+.2f}R)")
            direction_word = "bullish breakout" if lean_dir == "BUY" else "bearish breakdown"
            trigger_condition = (
                f"WAIT for {direction_word} confirmation: requires " + "; ".join(missing_parts) + "."
            )
        else:
            action = "NO TRADE"
            trigger_condition = (
                f"NO TRADE — low edge & weak confluence ({independent_pillars}/8 pillars, "
                f"p={dominant_prob:.2f}, OOS E[R]={oos_expectancy_r:+.2f}R). Stand aside."
            )

        # Price levels: Entry, Stop-Loss (structure + ATR), and Take-Profit targets
        ref_dir = action if action in ("BUY", "SELL") else lean_dir
        if action == "BUY":
            entry_price = round(ask, decimals)
        elif action == "SELL":
            entry_price = round(bid, decimals)
        else:
            entry_price = round(mid, decimals)

        zone_half_width = max(0.12 * atr_h1_price, 1.5 * pip_size)
        entry_zone = [
            round(entry_price - zone_half_width, decimals),
            round(entry_price + zone_half_width, decimals),
        ]

        # Structure-aware stop distance bounded between [1.25 * ATR_H1, 1.45 * ATR_H4]
        base_stop_dist = max(1.35 * atr_h1_price, 0.70 * atr_h4_price, 12.0 * pip_size)
        supports = [float(x) for x in (f4h.get("support_levels") or f1h.get("support_levels") or []) if x]
        resistances = [float(x) for x in (f4h.get("resistance_levels") or f1h.get("resistance_levels") or []) if x]

        stop_dist = base_stop_dist
        if ref_dir == "BUY" and supports:
            below = [s for s in supports if s < entry_price]
            if below:
                nearest_sup = max(below)
                candidate_dist = (entry_price - nearest_sup) + 0.20 * atr_h1_price
                if 0.85 * atr_h1_price <= candidate_dist <= 1.80 * atr_h4_price:
                    stop_dist = candidate_dist
        elif ref_dir == "SELL" and resistances:
            above = [r for r in resistances if r > entry_price]
            if above:
                nearest_res = min(above)
                candidate_dist = (nearest_res - entry_price) + 0.20 * atr_h1_price
                if 0.85 * atr_h1_price <= candidate_dist <= 1.80 * atr_h4_price:
                    stop_dist = candidate_dist

        # Primary TP multiple >= 1.8R (higher in trending regimes)
        if "TREND" in primary_regime.upper():
            primary_rr = 2.20
            tp2_rr = 2.60
            holding_period = "12–36 hours (H4 Trend Continuation)"
        elif "CHOPPY" in primary_regime.upper() or "CRISIS" in primary_regime.upper():
            primary_rr = 1.85
            tp2_rr = 2.30
            holding_period = "4–12 hours (Tactical Defensive Horizon)"
        else:
            primary_rr = 2.00
            tp2_rr = 2.40
            holding_period = "8–24 hours (Intraday-to-Swing)"

        if ref_dir == "BUY":
            stop_loss = round(entry_price - stop_dist, decimals)
            tp1_price = round(entry_price + 1.60 * stop_dist, decimals)
            tp_primary = round(entry_price + primary_rr * stop_dist, decimals)
            tp2_price = round(entry_price + tp2_rr * stop_dist, decimals)
        else:
            stop_loss = round(entry_price + stop_dist, decimals)
            tp1_price = round(entry_price - 1.60 * stop_dist, decimals)
            tp_primary = round(entry_price - primary_rr * stop_dist, decimals)
            tp2_price = round(entry_price - tp2_rr * stop_dist, decimals)

        actual_stop_dist = max(abs(entry_price - stop_loss), pip_size)
        actual_rr = round(abs(tp_primary - entry_price) / actual_stop_dist, 2)
        stop_distance_pips = round(actual_stop_dist / pip_size, 1)

        take_profit_targets = [
            {"label": "TP1 (1.6R)", "price": tp1_price, "rr": 1.60, "allocation_pct": 40},
            {"label": f"TP2 ({tp2_rr:.1f}R)", "price": tp2_price, "rr": tp2_rr, "allocation_pct": 60},
        ]

        # Position sizing (active orders compute exact live units; WAIT/NO TRADE risk $0)
        equity_usd = max(float(account_state.get("equity_usd", 100000.0)), 1.0)
        if action in ("BUY", "SELL"):
            proposed_risk_pct = self.config.risk_per_trade_pct
            units, risk_usd, notional_usd = self._compute_position_sizing(
                base=base,
                quote=quote,
                entry_price=entry_price,
                stop_loss=stop_loss,
                equity_usd=equity_usd,
                risk_pct=proposed_risk_pct,
                all_pairs=analysis.get("pairs") or {},
            )
            account_risk_pct = round((risk_usd / equity_usd) * 100.0, 4)
            # Preserve configured proposed_risk_pct if rounding differs by <0.01% so Martingale checks stay exact
            if abs(account_risk_pct - proposed_risk_pct) < 0.015:
                account_risk_pct = proposed_risk_pct
        else:
            units, risk_usd, notional_usd, account_risk_pct = 0.0, 0.0, 0.0, 0.0

        upcoming_events, _ = self.risk_agent.find_embargo_events(
            base, quote, analysis.get("economic_calendar") or []
        )
        during_news_window = any(
            abs(float(ev.get("minutes_until", 9999.0))) <= 60.0
            and str(ev.get("impact", "")).upper() in ("HIGH", "MEDIUM", "CRITICAL")
            for ev in upcoming_events
        )

        f_conf = float(f4h.get("confidence", f1h.get("confidence", dominant_prob)))
        calibrated_conf = round(
            _clamp(0.55 * f_conf + 0.45 * dominant_prob * (1.0 - 0.35 * disagreement_score), 0.15, 0.92),
            4,
        )

        raw_invalidation = str(
            f4h.get("invalidation")
            or f1h.get("invalidation")
            or f"H1/H4 close beyond {stop_loss:.{decimals}f} invalidates {ref_dir} structure."
        )
        if action == "WAIT":
            invalidation_text = f"{raw_invalidation} | {trigger_condition}"
        elif action == "NO TRADE":
            invalidation_text = trigger_condition
        else:
            invalidation_text = f"Hard Stop @ {stop_loss:.{decimals}f} ({stop_distance_pips:.1f} pips): {raw_invalidation}"

        supporting = list(pair_data.get("supporting_evidence") or [])
        conflicting = list(pair_data.get("conflicting_evidence") or [])
        if not supporting:
            supporting = [
                f"{independent_pillars}/8 independent pillars aligned ({lean_dir}, p={dominant_prob:.2f})",
                f"Walk-forward strategy '{best_strategy}' OOS E[R]={oos_expectancy_r:+.2f}R",
            ]
        if not conflicting and disagreement_score > 0.30:
            conflicting = [
                f"Cross-pillar disagreement index at {disagreement_score:.2f} in {primary_regime} regime"
            ]

        ts_compact = (
            str(analysis.get("timestamp") or _utc_now_iso())
            .replace("-", "")
            .replace(":", "")
            .replace(".", "")[:15]
        )
        setup_id = f"FX-{base}{quote}-{ts_compact}"

        return {
            "setup_id": setup_id,
            "pair": pair,
            "base": base,
            "quote": quote,
            "action": action,
            "directional_lean": lean_dir,
            "entry_zone": entry_zone,
            "entry_price": entry_price,
            "stop_loss": stop_loss,
            "take_profit_targets": take_profit_targets,
            "take_profit": tp_primary,
            "risk_reward_ratio": actual_rr,
            "position_size_units": units,
            "account_risk_pct": account_risk_pct,
            "risk_amount_usd": risk_usd,
            "notional_usd": notional_usd,
            "expected_holding_period": holding_period,
            "timeframe": "H1/H4",
            "market_regime": primary_regime,
            "volatility_regime": vol_regime,
            "strategy": best_strategy,
            "supporting_evidence": supporting,
            "conflicting_evidence": conflicting,
            "upcoming_events": upcoming_events[:5],
            "during_news_window": during_news_window,
            "confidence": calibrated_conf,
            "probability": round(dominant_prob, 4),
            "independent_pillars": independent_pillars,
            "disagreement_score": round(disagreement_score, 4),
            "oos_expectancy_r": round(oos_expectancy_r, 4),
            "spread_pips": spread_pips,
            "typical_spread_pips": typical_spread_pips,
            "stop_distance_pips": stop_distance_pips,
            "trigger_condition": trigger_condition,
            "invalidation": invalidation_text,
            "risk_approved": False,
            "veto_exercised": False,
            "veto_reasons": [],
            "risk_checks": {},
            "_signal_confluence_met": signal_confluence_met,
        }

    def generate_pair_setup(
        self,
        pair: str,
        pair_data: Dict[str, Any],
        analysis: Dict[str, Any],
        account_state: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Generates and risk-validates a single currency pair setup."""
        state = account_state or {}
        summary = self.risk_agent.evaluate_account_risk(analysis, state)
        raw_setup = self._build_raw_setup(pair, pair_data, analysis, state)
        return self.risk_agent.validate_setup(
            setup=raw_setup,
            pair_data=pair_data,
            analysis=analysis,
            account_state=state,
            risk_summary=summary,
        )

    def evaluate_universe(
        self,
        analysis: Dict[str, Any],
        account_state: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Evaluates all currency pairs in `analysis["pairs"]` in conviction order,
        enforcing portfolio-level circuit breakers, currency-leg correlation caps,
        and total gross exposure limits across newly approved setups.
        """
        state = account_state or {}
        risk_summary = self.risk_agent.evaluate_account_risk(analysis, state)
        pairs_dict = analysis.get("pairs") or {}

        raw_candidates: List[Tuple[float, str, Dict[str, Any], Dict[str, Any]]] = []
        for pair_key, pair_data in pairs_dict.items():
            if not isinstance(pair_data, dict):
                continue
            raw_setup = self._build_raw_setup(pair_key, pair_data, analysis, state)
            # Rank actionable candidates highest by confluence * probability * OOS expectancy
            priority = (
                (100.0 if raw_setup["action"] in ("BUY", "SELL") else (10.0 if raw_setup["action"] == "WAIT" else 0.0))
                + float(raw_setup["independent_pillars"]) * 3.0
                + float(raw_setup["probability"]) * 20.0
                + float(raw_setup["oos_expectancy_r"]) * 15.0
                - float(raw_setup["disagreement_score"]) * 10.0
            )
            raw_candidates.append((priority, raw_setup["pair"], raw_setup, pair_data))

        raw_candidates.sort(key=lambda item: item[0], reverse=True)

        approved_setups: List[Dict[str, Any]] = []
        vetoed_setups: List[Dict[str, Any]] = []
        wait_setups: List[Dict[str, Any]] = []
        no_trade_setups: List[Dict[str, Any]] = []
        all_setups: List[Dict[str, Any]] = []
        setups_by_pair: Dict[str, Dict[str, Any]] = {}

        for _, norm_pair, raw_setup, pair_data in raw_candidates:
            validated = self.risk_agent.validate_setup(
                setup=raw_setup,
                pair_data=pair_data,
                analysis=analysis,
                account_state=state,
                risk_summary=risk_summary,
                pending_approved=approved_setups,
            )
            all_setups.append(validated)
            setups_by_pair[norm_pair] = validated

            if validated["risk_approved"]:
                approved_setups.append(validated)
            elif validated["action"] in ("BUY", "SELL") and validated["veto_exercised"]:
                vetoed_setups.append(validated)
            elif validated["action"] == "WAIT":
                wait_setups.append(validated)
            else:
                no_trade_setups.append(validated)

        # Update risk_summary with post-evaluation batch counts
        projected_leg_exposure = self.risk_agent.compute_currency_leg_exposure(
            list(state.get("open_trades") or []) + approved_setups
        )
        risk_summary["approved_new_setups_count"] = len(approved_setups)
        risk_summary["vetoed_setups_count"] = len(vetoed_setups)
        risk_summary["wait_setups_count"] = len(wait_setups)
        risk_summary["no_trade_setups_count"] = len(no_trade_setups)
        risk_summary["projected_currency_leg_exposure"] = projected_leg_exposure

        return {
            "timestamp": analysis.get("timestamp") or _utc_now_iso(),
            "circuit_breaker_halted": risk_summary["circuit_breaker_halted"],
            "alerts": risk_summary["alerts"],
            "risk_summary": risk_summary,
            "setups": all_setups,
            "setups_by_pair": setups_by_pair,
            "approved_setups": approved_setups,
            "vetoed_setups": vetoed_setups,
            "wait_setups": wait_setups,
            "no_trade_setups": no_trade_setups,
        }

    def generate_setups(
        self,
        analysis: Dict[str, Any],
        account_state: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Convenience wrapper returning the ranked list of validated pair setups."""
        return self.evaluate_universe(analysis, account_state)["setups"]
