"""
Multi-Agent AI Forex Quantitative Intelligence Desk Package.

Integrates:
- `ForexDataHub`: Live Capital.com DEMO 11-pair + 6-benchmark OHLCV/spreads, CFTC COT,
  G8 Central Bank & Macro fundamentals, Economic Calendar, and Verified News RSS
- `ChiefForexIntelligenceEngine`: 12 specialized two-sided (Base vs Quote) Forex agents,
  8-currency G10 strength ranking, OOS candlestick hypothesis testing, purged walk-forward
  quant backtesting, and calibrated 1H/4H/1D/1W probability forecasting
- `ForexRiskManagementAgent` & `ForexTradeSetupEngine`: Strict paper-trading risk safeguards
  (0.25%-0.50% default risk, No Martingale, No Averaging Down, correlated leg caps, Veto)
- `ForexPaperLedger` & `DailyForexReportGenerator`: SQLite forecast/trade ledger, 500-path
  Monte Carlo, 5-way sliced analytics, non-mutating learning proposals, & A-J Daily Report
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

from .agents import ChiefForexIntelligenceEngine
from .data_sources import BENCHMARK_EPICS, FOREX_PAIRS, G8_MACRO_PROFILES, G10_CURRENCIES, PAIR_METADATA, ForexDataHub
from .ledger_and_reports import DailyForexReportGenerator, ForexPaperLedger
from .risk_and_execution import (
    ForexRiskManagementAgent,
    ForexTradeSetupEngine,
    StrictForexRiskConfig,
    check_averaging_down_violation,
    check_martingale_violation,
)


class ForexDeskService:
    """Unified coordinator service for the Multi-Agent AI Forex Intelligence Desk."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        broker: Any = None,
    ) -> None:
        self.broker = broker
        self.data_hub = ForexDataHub(broker=broker)
        self.engine = ChiefForexIntelligenceEngine()
        self.risk_config = StrictForexRiskConfig()
        self.risk_agent = ForexRiskManagementAgent(config=self.risk_config)
        self.setup_engine = ForexTradeSetupEngine(risk_agent=self.risk_agent, config=self.risk_config)
        self.ledger = ForexPaperLedger(db_path=db_path, seed_historical=True)
        self._lock = threading.RLock()
        self._cached_dashboard: Optional[Dict[str, Any]] = None
        self._cached_ts: float = 0.0
        self._last_analysis: Optional[Dict[str, Any]] = None

    def run_daily_research_scan(
        self,
        force_offline: bool = False,
    ) -> Dict[str, Any]:
        """Execute the complete 14-step daily research, forecasting, setup, paper-trade & report pipeline."""
        with self._lock:
            universe = self.data_hub.fetch_universe(broker=self.broker, force_offline=force_offline)
            analysis = self.engine.analyze_universe(universe)
            self._last_analysis = analysis

            pairs_map: Dict[str, Any] = analysis.get("pairs", {})
            for p_info in pairs_map.values():
                if isinstance(p_info.get("independent_bullish_pillars"), (list, tuple, set)):
                    p_info["independent_bullish_pillar_names"] = list(p_info["independent_bullish_pillars"])
                    p_info["independent_bullish_pillars"] = len(p_info["independent_bullish_pillar_names"])
                if isinstance(p_info.get("independent_bearish_pillars"), (list, tuple, set)):
                    p_info["independent_bearish_pillar_names"] = list(p_info["independent_bearish_pillars"])
                    p_info["independent_bearish_pillars"] = len(p_info["independent_bearish_pillar_names"])

            # Mark existing open paper trades to live market prices (auto-triggers SL/TP hits)
            live_price_snapshot = {}
            for pair_name, pdata in pairs_map.items():
                h1_bars = analysis.get("charts_by_pair", {}).get(pair_name, {}).get("H1", [])
                bar_hi = float(h1_bars[-1]["h"]) if h1_bars else float(pdata.get("ask", pdata.get("mid", 0.0)))
                bar_lo = float(h1_bars[-1]["l"]) if h1_bars else float(pdata.get("bid", pdata.get("mid", 0.0)))
                live_price_snapshot[pair_name] = {
                    "bid": float(pdata.get("bid", pdata.get("mid", 0.0))),
                    "ask": float(pdata.get("ask", pdata.get("mid", 0.0))),
                    "mid": float(pdata.get("mid", 0.0)),
                    "high": bar_hi,
                    "low": bar_lo,
                }
            self.ledger.mark_to_market(live_price_snapshot)

            # Log calibrated multi-horizon forecasts
            pair_forecasts = {p: d.get("forecasts", {}) for p, d in pairs_map.items()}
            self.ledger.record_forecasts(pair_forecasts, timestamp=analysis.get("timestamp"))

            # Evaluate strict risk gates & generate BUY / SELL / WAIT / NO TRADE setups
            acct_before = self.ledger.get_account_state()
            eval_bundle = self.setup_engine.evaluate_universe(analysis, account_state=acct_before)
            self.ledger.set_halt_state(
                halted=bool(eval_bundle.get("circuit_breaker_halted", False)),
                alerts=list(eval_bundle.get("alerts", [])),
            )

            # Automatically open paper trades for risk-approved setups (strictly paper ledger!)
            if not eval_bundle.get("circuit_breaker_halted", False):
                for approved_setup in eval_bundle.get("approved_setups", []):
                    self.ledger.open_paper_trade(approved_setup)

            return self._assemble_dashboard_payload(analysis, eval_bundle)

    def _assemble_dashboard_payload(
        self,
        analysis: Dict[str, Any],
        eval_bundle: Dict[str, Any],
    ) -> Dict[str, Any]:
        setups_by_pair = eval_bundle.get("setups_by_pair", {})
        for p_info in analysis.get("pairs", {}).values():
            if "market_regime" not in p_info and "regime" in p_info:
                p_info["market_regime"] = p_info["regime"]

        enriched_strength = []
        for c_item in analysis.get("currency_strength", []):
            comps = c_item.get("components", {})
            enriched_strength.append(
                {
                    **c_item,
                    "momentum_score": c_item.get("momentum_score", comps.get("empirical_price", 0.0)),
                    "yield_carry_score": c_item.get("yield_carry_score", comps.get("carry_real_yield", 0.0)),
                    "cb_score": c_item.get("cb_score", comps.get("central_bank", 0.0)),
                    "commodity_score": c_item.get("commodity_score", comps.get("commodity_tot", 0.0)),
                    "positioning_score": c_item.get("positioning_score", comps.get("risk_sentiment", 0.0)),
                }
            )

        enriched_rankings = []
        for idx, r_item in enumerate(analysis.get("pair_rankings", []), start=1):
            p_name = r_item.get("pair", "")
            s_obj = setups_by_pair.get(p_name, {})
            p_info = analysis.get("pairs", {}).get(p_name, {})
            f1h = p_info.get("forecasts", {}).get("1H", {})
            f4h = p_info.get("forecasts", {}).get("4H", {})
            f1d = p_info.get("forecasts", {}).get("1D", {})
            pip_sz = max(float(p_info.get("pip_size", 0.0001)), 1e-6)
            spread_pips = round(float(p_info.get("spread", 0.0)) / pip_sz, 2)
            reg_obj = p_info.get("regime") or p_info.get("market_regime") or {}
            enriched_rankings.append(
                {
                    **r_item,
                    "rank": idx,
                    "score": float(r_item.get("composite_score", r_item.get("score", 0.0))),
                    "action": s_obj.get("action", r_item.get("action", "NO TRADE")),
                    "regime": reg_obj.get("primary_regime", r_item.get("primary_regime", r_item.get("regime", "RANGING"))),
                    "prob_1h": max(float(f1h.get("bullish_prob", 0.33)), float(f1h.get("bearish_prob", 0.33))),
                    "prob_4h": max(float(f4h.get("bullish_prob", 0.33)), float(f4h.get("bearish_prob", 0.33))),
                    "prob_1d": max(float(f1d.get("bullish_prob", 0.33)), float(f1d.get("bearish_prob", 0.33))),
                    "spread_pips": spread_pips,
                    "disagreement": float(p_info.get("disagreement_score", r_item.get("disagreement_score", r_item.get("disagreement", 0.0)))),
                }
            )

        acct_state = self.ledger.get_account_state()
        history = self.ledger.get_trades_history(limit=60)
        closed_trades = [t for t in history if str(t.get("status", "")).upper() == "CLOSED"]
        acct_payload = {
            **acct_state,
            "closed_trades": closed_trades[:35],
        }
        performance = self.ledger.compute_performance_analytics()
        daily_report = DailyForexReportGenerator.generate(
            analysis=analysis,
            setups=eval_bundle,
            risk_summary=eval_bundle.get("risk_summary"),
            account_state=acct_payload,
            performance=performance,
        )

        global_reg = analysis.get("global_regime", {})
        global_context = {
            **global_reg,
            **analysis.get("global_context", {}),
            "vix": global_reg.get("vix_level"),
            "dxy": global_reg.get("dxy_level"),
            "spx": global_reg.get("spx_level"),
            "gold": global_reg.get("gold_price"),
            "oil": global_reg.get("oil_price"),
            "copper": global_reg.get("copper_price"),
            "geopolitical_risk": global_reg.get("geopolitical_risk_index"),
            "risk_sentiment": global_reg.get("primary_regime", "NEUTRAL"),
        }
        news_items = analysis.get("news_feed") or analysis.get("news_wire", {}).get("headlines", [])

        payload = {
            "timestamp": analysis.get("timestamp"),
            "global_context": global_context,
            "global_regime": global_reg,
            "benchmarks": analysis.get("benchmarks", {}),
            "currency_strength": enriched_strength,
            "pair_rankings": enriched_rankings,
            "pairs": analysis.get("pairs", {}),
            "charts_by_pair": analysis.get("charts_by_pair", {}),
            "trade_setups": eval_bundle.get("setups", []),
            "economic_calendar": analysis.get("economic_calendar", []),
            "news_feed": news_items,
            "paper_account": acct_payload,
            "risk_config": self.risk_config.to_dict(),
            "risk_summary": eval_bundle.get("risk_summary", {}),
            "performance": performance,
            "daily_report": daily_report,
            "data_sources_health": analysis.get("data_sources_health", []),
        }
        self._cached_dashboard = payload
        self._cached_ts = time.monotonic()
        return payload

    def get_dashboard(self, force_offline: bool = False) -> Dict[str, Any]:
        with self._lock:
            if self._cached_dashboard is not None and (time.monotonic() - self._cached_ts) < 45.0:
                return self._cached_dashboard
            return self.run_daily_research_scan(force_offline=force_offline)

    def close_paper_trade(self, trade_id: str, exit_price: float) -> Dict[str, Any]:
        with self._lock:
            closed = self.ledger.close_paper_trade(
                trade_id=trade_id,
                exit_price=exit_price,
                reason="MANUAL_DESK_CLOSE",
            )
            if self._last_analysis is not None:
                acct_now = self.ledger.get_account_state()
                eval_bundle = self.setup_engine.evaluate_universe(self._last_analysis, account_state=acct_now)
                dash = self._assemble_dashboard_payload(self._last_analysis, eval_bundle)
            else:
                dash = self.run_daily_research_scan()
            return {"closed_trade": closed, "dashboard": dash}

    def update_risk_config(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            self.risk_config.update_from_dict(updates, governance_override=False)
            if self._last_analysis is not None:
                acct_now = self.ledger.get_account_state()
                eval_bundle = self.setup_engine.evaluate_universe(self._last_analysis, account_state=acct_now)
                self.ledger.set_halt_state(
                    halted=bool(eval_bundle.get("circuit_breaker_halted", False)),
                    alerts=list(eval_bundle.get("alerts", [])),
                )
                return self._assemble_dashboard_payload(self._last_analysis, eval_bundle)
            return self.run_daily_research_scan()


__all__ = [
    "BENCHMARK_EPICS",
    "FOREX_PAIRS",
    "G8_MACRO_PROFILES",
    "G10_CURRENCIES",
    "PAIR_METADATA",
    "ChiefForexIntelligenceEngine",
    "DailyForexReportGenerator",
    "ForexDataHub",
    "ForexDeskService",
    "ForexPaperLedger",
    "ForexRiskManagementAgent",
    "ForexTradeSetupEngine",
    "StrictForexRiskConfig",
    "check_averaging_down_violation",
    "check_martingale_violation",
]
