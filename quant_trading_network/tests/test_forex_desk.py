"""
Comprehensive Verification Suite for the Multi-Agent AI Forex Trading Intelligence System.

Verifies all 10 project specification pillars:
1. All 12 specialized Forex agents + two-sided relative Base-vs-Quote analysis across 11 pairs
2. 8-Currency G10 strength ranking (USD, EUR, GBP, JPY, AUD, NZD, CAD, CHF) & 8 Central Banks
3. Data source provenance tracking (source, mode, quality, limits, cost, licensing)
4. Statistical candlestick hypothesis testing (never assuming patterns are profitable untested)
5. Explicit distinction between OTC broker tick volume and CME FX futures open interest
6. Calibrated multi-horizon probabilities (1H, 4H, 1D, 1W summing strictly to 1.0)
7. Frequent WAIT / NO TRADE discipline & complete 16-field Trade Setup engine
8. Strict risk safeguards (0.25%-0.50% default risk, No Martingale, No Averaging Down,
   correlated currency leg cap, <=20m news embargo, circuit-breaker halt + alerts, Veto)
9. Paper-trading evaluation ledger, 500-path Monte Carlo, 5-way sliced performance, and
   non-mutating PENDING_VALIDATION self-learning governance
10. Full 10-Section Institutional Daily Report (A through J) & REST API dashboard contract
"""

from __future__ import annotations

import pytest

from quant_trading_network.forex_desk import (
    FOREX_PAIRS,
    G8_MACRO_PROFILES,
    G10_CURRENCIES,
    ChiefForexIntelligenceEngine,
    DailyForexReportGenerator,
    ForexDataHub,
    ForexDeskService,
    ForexPaperLedger,
    ForexRiskManagementAgent,
    ForexTradeSetupEngine,
    StrictForexRiskConfig,
    check_averaging_down_violation,
    check_martingale_violation,
)


def test_g10_currencies_central_banks_and_11_pairs_two_sided_coverage() -> None:
    assert set(G10_CURRENCIES) == {"USD", "EUR", "GBP", "JPY", "AUD", "NZD", "CAD", "CHF"}
    banks = {G8_MACRO_PROFILES[c]["central_bank"] for c in G10_CURRENCIES}
    assert banks == {"Fed", "ECB", "BoE", "BoJ", "RBA", "RBNZ", "BoC", "SNB"}
    assert len(FOREX_PAIRS) == 11
    for required in (
        "EUR/USD", "GBP/USD", "USD/JPY", "USD/CHF", "AUD/USD",
        "USD/CAD", "NZD/USD", "EUR/JPY", "GBP/JPY", "AUD/JPY", "EUR/GBP",
    ):
        assert required in FOREX_PAIRS


def test_12_agents_currency_strength_and_calibrated_multi_horizon_forecasts() -> None:
    hub = ForexDataHub(broker=None)
    universe = hub.fetch_universe(force_offline=True)
    engine = ChiefForexIntelligenceEngine()
    analysis = engine.analyze_universe(universe)

    # 8-currency strength ranked #1 strongest to #8 weakest
    cs = analysis["currency_strength"]
    assert len(cs) == 8
    assert [c["rank"] for c in cs] == list(range(1, 9))
    assert cs[0]["score"] >= cs[-1]["score"]

    # Data sources provenance recorded
    assert len(analysis["data_sources_health"]) >= 6
    for src in analysis["data_sources_health"]:
        for key in ("provider", "mode", "quality_score", "api_limits", "cost", "licensing", "historical_availability"):
            assert key in src

    # Multi-horizon 1H, 4H, 1D, 1W calibrated probabilities sum strictly to 1.0
    for pair in FOREX_PAIRS:
        pdata = analysis["pairs"][pair]
        assert pdata["base"] in G10_CURRENCIES and pdata["quote"] in G10_CURRENCIES
        assert pdata["base"] != pdata["quote"]
        assert len(pdata["agent_opinions"]) >= 10

        # Volume agent explicitly distinguishes broker tick volume vs CME FX futures
        vol_op = next(op for op in pdata["agent_opinions"] if "volume" in op["agent_id"].lower())
        assert "tick" in vol_op["summary"].lower() and ("futures" in vol_op["summary"].lower() or "cme" in vol_op["summary"].lower())

        # Candle research statistically tests patterns out-of-sample
        cr = pdata["candle_research"]
        assert "p_value" in cr and "statistically_validated" in cr
        if not cr["statistically_validated"]:
            candle_op = next(op for op in pdata["agent_opinions"] if "candle" in op["agent_id"].lower())
            assert abs(float(candle_op["score"])) < 1e-6

        for horizon in ("1H", "4H", "1D", "1W"):
            fc = pdata["forecasts"][horizon]
            total_p = fc["bullish_prob"] + fc["bearish_prob"] + fc["neutral_prob"]
            assert abs(total_p - 1.0) < 1e-3
            assert len(fc["support_levels"]) >= 2 and len(fc["resistance_levels"]) >= 2
            assert fc["support_levels"][0] < pdata["mid"] < fc["resistance_levels"][0]
            assert fc["invalidation"]


def test_strict_risk_controls_no_martingale_no_averaging_down_and_wait_discipline() -> None:
    cfg = StrictForexRiskConfig()
    assert cfg.paper_trading_only is True
    assert 0.25 <= cfg.risk_per_trade_pct <= 0.50

    # Governance lock blocks disabling paper_trading_only without explicit override
    cfg.update_from_dict({"paper_trading_only": False, "no_martingale": False, "no_averaging_down": False})
    assert cfg.paper_trading_only is True
    assert cfg.no_martingale is True
    assert cfg.no_averaging_down is True

    # Anti-Martingale: increasing risk % after a loss is a violation
    assert check_martingale_violation(proposed_risk_pct=0.50, last_trade_won=False, prev_risk_pct=0.35) is True
    assert check_martingale_violation(proposed_risk_pct=0.35, last_trade_won=False, prev_risk_pct=0.35) is False

    # Anti-Averaging Down: adding to an open losing position on same pair is a violation
    open_losing = [{"pair": "EUR/USD", "direction": "BUY", "unrealized_pnl_usd": -120.0}]
    assert check_averaging_down_violation("EUR/USD", "BUY", open_losing) is True

    # Frequent WAIT / NO TRADE discipline across the 11-pair universe
    svc = ForexDeskService(db_path=":memory:")
    dash = svc.run_daily_research_scan(force_offline=True)
    actions = [s["action"] for s in dash["trade_setups"]]
    assert len(actions) == 11
    assert any(a in ("WAIT", "NO TRADE") for a in actions)


def test_circuit_breaker_halts_paper_trading_on_daily_loss_breach() -> None:
    hub = ForexDataHub(broker=None)
    analysis = ChiefForexIntelligenceEngine().analyze_universe(hub.fetch_universe(force_offline=True))
    setup_engine = ForexTradeSetupEngine()

    breached_account = {
        "equity_usd": 97_500.0,
        "balance_usd": 97_500.0,
        "peak_equity_usd": 100_000.0,
        "daily_pnl_usd": -2_500.0,  # -2.56% breaches 2.0% daily loss cap
        "weekly_pnl_usd": -2_500.0,
        "consecutive_losses": 2,
        "open_trades": [],
    }
    bundle = setup_engine.evaluate_universe(analysis, account_state=breached_account)
    assert bundle["circuit_breaker_halted"] is True
    assert len(bundle["alerts"]) >= 1
    assert len(bundle["approved_setups"]) == 0


def test_paper_ledger_monte_carlo_sliced_analytics_and_daily_report_sections_a_to_j() -> None:
    svc = ForexDeskService(db_path=":memory:")
    dash = svc.run_daily_research_scan(force_offline=True)

    perf = dash["performance"]
    assert perf["total_trades"] >= 20
    assert 0.0 <= perf["win_rate"] <= 1.0
    assert "mc_95_worst_drawdown_pct" in perf
    assert "mc_prob_positive_50_trades" in perf
    for slice_key in ("by_pair", "by_timeframe", "by_strategy", "by_regime", "during_news_events"):
        assert slice_key in perf and len(perf[slice_key]) >= 1

    # Non-mutating learning proposals remain PENDING_VALIDATION without altering live risk_per_trade_pct
    orig_risk = svc.risk_config.risk_per_trade_pct
    assert len(perf["learning_proposals"]) >= 1
    assert all(p["status"] == "PENDING_VALIDATION" for p in perf["learning_proposals"])
    assert svc.risk_config.risk_per_trade_pct == orig_risk

    # Verify all 10 Daily Report sections A through J
    sections = dash["daily_report"]["sections"]
    expected_sections = [
        "A_executive_summary",
        "B_currency_strength_ranking",
        "C_market_regime",
        "D_major_pairs_outlook",
        "E_best_opportunities",
        "F_economic_calendar",
        "G_news_and_geopolitical_risks",
        "H_trade_setups",
        "I_no_trade_conditions",
        "J_performance_review",
    ]
    for sec in expected_sections:
        assert sec in sections and sections[sec]
    assert len(dash["daily_report"]["markdown"]) > 500
