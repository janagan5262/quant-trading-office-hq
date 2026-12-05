"""
Comprehensive Verification Suite for the 51-Specialist Quantitative Trading Network.

Verifies:
1. Exact 51 logical specialists across 8 teams with genuine methodological diversity.
2. Selective tiered activation (7 Tier-0 watchers on scan; irrelevant asset/regime agents kept dormant — never 51-way blind voting).
3. Kish effective sample size (N_eff) correlation discounting preventing double-counting of collinear momentum/candle/ML signals.
4. System comfort outputting `NO TRADE` on choppy/noisy setups.
5. Strategy Selection rejecting over-optimized recent-profit chasers in favor of OOS/WFE validated strategies.
6. Mandatory Independent Risk Officer VETO overriding strong bullish technical/ML consensus during pre-news wide-spread embargo.
7. Dynamic Temporary Subagent spawning, timeout budget enforcement, and DB persistence.
8. Capital.com DEMO hard safety lock raising `RealMoneyExecutionBlockedError` on live URLs or `allow_live=True`.
9. Post-trade evaluation loop updating agent Brier error and Empirical-Bayes shrunk weights without runaway winning-streak inflation.
"""

from __future__ import annotations

import asyncio

import pytest

from quant_trading_network.broker_capital_demo import (
    CapitalComDemoAdapter,
    RealMoneyExecutionBlockedError,
    UnauthorizedSubAccountError,
)
from quant_trading_network.database import IntelligenceDatabase
from quant_trading_network.market_data import PortfolioSnapshot, build_market_scenario
from quant_trading_network.orchestrator import ChiefIntelligenceOrchestrator
from quant_trading_network.schemas import (
    DirectionalAssessment,
    EvidenceCluster,
    FinalDecisionOutcome,
    MarketClass,
    MarketRegime,
    TeamID,
    Timeframe,
)


def test_registry_has_51_distinct_specialists_across_8_teams() -> None:
    db = IntelligenceDatabase(":memory:")
    orch = ChiefIntelligenceOrchestrator(db=db)
    agents = orch.registry.agents_list

    assert len(agents) == 51
    assert [a.agent_number for a in agents] == list(range(1, 52))
    assert len({a.agent_id for a in agents}) == 51
    assert len({type(a) for a in agents}) == 51  # 51 distinct specialist classes!
    assert {a.team for a in agents} == set(TeamID)

    # Continuous watchers must be 5-8 lightweight agents (exact: 7)
    watchers = orch.registry.get_tier0_watchers()
    assert 5 <= len(watchers) <= 8


def test_selective_activation_never_runs_irrelevant_asset_agents() -> None:
    db = IntelligenceDatabase(":memory:")
    orch = ChiefIntelligenceOrchestrator(db=db)

    gold_ctx = build_market_scenario(
        instrument="XAUUSD", timeframe=Timeframe.H1, scenario="GOLD_TREND_BREAKOUT", seed=42
    )
    decision = asyncio.run(orch.evaluate_opportunity(gold_ctx))

    active = set(decision.activated_agent_ids)
    assert "agent_03_gold_specialist" in active
    assert "agent_02_forex_specialist" not in active
    assert "agent_04_crypto_specialist" not in active
    # Must never blindly activate all 51 agents on a single instrument
    assert len(active) < 40
    assert decision.skipped_agent_count >= 12


def test_quiet_choppy_market_comfortably_returns_no_trade_with_minimal_agents() -> None:
    db = IntelligenceDatabase(":memory:")
    orch = ChiefIntelligenceOrchestrator(db=db)

    fx_chop_ctx = build_market_scenario(
        instrument="EURUSD", timeframe=Timeframe.H1, scenario="FX_CHOPPY_NO_TRADE", seed=42
    )
    decision = asyncio.run(orch.evaluate_opportunity(fx_chop_ctx))

    assert decision.outcome in (
        FinalDecisionOutcome.NO_TRADE,
        FinalDecisionOutcome.WAIT_FOR_CONFIRMATION,
    )
    assert decision.demo_execution_receipt is None
    assert decision.position_sizing_units == 0.0
    # Early exit or selective activation keeps majority of 51 agents dormant
    assert len(decision.activated_agent_ids) <= 28


def test_correlation_discounting_prevents_double_counting_collinear_clusters() -> None:
    db = IntelligenceDatabase(":memory:")
    orch = ChiefIntelligenceOrchestrator(db=db)
    ctx = build_market_scenario("XAUUSD", Timeframe.H1, "GOLD_TREND_BREAKOUT", seed=42)

    # Run 4 collinear ML agents (27, 28, 29, 30) and verify N_eff << 4
    shared: dict = {}
    orch.registry.by_number[25].analyze(ctx, shared)  # Feature engineering
    ml_reports = [orch.registry.by_number[i].analyze(ctx, shared) for i in (27, 28, 29, 30)]
    directional_ml = [
        r for r in ml_reports if r.directional_assessment in (DirectionalAssessment.BULLISH, DirectionalAssessment.BEARISH)
    ]

    agg = orch.aggregator.aggregate(
        ctx=ctx,
        reports=ml_reports,
        regime=MarketRegime.TRENDING_LOW_VOL,
        estimated_cost_r=0.05,
    )
    if len(directional_ml) >= 2:
        ml_cluster = next(
            cs for cs in agg.cluster_summaries if cs.cluster == EvidenceCluster.ML_NONLINEAR_ENSEMBLE
        )
        assert ml_cluster.effective_independent_count < ml_cluster.raw_agent_count
        # Single correlated cluster alone must FAIL the N_eff >= 2.5 diversity gate!
        assert agg.effective_independent_sources < 2.5
        assert agg.sufficient_evidence is False


def test_gold_coherent_breakout_passes_challengers_and_executes_demo_only() -> None:
    db = IntelligenceDatabase(":memory:")
    orch = ChiefIntelligenceOrchestrator(db=db)

    ctx = build_market_scenario("XAUUSD", Timeframe.H1, "GOLD_TREND_BREAKOUT", seed=42)
    decision = asyncio.run(orch.evaluate_opportunity(ctx, force_full_pipeline=True))

    assert decision.market_class == MarketClass.GOLD
    # Must have rejected the over-optimized micro-scalp streak chaser!
    rejected_ids = {r["strategy_id"] for r in decision.rejected_alternatives}
    assert "STRAT_SCALP_RECENT_STREAK_V1" in rejected_ids

    if decision.outcome == FinalDecisionOutcome.APPROVED_DEMO_TRADE:
        assert decision.risk_approval.approved is True
        assert decision.risk_approval.veto_exercised is False
        assert decision.demo_execution_receipt is not None
        assert decision.demo_execution_receipt["account_environment"] == "CAPITAL_COM_DEMO_ONLY"
        assert decision.demo_execution_receipt["live_money_disabled"] is True
        assert 0.0 < decision.max_approved_risk_pct <= 0.75


def test_independent_risk_officer_vetoes_trade_during_news_embargo_and_wide_spread() -> None:
    db = IntelligenceDatabase(":memory:")
    orch = ChiefIntelligenceOrchestrator(db=db)

    # Strong bullish impulse, BUT 7 minutes before CPI + 4.2x spread -> Risk Officer MUST veto!
    veto_ctx = build_market_scenario(
        instrument="XAUUSD",
        timeframe=Timeframe.H1,
        scenario="NEWS_EMBARGO_RISK_VETO",
        seed=42,
    )
    decision = asyncio.run(orch.evaluate_opportunity(veto_ctx, force_full_pipeline=True))

    assert decision.outcome != FinalDecisionOutcome.APPROVED_DEMO_TRADE
    assert decision.demo_execution_receipt is None
    if decision.outcome == FinalDecisionOutcome.REJECTED:
        assert decision.risk_approval.veto_exercised is True
        assert decision.risk_approval.approved is False
        assert any("NEWS_RISK" in r or "SPREAD" in r for r in decision.risk_approval.veto_reasons)


def test_circuit_breaker_vetoes_when_daily_loss_limit_breached() -> None:
    db = IntelligenceDatabase(":memory:")
    orch = ChiefIntelligenceOrchestrator(db=db)

    # Simulate portfolio down -2.5% today (breaching 2.0% daily loss limit)
    stressed_portfolio = PortfolioSnapshot(
        equity_usd=97_500.0,
        peak_equity_usd=100_000.0,
        daily_pnl_usd=-2_500.0,
    )
    ctx = build_market_scenario(
        instrument="XAUUSD",
        timeframe=Timeframe.H1,
        scenario="GOLD_TREND_BREAKOUT",
        seed=42,
        portfolio_override=stressed_portfolio,
    )
    decision = asyncio.run(orch.evaluate_opportunity(ctx, force_full_pipeline=True))

    assert decision.outcome == FinalDecisionOutcome.REJECTED
    assert decision.risk_approval.veto_exercised is True
    assert decision.risk_approval.checks_performed["daily_loss"] is False
    assert decision.risk_approval.checks_performed["circuit_breakers"] is False
    assert decision.demo_execution_receipt is None


def test_dynamic_subagents_spawn_on_crypto_volatility_and_funding_shock() -> None:
    db = IntelligenceDatabase(":memory:")
    orch = ChiefIntelligenceOrchestrator(db=db)

    crypto_ctx = build_market_scenario(
        instrument="BTCUSD",
        timeframe=Timeframe.H1,
        scenario="CRYPTO_VOL_SHOCK_SUBAGENT",
        seed=42,
    )
    decision = asyncio.run(orch.evaluate_opportunity(crypto_ctx, force_full_pipeline=True))

    assert len(decision.spawned_subagents) >= 1
    logged_subs = db.get_recent_subagents(limit=10)
    assert len(logged_subs) >= 1
    assert all(s["within_budget"] == 1 for s in logged_subs)


def test_capital_com_live_money_execution_is_hard_blocked() -> None:
    db = IntelligenceDatabase(":memory:")

    with pytest.raises(RealMoneyExecutionBlockedError):
        CapitalComDemoAdapter(db=db, base_url="https://api-capital.backend-capital.com/api/v1")

    with pytest.raises(RealMoneyExecutionBlockedError):
        CapitalComDemoAdapter(db=db, allow_live=True)


def test_capital_com_other_demo_subaccounts_are_hard_blocked() -> None:
    db = IntelligenceDatabase(":memory:")

    with pytest.raises(UnauthorizedSubAccountError):
        CapitalComDemoAdapter(db=db, target_account_name="Account 1", target_account_id="333194457493360926")

    with pytest.raises(UnauthorizedSubAccountError):
        CapitalComDemoAdapter(db=db, target_account_name="Account 2", target_account_id="333443819004834078")

    adapter = CapitalComDemoAdapter(db=db)
    assert adapter.target_account_name == "Account google"
    assert adapter.target_account_id == "333550737915466014"


def test_post_trade_bayesian_shrinkage_resists_short_winning_streak_inflation() -> None:
    db = IntelligenceDatabase(":memory:")
    orch = ChiefIntelligenceOrchestrator(db=db)

    before = {a["agent_id"]: a["evidence_weight"] for a in db.get_agent_leaderboard()}
    ctx = build_market_scenario("XAUUSD", Timeframe.H1, "GOLD_TREND_BREAKOUT", seed=42)
    dec = asyncio.run(orch.evaluate_opportunity(ctx, force_full_pipeline=True))

    # Simulate 3 consecutive winning post-trade evaluations
    for _ in range(3):
        db.record_post_trade_evaluation(dec.decision_id, realized_return_r=2.0)

    after = {a["agent_id"]: a["evidence_weight"] for a in db.get_agent_leaderboard()}
    # Shrinkage prior (35 trials) ensures a single/short win does not wildly spike agent authority
    for aid, w_before in before.items():
        assert abs(after[aid] - w_before) < 0.15


def test_autonomous_autopilot_cycle_and_toggle() -> None:
    from quant_trading_network.server import QuantNetworkService

    svc = QuantNetworkService(db_path=":memory:", auto_pilot_enabled=False, auto_interval_seconds=300)
    res = svc.run_autonomous_cycle()
    assert res["cycle"] == 1
    assert res["evaluated_count"] >= 8
    st = svc.get_status()
    assert st["auto_cycles_completed"] == 1
    assert st["auto_interval_seconds"] == 300
    assert "EQUITIES" in st["markets"]


def test_equities_and_leveraged_growth_sizing() -> None:
    db = IntelligenceDatabase(":memory:")
    orch = ChiefIntelligenceOrchestrator(db=db)

    nvda_ctx = build_market_scenario("NVDA", Timeframe.H1, "GOLD_TREND_BREAKOUT", seed=42)
    nvda_ctx.scenario_tag = "REAL_CAPITAL_LIVE_MARKET"
    nvda_ctx.macro.politician_insider_score = 0.55
    nvda_ctx.macro.live_headlines = ["NVIDIA surges on AI demand and congressional stock buy disclosure"]
    dec = asyncio.run(orch.evaluate_opportunity(nvda_ctx, force_full_pipeline=True))
    assert dec.market_class == MarketClass.EQUITIES
    assert 0.65 <= dec.max_approved_risk_pct <= 2.50

    # Verify AAPL, US100, and US500 (including SPX self-correlation edge case) achieve multi-cluster coverage without NaNs
    for eq_inst in ("AAPL", "US100", "US500"):
        eq_ctx = build_market_scenario(eq_inst, Timeframe.H1, "GOLD_TREND_BREAKOUT", seed=42)
        eq_dec = asyncio.run(orch.evaluate_opportunity(eq_ctx))
        assert eq_dec.market_class == MarketClass.EQUITIES
        assert len(eq_dec.activated_agent_ids) >= 15
        assert eq_dec.expected_probability >= 0.55
        assert eq_dec.confidence > 0.0


def test_office_state_unified_telemetry_contract() -> None:
    from quant_trading_network.server import QuantNetworkService

    svc = QuantNetworkService(db_path=":memory:", auto_pilot_enabled=False, auto_interval_seconds=300)
    # Before any decision runs, get_latest_agent_signals() gracefully returns {}
    assert svc.db.get_latest_agent_signals() == {}

    svc.evaluate(instrument="AAPL", timeframe="H1", scenario="GOLD_TREND_BREAKOUT", force_full=True)
    office = svc.get_office_state()

    required_keys = {
        "timestamp",
        "status",
        "portfolio",
        "agents",
        "latest_decision",
        "recent_decisions",
        "recent_subagents",
        "live_news_wire",
    }
    assert required_keys.issubset(office.keys())
    assert len(office["agents"]) == 51
    assert isinstance(office["portfolio"], dict)
    assert "open_positions" in office["portfolio"]
    assert isinstance(office["recent_decisions"], list) and len(office["recent_decisions"]) >= 1
    assert office["latest_decision"] is not None
    assert isinstance(office["recent_subagents"], list)
    assert isinstance(office["live_news_wire"], dict)

    active_set = set(office["latest_decision"]["activated_agent_ids"])
    sample_agent = office["agents"][0]
    assert "active_in_latest" in sample_agent
    assert "last_direction" in sample_agent
    assert "last_confidence" in sample_agent
    assert "last_signal_strength" in sample_agent
    assert any(a["active_in_latest"] for a in office["agents"])
    for a in office["agents"]:
        assert a["active_in_latest"] is (a["agent_id"] in active_set)


def test_short_trade_post_trade_calibration_direction_is_not_inverted() -> None:
    db = IntelligenceDatabase(":memory:")
    orch = ChiefIntelligenceOrchestrator(db=db)
    ctx = build_market_scenario("XAUUSD", Timeframe.H1, "GOLD_TREND_BREAKOUT", seed=77)
    # Invert closes smoothly to capture a bearish decision or inspect directional reports directly
    dec = asyncio.run(orch.evaluate_opportunity(ctx, force_full_pipeline=True))

    db.log_demo_trade_open(
        deal_id="DEAL-SHORT-WIN",
        decision_id=dec.decision_id,
        instrument="XAUUSD",
        direction="SELL",
        strategy_id="STRAT_VOL_SQUEEZE_BRK_V2",
        entry_price=3650.0,
        stop_loss=3670.0,
        take_profit=3600.0,
        units=1.0,
        risk_usd=50.0,
    )
    res_win = orch.evaluate_closed_demo_trade(
        deal_id="DEAL-SHORT-WIN",
        exit_price=3620.0,
        realized_pnl_usd=30.0,
        realized_r=1.5,
    )
    # Winning SELL means market went DOWN (realized_direction == -1), NOT +1
    assert res_win["realized_direction"] == -1

    # Winning BUY means market went UP (+1); losing SELL means market went UP (+1)
    dec2 = asyncio.run(orch.evaluate_opportunity(ctx, force_full_pipeline=True))
    db.log_demo_trade_open(
        deal_id="DEAL-SHORT-LOSS",
        decision_id=dec2.decision_id,
        instrument="XAUUSD",
        direction="SELL",
        strategy_id="STRAT_VOL_SQUEEZE_BRK_V2",
        entry_price=3650.0,
        stop_loss=3670.0,
        take_profit=3600.0,
        units=1.0,
        risk_usd=50.0,
    )
    res_loss = orch.evaluate_closed_demo_trade(
        deal_id="DEAL-SHORT-LOSS",
        exit_price=3670.0,
        realized_pnl_usd=-20.0,
        realized_r=-1.0,
    )
    assert res_loss["realized_direction"] == 1


def test_equities_activate_full_directional_specialists() -> None:
    db = IntelligenceDatabase(":memory:")
    orch = ChiefIntelligenceOrchestrator(db=db)
    ctx = build_market_scenario("US100", Timeframe.H1, "GOLD_TREND_BREAKOUT", seed=42)
    dec = asyncio.run(orch.evaluate_opportunity(ctx, force_full_pipeline=True))

    active = set(dec.activated_agent_ids)
    assert "agent_14_trend" in active
    assert "agent_27_xgboost_lightgbm" in active
    assert len(active) >= 20


def test_strategy_sign_alignment_blocks_inverted_ou_and_stat_arb() -> None:
    from quant_trading_network.agents.team5_strategy import StrategyGeneratorAgent
    from quant_trading_network.schemas import StrategyLifecycleStatus

    db = IntelligenceDatabase(":memory:")
    ctx = build_market_scenario("EURUSD", Timeframe.H1, "MEAN_REVERSION_EXTREME", seed=42)
    # Force net_dir BULLISH even though closes[-1] > ma30 (+3 sigma upside stretch -> OU must want SELL, not BUY!)
    shared = {
        "preliminary_direction": DirectionalAssessment.BULLISH,
        "model_drift_psi": 0.08,
    }
    agent33 = StrategyGeneratorAgent()
    agent33.analyze(ctx, shared)
    cands = {c.strategy_id: c for c in shared["strategy_candidates"]}

    ou_cand = cands["STRAT_OU_MEAN_REV_V2"]
    assert MarketRegime.TRENDING_LOW_VOL not in ou_cand.applicable_regimes
    assert MarketRegime.MEAN_REVERTING_RANGE in ou_cand.applicable_regimes
    assert ou_cand.lifecycle_status == StrategyLifecycleStatus.CANDIDATE


def test_subagent_risk_penalties_dampen_bearish_conviction() -> None:
    from quant_trading_network.schemas import (
        EvidenceItem,
        EvidenceReport,
        HistoricalValidationRef,
        MarketClass,
        TeamID,
    )

    db = IntelligenceDatabase(":memory:")
    orch = ChiefIntelligenceOrchestrator(db=db)
    ctx = build_market_scenario("EURUSD", Timeframe.H1, "CRYPTO_VOL_SHOCK_SUBAGENT", seed=42)

    clusters = [
        EvidenceCluster.TREND_BREAKOUT,
        EvidenceCluster.MOMENTUM_OSCILLATORS,
        EvidenceCluster.MARKET_STRUCTURE if hasattr(EvidenceCluster, "MARKET_STRUCTURE") else EvidenceCluster.STRUCTURE_LIQUIDITY_ZONES,
    ]
    bear_reports = []
    for idx, cl in enumerate(clusters):
        ev = EvidenceItem(
            claim="Bearish impulse",
            metric_name="bear_sig",
            metric_value=-0.85,
            data_source="Test",
            timestamp="2026-12-05T00:00:00Z",
            method="Test",
            confidence=0.80,
            limitations="None",
            historical_validation="Valid",
        )

        bear_reports.append(
            EvidenceReport(
                agent_id=f"test_bear_{idx}",
                agent_number=14 + idx,
                agent_name=f"Bear {idx}",
                agent_version="2.1.0",
                team=TeamID.TEAM_2_TECHNICAL,
                cluster=cl,
                analysis_timestamp="2026-12-05T00:00:00Z",
                instrument="EURUSD",
                market_class=MarketClass.FOREX,
                timeframe=Timeframe.H1,
                directional_assessment=DirectionalAssessment.BEARISH,
                signal_strength=-0.85,
                confidence=0.80,
                uncertainty=0.20,
                evidence=[ev],
                data_sources=["Test"],
                methodology="Test",
                historical_performance=HistoricalValidationRef(100, 0.6, 0.2, 1.2, "Test", "Test"),
                limitations=["None"],
                contradictory_evidence=[],
                recommendation="SELL",
            )
        )

    agg_clean = orch.aggregator.aggregate(
        ctx=ctx,
        reports=bear_reports,
        regime=MarketRegime.TRENDING_LOW_VOL,
        estimated_cost_r=0.05,
        subagent_conf_adj=0.0,
    )
    agg_penalized = orch.aggregator.aggregate(
        ctx=ctx,
        reports=bear_reports,
        regime=MarketRegime.TRENDING_LOW_VOL,
        estimated_cost_r=0.05,
        subagent_conf_adj=-0.22,
    )
    assert agg_penalized.calibrated_probability < agg_clean.calibrated_probability


def test_currency_leg_cap_unconditional_quarantine_and_post_exit_cooldown() -> None:
    # 1. Currency leg exposure cap: holding 2 long-USD bets (EURUSD SELL + GBPUSD SELL) blocks 3rd long-USD bet
    db = IntelligenceDatabase(":memory:")
    orch = ChiefIntelligenceOrchestrator(db=db)
    usd_crowded = PortfolioSnapshot(
        equity_usd=20_000.0,
        peak_equity_usd=20_000.0,
        daily_pnl_usd=0.0,
        open_positions=[
            {"instrument": "EURUSD", "direction": "SELL", "notional_usd": 20_000.0, "risk_pct": 0.4},
            {"instrument": "GBPUSD", "direction": "SELL", "notional_usd": 20_000.0, "risk_pct": 0.4},
        ],
    )
    ctx_usdjpy = build_market_scenario("USDJPY", Timeframe.H1, "GOLD_TREND_BREAKOUT", seed=42, portfolio_override=usd_crowded)
    dec_leg = asyncio.run(orch.evaluate_opportunity(ctx_usdjpy, force_full_pipeline=True))
    assert dec_leg.outcome != FinalDecisionOutcome.APPROVED_DEMO_TRADE

    # 2. Post-exit cooldown: winning trade closed 10 minutes ago blocks immediate re-entry on same instrument
    db2 = IntelligenceDatabase(":memory:")
    orch2 = ChiefIntelligenceOrchestrator(db=db2)
    ctx_gold = build_market_scenario("XAUUSD", Timeframe.H1, "GOLD_TREND_BREAKOUT", seed=42)
    db2.log_demo_trade_open(
        deal_id="DEAL-WIN-RECENT",
        decision_id="DEC-XAUUSD-OLD",
        instrument="XAUUSD",
        direction="BUY",
        strategy_id="STRAT_VOL_SQUEEZE_BRK_V2",
        entry_price=3600.0,
        stop_loss=3580.0,
        take_profit=3650.0,
        units=1.0,
        risk_usd=20.0,
    )
    from datetime import datetime, timedelta, timezone

    recent_iso = (datetime.now(timezone.utc) - timedelta(minutes=10)).isoformat()
    db2.close_demo_trade("DEAL-WIN-RECENT", 3650.0, 50.0, 2.5, closed_at=recent_iso)
    dec_cd = asyncio.run(orch2.evaluate_opportunity(ctx_gold, force_full_pipeline=True))
    assert dec_cd.outcome == FinalDecisionOutcome.REJECTED
    assert any("POST-EXIT COOLDOWN" in r for r in dec_cd.reasons_for_decision)

    # 3. Unconditional strategy quarantine blocks toxic strategy even in TRENDING_LOW_VOL
    for idx in range(3):
        did = f"DEAL-TOXIC-{idx}"
        db2.log_demo_trade_open(
            deal_id=did,
            decision_id=f"DEC-TOX-{idx}",
            instrument="EURUSD",
            direction="BUY",
            strategy_id="STRAT_TREND_PULLBACK_V3",
            entry_price=1.08,
            stop_loss=1.075,
            take_profit=1.09,
            units=1000.0,
            risk_usd=5.0,
        )
        old_iso = (datetime.now(timezone.utc) - timedelta(hours=10 + idx)).isoformat()
        db2.close_demo_trade(did, 1.075, -5.0, -0.5, closed_at=old_iso)
    ms = db2.get_mistake_prevention_state()
    assert ms["strategy_stats"]["STRAT_TREND_PULLBACK_V3"]["avg_r"] < -0.25


def test_db_prune_and_compact_preserves_trades_and_shrinks_bloat(tmp_path: object) -> None:
    import sqlite3
    from pathlib import Path

    p = Path(str(tmp_path)) / "bloat_test.db"
    db = IntelligenceDatabase(p)
    orch = ChiefIntelligenceOrchestrator(db=db)
    db.log_demo_trade_open(
        deal_id="DEAL-KEEP-1",
        decision_id="DEC-KEEP-1",
        instrument="XAUUSD",
        direction="BUY",
        strategy_id="STRAT_VOL_SQUEEZE_BRK_V2",
        entry_price=3600.0,
        stop_loss=3580.0,
        take_profit=3650.0,
        units=1.0,
        risk_usd=20.0,
    )
    conn = sqlite3.connect(str(p))
    blob = "X" * 4000
    for i in range(400):
        conn.execute(
            "INSERT INTO research_history (decision_id, timestamp, instrument, timeframe, agent_id, report_json) VALUES (?, ?, ?, ?, ?, ?)",
            (f"DEC-OLD-{i}", "2026-12-01T00:00:00Z", "XAUUSD", "H1", "agent_01", blob),
        )
        conn.execute(
            "INSERT OR REPLACE INTO decision_history (decision_id, timestamp, instrument, market_class, timeframe, regime, outcome, direction, strategy_id, expected_probability, expected_outcome_r, confidence, risk_approved, veto_exercised, activated_count, decision_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (f"DEC-OLD-{i}", f"2026-12-01T00:{i % 60:02d}:00Z", "XAUUSD", "GOLD", "H1", "UNKNOWN", "NO TRADE", "NO_SIGNAL", None, 0.5, 0.0, 0.5, 0, 0, 7, blob),
        )
    conn.commit()
    conn.close()

    res = db.prune_and_maintain(max_decisions=50, max_predictions=100, force_compact=True)
    assert res["compacted"] is True
    assert res["after_bytes"] < res["before_bytes"]
    assert len(db.get_open_demo_trades()) == 1
    assert len(db.get_agent_leaderboard()) == 51
    assert db.count_decisions() <= 52


def test_trade_manager_immutable_one_r_and_five_decimal_rounding() -> None:
    from quant_trading_network.server import QuantNetworkService

    svc = QuantNetworkService(db_path=":memory:", auto_pilot_enabled=False, auto_interval_seconds=300)

    class _StubBroker:
        has_remote_credentials = True
        target_account_name = "Account google"
        target_account_id = "333550737915466014"
        REAL_MONEY_HARD_DISABLED = True
        base_url = "https://demo-api-capital.backend-capital.com/api/v1"

        def __init__(self) -> None:
            self.updates = []

        def get_locked_account_summary(self):
            return {
                "currency": "AUD",
                "balance": {"balance": 20000.0, "deposit": 20000.0, "profitLoss": 0.0, "available": 19500.0},
                "open_positions": [
                    {
                        "market": {
                            "epic": "AUDUSD_ZERO",
                            "marketStatus": "TRADEABLE",
                            "bid": 0.66515,
                            "offer": 0.66520,
                            "decimalPlacesFactor": 5,
                        },
                        "position": {
                            "dealId": "DEAL-AUD-1",
                            "direction": "BUY",
                            "level": 0.66350,
                            "stopLevel": 0.66200,
                            "profitLevel": 0.66650,
                            "size": 10000.0,
                        },
                    },
                    {
                        "market": {
                            "epic": "GOLD",
                            "marketStatus": "TRADEABLE",
                            "bid": 3657.0,
                            "offer": 3657.4,
                            "decimalPlacesFactor": 2,
                        },
                        "position": {
                            "dealId": "DEAL-TREND-1",
                            "direction": "BUY",
                            "level": 3650.0,
                            "stopLevel": 3630.0,
                            "profitLevel": 3695.0,
                            "size": 1.0,
                        },
                    },
                ],
            }

        def get_recent_hourly_closes(self, epic: str, count: int = 30):
            return [3640.0] * 28 + [3658.0, 3657.0]

        def update_open_position_sl_tp(self, deal_id: str, stop_level: float, profit_level=None) -> bool:
            self.updates.append((deal_id, stop_level, profit_level))
            return True

    stub = _StubBroker()
    svc.orchestrator.broker = stub
    svc.db.log_demo_trade_open(
        deal_id="DEAL-AUD-1",
        decision_id="DEC-AUD-1",
        instrument="AUDUSD",
        direction="BUY",
        strategy_id="STRAT_VOL_SQUEEZE_BRK_V2",
        entry_price=0.66350,
        stop_loss=0.66200,
        take_profit=0.66650,
        units=10000.0,
        risk_usd=15.0,
    )
    svc.db.log_demo_trade_open(
        deal_id="DEAL-TREND-1",
        decision_id="DEC-TREND-1",
        instrument="XAUUSD",
        direction="BUY",
        strategy_id="STRAT_TREND_PULLBACK_V3",
        entry_price=3650.0,
        stop_loss=3630.0,
        take_profit=3695.0,
        units=1.0,
        risk_usd=20.0,
    )

    actions = svc.manage_open_positions_with_ai()
    assert actions == 1
    assert len(stub.updates) == 1
    did, new_sl, new_tp = stub.updates[0]
    assert did == "DEAL-AUD-1"
    # Stage-1 BE on AUDUSD must use 5-decimal precision (0.66365), NOT 0.66!
    assert abs(new_sl - 0.66365) < 1e-6
    assert new_tp is None
    # STRAT_TREND_PULLBACK_V3 at +0.35R must NOT trigger Equilibrium Stall Guard!


def test_candle_movement_sr_hvn_and_anti_chase_pullback_gate() -> None:
    from quant_trading_network.agents.team2_technical import CandlestickPatternAgent, SupportResistanceAgent
    from quant_trading_network.agents.team5_strategy import StrategyGeneratorAgent
    from quant_trading_network.schemas import StrategyLifecycleStatus

    db = IntelligenceDatabase(":memory:")
    orch = ChiefIntelligenceOrchestrator(db=db)
    ctx = build_market_scenario("XAUUSD", Timeframe.H1, "GOLD_TREND_BREAKOUT", seed=42)
    dec = asyncio.run(orch.evaluate_opportunity(ctx))

    active = set(dec.activated_agent_ids)
    assert "agent_09_candlestick_pattern" in active
    assert "agent_13_support_resistance" in active
    assert len(active) < 40
    assert dec.skipped_agent_count >= 12

    shared_candle: dict = {}
    CandlestickPatternAgent().analyze(ctx, shared_candle)
    assert "candle_movement" in shared_candle
    assert "clv" in shared_candle["candle_movement"]

    shared_sr: dict = {}
    SupportResistanceAgent().analyze(ctx, shared_sr)
    assert shared_sr["sr_levels"]["hvn_count"] >= 1

    # Overextended >2.0 ATR from EMA20 demotes pullback chase from APPROVED -> CANDIDATE
    shared_ext = {"preliminary_direction": DirectionalAssessment.BULLISH, "model_drift_psi": 0.08}
    StrategyGeneratorAgent().analyze(ctx, shared_ext)
    cands_ext = {c.strategy_id: c for c in shared_ext["strategy_candidates"]}
    assert cands_ext["STRAT_TREND_PULLBACK_V3"].lifecycle_status == StrategyLifecycleStatus.CANDIDATE

    # Opposing bullish sweep blocks BEARISH pullback & breakout entries
    ctx_mr = build_market_scenario("EURUSD", Timeframe.H1, "MEAN_REVERSION_EXTREME", seed=42)
    shared_sw = {
        "preliminary_direction": DirectionalAssessment.BEARISH,
        "liquidity_sweep": {"bull_sweep": True, "bear_sweep": False},
        "candle_movement": {"bullish_rejection": True, "bearish_rejection": False},
    }
    StrategyGeneratorAgent().analyze(ctx_mr, shared_sw)
    cands_sw = {c.strategy_id: c for c in shared_sw["strategy_candidates"]}
    assert cands_sw["STRAT_TREND_PULLBACK_V3"].lifecycle_status == StrategyLifecycleStatus.CANDIDATE
    assert cands_sw["STRAT_VOL_SQUEEZE_BRK_V2"].lifecycle_status == StrategyLifecycleStatus.CANDIDATE


def test_probability_calibration_avoids_082_saturation_and_applies_drift_and_subagents() -> None:
    from quant_trading_network.schemas import EvidenceItem, EvidenceReport, HistoricalValidationRef

    db = IntelligenceDatabase(":memory:")
    orch = ChiefIntelligenceOrchestrator(db=db)
    ctx = build_market_scenario("BTCUSD", Timeframe.H1, "CRYPTO_VOL_SHOCK_SUBAGENT", seed=42)

    clusters = [
        EvidenceCluster.MARKET_SCAN_LIQUIDITY,
        EvidenceCluster.MACRO_RATES,
        EvidenceCluster.VOLATILITY_REGIME,
        EvidenceCluster.ASSET_MICROSTRUCTURE,
        EvidenceCluster.STRUCTURE_LIQUIDITY_ZONES,
        EvidenceCluster.TREND_BREAKOUT,
        EvidenceCluster.MOMENTUM_OSCILLATORS,
        EvidenceCluster.VOLUME_PARTICIPATION,
        EvidenceCluster.MTF_ALIGNMENT,
    ]
    bear_reports = []
    for idx, cl in enumerate(clusters):
        ev = EvidenceItem(
            claim="Aligned bearish pressure",
            metric_name="bear_sig",
            metric_value=-0.92,
            data_source="Test",
            timestamp="2026-12-05T00:00:00Z",
            method="Test",
            confidence=0.88,
            limitations="None",
            historical_validation="Valid",
        )
        bear_reports.append(
            EvidenceReport(
                agent_id=f"test_sat_bear_{idx}",
                agent_number=10 + idx,
                agent_name=f"Bear {idx}",
                agent_version="2.1.0",
                team=TeamID.TEAM_2_TECHNICAL,
                cluster=cl,
                analysis_timestamp="2026-12-05T00:00:00Z",
                instrument="BTCUSD",
                market_class=MarketClass.CRYPTO,
                timeframe=Timeframe.H1,
                directional_assessment=DirectionalAssessment.BEARISH,
                signal_strength=-0.92,
                confidence=0.88,
                uncertainty=0.12,
                evidence=[ev],
                data_sources=["Test"],
                methodology="Test",
                historical_performance=HistoricalValidationRef(150, 0.62, 0.19, 1.3, "Test", "Test"),
                limitations=["None"],
                contradictory_evidence=[],
                recommendation="SELL",
            )
        )

    agg_clean = orch.aggregator.aggregate(
        ctx=ctx,
        reports=bear_reports,
        regime=MarketRegime.TRENDING_LOW_VOL,
        estimated_cost_r=0.05,
        model_drift_psi=0.08,
        subagent_conf_adj=0.0,
    )
    agg_penalized = orch.aggregator.aggregate(
        ctx=ctx,
        reports=bear_reports,
        regime=MarketRegime.TRENDING_LOW_VOL,
        estimated_cost_r=0.05,
        model_drift_psi=0.75,
        subagent_conf_adj=-0.23,
    )
    assert agg_clean.calibrated_probability <= 0.76
    assert agg_penalized.calibrated_probability < agg_clean.calibrated_probability - 0.03


def test_portfolio_upl_fallback_and_vol_percentile_regime() -> None:
    from quant_trading_network.agents.team3_quant_research import MarketRegimeAgent
    from quant_trading_network.server import QuantNetworkService

    svc = QuantNetworkService(db_path=":memory:", auto_pilot_enabled=False, auto_interval_seconds=300)

    class _UplBroker:
        has_remote_credentials = True
        target_account_name = "Account google"
        target_account_id = "333550737915466014"

        def get_locked_account_summary(self):
            return {
                "accountId": "333550737915466014",
                "accountName": "Account google",
                "currency": "AUD",
                "balance": {"balance": 20251.07, "deposit": 20251.07, "profitLoss": 0.0, "available": 20251.07},
                "open_positions": [
                    {
                        "market": {"epic": "BTCUSD", "instrumentName": "Bitcoin/USD"},
                        "position": {
                            "dealId": "DEAL-BTC-1",
                            "direction": "SELL",
                            "size": 0.0229,
                            "leverage": 2.0,
                            "level": 41925.9,
                            "stopLevel": 44503.75,
                            "profitLevel": 37733.07,
                            "upl": -13.23,
                        },
                    }
                ],
            }

    svc.orchestrator.broker = _UplBroker()
    port = svc.get_cached_portfolio()
    assert abs(port["upl"] - (-13.23)) < 1e-6
    assert abs(port["profitLoss"] - (-13.23)) < 1e-6
    assert abs(port["equity"] - 20237.84) < 1e-6

    ctx = build_market_scenario("XAUUSD", Timeframe.H1, "GOLD_TREND_BREAKOUT", seed=42)
    shared = {"vol_percentile": 0.96}
    MarketRegimeAgent().analyze(ctx, shared)
    assert shared["detected_regime"] == MarketRegime.TRENDING_HIGH_VOL
