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
