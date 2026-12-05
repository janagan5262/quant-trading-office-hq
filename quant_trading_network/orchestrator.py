"""
Chief Intelligence Orchestrator — 8-Step Hierarchical Decision Pipeline.

Coordinates the 51 logical specialist agents efficiently:
- Step 1 (Market Scan): Runs ONLY the 7 Tier-0 Continuous Watchers. Quiet/untouchable
  setups exit cleanly as `NO TRADE` without waking the remaining 44 agents!
- Step 2 (Specialist Analysis): Dynamically activates ONLY the 11–18 domain specialists
  relevant to the instrument, market class, and detected regime (+ Tier-2 deep research
  and Dynamic Temporary Subagents when high-value or anomalous conditions arise).
- Step 3 (Evidence Reports): Validates structured provenance contracts and logs reports.
- Step 4 & 5 (Independence & Calibrated Aggregation): Groups correlated clusters using
  effective sample size discounting (N_eff) and deducts live transaction costs.
- Step 6 (Strategy Selection): Evaluates approved strategies across 12 OOS/risk criteria
  and documents why alternatives were rejected.
- Step 7 (Adversarial Review): Runs all 5 Team 8 Independent Challengers.
- Step 8 (Independent Risk Veto & Final Decision): Runs Team 6 Risk & Team 7 Execution
  gates, enforces the Independent Risk Officer's un-overridable veto, executes ONLY on
  Capital.com DEMO when approved, and supports post-trade Bayesian calibration updates.
"""

from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional

from .agents.registry import SpecialistRegistry
from .agents.team6_risk_portfolio import IndependentRiskOfficerAgent
from .agents.team8_challengers import consolidate_challenger_audit
from .aggregation import DeCorrelatedEvidenceAggregator
from .broker_capital_demo import CapitalComDemoAdapter
from .database import IntelligenceDatabase
from .market_data import MarketContext
from .schemas import (
    DirectionalAssessment,
    EvidenceReport,
    FinalDecision,
    FinalDecisionOutcome,
    MarketRegime,
    RiskVetoDecision,
    StrategyCandidate,
    SubagentFinding,
    utc_now_iso,
)
from .subagents import DynamicSubagentManager


def _instrument_factor_legs(instrument: str, direction: str) -> Dict[str, float]:
    """Decompose an instrument + direction into signed currency/asset-class exposure legs."""
    d_upper = str(direction or "").upper()
    sign = 1.0 if d_upper in ("BUY", "BULLISH", "LONG") else (-1.0 if d_upper in ("SELL", "BEARISH", "SHORT") else 0.0)
    if sign == 0.0:
        return {}
    inst = str(instrument or "").upper().removesuffix("_ZERO")
    leg_map: Dict[str, Dict[str, float]] = {
        "EURUSD": {"EUR": 1.0, "USD": -1.0},
        "GBPUSD": {"GBP": 1.0, "USD": -1.0},
        "AUDUSD": {"AUD": 1.0, "USD": -1.0},
        "USDCAD": {"USD": 1.0, "CAD": -1.0},
        "USDJPY": {"USD": 1.0, "JPY": -1.0},
        "EURJPY": {"EUR": 1.0, "JPY": -1.0},
        "GBPJPY": {"GBP": 1.0, "JPY": -1.0},
        "XAUUSD": {"XAU": 1.0, "USD": -1.0},
        "BTCUSD": {"CRYPTO": 1.0, "USD": -0.5},
        "ETHUSD": {"CRYPTO": 1.0, "USD": -0.5},
        "US100": {"EQUITIES": 1.0},
        "US500": {"EQUITIES": 1.0},
        "NVDA": {"EQUITIES": 1.0},
        "TSLA": {"EQUITIES": 1.0},
        "AAPL": {"EQUITIES": 1.0},
    }
    base = leg_map.get(inst, {})
    return {k: round(v * sign, 3) for k, v in base.items()}


class ChiefIntelligenceOrchestrator:
    """Hierarchical coordinator for the 51-specialist quantitative trading network."""

    def __init__(
        self,
        db: Optional[IntelligenceDatabase] = None,
        broker: Optional[CapitalComDemoAdapter] = None,
    ) -> None:
        self.db = db or IntelligenceDatabase(":memory:")
        self.registry = SpecialistRegistry(self.db)
        self.aggregator = DeCorrelatedEvidenceAggregator(self.db)
        self.subagent_mgr = DynamicSubagentManager(self.db)
        self.broker = broker or CapitalComDemoAdapter(self.db)

    async def evaluate_opportunity(
        self,
        ctx: MarketContext,
        force_full_pipeline: bool = False,
    ) -> FinalDecision:
        """Execute the 8-step hierarchical research & decision workflow on `ctx`."""
        decision_id = f"DEC-{ctx.instrument}-{uuid.uuid4().hex[:10].upper()}"
        shared_state: Dict[str, Any] = {}
        all_reports: List[EvidenceReport] = []
        activated_ids: List[str] = []

        # ------------------------------------------------------------------
        # STEP 1 — MARKET SCAN (7 lightweight 24/7 Tier-0 Watchers)
        # ------------------------------------------------------------------
        tier0_watchers = self.registry.get_tier0_watchers()
        for agent in tier0_watchers:
            rep = agent.analyze(ctx, shared_state)
            all_reports.append(rep)
            activated_ids.append(agent.agent_id)

        regime: MarketRegime = shared_state.get("detected_regime", MarketRegime.UNKNOWN)
        scanner_rep = next(r for r in all_reports if r.agent_number == 1)
        opp_score = float(scanner_rep.raw_metrics.get("opportunity_score", 0.0))
        cost_r = float(shared_state.get("estimated_cost_r", 0.08))

        # Check data sufficiency upfront
        if len(ctx.primary_df) < 95:
            return self._finalize_early(
                decision_id=decision_id,
                ctx=ctx,
                outcome=FinalDecisionOutcome.INSUFFICIENT_DATA,
                regime=regime,
                reports=all_reports,
                activated_ids=activated_ids,
                subagents=[],
                reason=f"Primary timeframe {ctx.primary_timeframe.value} has only {len(ctx.primary_df)} bars (<95 required for causal ML & econometric tests).",
            )

        # Efficient early exit during 24/7 continuous monitoring if market has no actionable displacement, stretch, or vol shock!
        vol_rep = next((r for r in all_reports if r.agent_number == 22), None)
        vol_shock = bool(vol_rep and float(vol_rep.raw_metrics.get("vol_term_ratio", 1.0)) > 1.70)
        closes_recent = ctx.primary_df["close"].to_numpy(dtype=float)[-30:]
        z30_abs = abs((closes_recent[-1] - float(closes_recent.mean())) / max(float(closes_recent.std(ddof=1)), 1e-9))
        if (
            not force_full_pipeline
            and not vol_shock
            and (
                regime == MarketRegime.CHOPPY_NOISE
                or (
                    scanner_rep.directional_assessment == DirectionalAssessment.NO_SIGNAL
                    and opp_score < 0.36
                    and z30_abs < 1.80
                )
            )
        ):
            return self._finalize_early(
                decision_id=decision_id,
                ctx=ctx,
                outcome=FinalDecisionOutcome.NO_TRADE,
                regime=regime,
                reports=all_reports,
                activated_ids=activated_ids,
                subagents=[],
                reason=(
                    f"Tier-0 continuous scan filtered low-edge market early "
                    f"(opportunity_score={opp_score:.2f}, z30={z30_abs:.2f}, regime={regime.value}); "
                    f"kept {51 - len(set(activated_ids))} downstream specialists dormant to conserve compute."
                ),
            )

        # ------------------------------------------------------------------
        # STEP 2 & STEP 3 — SELECTIVE SPECIALIST ACTIVATION & EVIDENCE REPORTS
        # ------------------------------------------------------------------
        deep_research = bool(
            opp_score >= 0.92
            or regime == MarketRegime.CRISIS_VOL_SHOCK
            or ctx.macro.geopolitical_stress_index >= 0.65
            or force_full_pipeline
        )
        specialists, _skipped_notes = self.registry.select_directional_specialists(
            ctx=ctx, regime=regime, deep_research=deep_research
        )

        for agent in specialists:
            rep = agent.analyze(ctx, shared_state)
            all_reports.append(rep)
            activated_ids.append(agent.agent_id)
            if agent.agent_number == 9:
                shared_state["detected_candle_pattern"] = rep.raw_metrics.get("pattern", "NONE")
            elif agent.agent_number == 30:
                shared_state["ml_epistemic_sd"] = rep.raw_metrics.get("epistemic_sd", 0.0)

        # Populate preliminary directional bias before dynamic subagents so Scouts inspect true consensus
        dir_num = 0.0
        for rep in all_reports:
            if rep.directional_assessment in (
                DirectionalAssessment.BULLISH,
                DirectionalAssessment.BEARISH,
            ):
                dir_num += rep.signal_strength * rep.confidence
        shared_state["preliminary_direction"] = (
            DirectionalAssessment.BULLISH
            if dir_num > 0.05
            else (DirectionalAssessment.BEARISH if dir_num < -0.05 else DirectionalAssessment.NEUTRAL)
        )

        # Spawn Dynamic Temporary Subagents if anomalies / deep research triggers fired
        sub_specs = self.subagent_mgr.plan_needed_subagents(ctx, shared_state)
        sub_findings: List[SubagentFinding] = await self.subagent_mgr.run_subagents(
            decision_id=decision_id,
            specs=sub_specs,
            ctx=ctx,
            shared_state=shared_state,
        )
        sub_conf_adj = float(sum(f.confidence_adjustment for f in sub_findings))

        # ------------------------------------------------------------------
        # STEP 4 & STEP 5 — CORRELATION GROUPING & EVIDENCE AGGREGATION
        # ------------------------------------------------------------------
        agg = self.aggregator.aggregate(
            ctx=ctx,
            reports=all_reports,
            regime=regime,
            estimated_cost_r=cost_r,
            data_quality_score=float(shared_state.get("data_quality_score", 0.95)),
            model_drift_psi=float(shared_state.get("model_drift_psi", 0.08)),
            subagent_conf_adj=sub_conf_adj,
        )
        shared_state["preliminary_direction"] = agg.net_Assessment
        shared_state["aggregated_direction"] = agg.net_Assessment
        shared_state["calibrated_win_prob"] = agg.calibrated_probability
        shared_state["disagreement_index"] = agg.disagreement_index
        shared_state["effective_independent_sources"] = agg.effective_independent_sources
        shared_state["specialist_reports"] = list(all_reports)

        # If evidence lacks calibrated conviction, stop comfortably with NO TRADE or WAIT FOR CONFIRMATION
        if not agg.sufficient_evidence or agg.net_Assessment not in (
            DirectionalAssessment.BULLISH,
            DirectionalAssessment.BEARISH,
        ):
            near_miss = (
                agg.calibrated_probability >= agg.calibrated_threshold - 0.025
                and agg.effective_independent_sources >= 2.2
                and agg.expected_net_return_r > 0.05
            )
            outcome = (
                FinalDecisionOutcome.WAIT_FOR_CONFIRMATION
                if near_miss
                else FinalDecisionOutcome.NO_TRADE
            )
            return self._finalize_early(
                decision_id=decision_id,
                ctx=ctx,
                outcome=outcome,
                regime=regime,
                reports=all_reports,
                activated_ids=activated_ids,
                subagents=sub_findings,
                agg_override=agg,
                reason=(
                    f"Calibrated evidence insufficient for execution: P(edge)={agg.calibrated_probability:.1%} "
                    f"(threshold={agg.calibrated_threshold:.1%}), net_E={agg.expected_net_return_r:+.2f}R, "
                    f"N_eff={agg.effective_independent_sources:.2f}, disagreement={agg.disagreement_index:.2f}."
                ),
            )

        # ------------------------------------------------------------------
        # STEP 6 — STRATEGY SELECTION (Team 5, informed by live realized ledger)
        # ------------------------------------------------------------------
        mistake_state = self.db.get_mistake_prevention_state(cooldown_minutes=180)
        shared_state["live_strategy_stats"] = mistake_state.get("strategy_stats", {})
        for s_agent in self.registry.get_strategy_agents(deep_research=deep_research):
            rep = s_agent.analyze(ctx, shared_state)
            all_reports.append(rep)
            activated_ids.append(s_agent.agent_id)

        for cand in shared_state.get("strategy_candidates", []):
            self.db.log_strategy_snapshot(cand)

        selected_strategy: Optional[StrategyCandidate] = shared_state.get("selected_strategy")
        rejected_alternatives: List[Dict[str, str]] = shared_state.get("rejected_strategies", [])

        # ------------------------------------------------------------------
        # PRE-TRADE SIZING, EXPOSURE, STRESS & EXECUTION PREP (Teams 6 & 7)
        # ------------------------------------------------------------------
        pre_gate_agents = self.registry.get_pre_trade_risk_and_exec_agents()
        risk_veto: Optional[RiskVetoDecision] = None
        for rg_agent in pre_gate_agents:
            if isinstance(rg_agent, IndependentRiskOfficerAgent):
                risk_veto, rep = rg_agent.evaluate_risk_veto(ctx, shared_state)
                shared_state["risk_veto_decision"] = risk_veto
            else:
                rep = rg_agent.analyze(ctx, shared_state)
            all_reports.append(rep)
            activated_ids.append(rg_agent.agent_id)

        assert risk_veto is not None

        # ------------------------------------------------------------------
        # STEP 7 — ADVERSARIAL REVIEW (Team 8 Challengers: Agents 47–51)
        # ------------------------------------------------------------------
        shared_state["specialist_reports"] = list(all_reports)
        challenger_reports: List[EvidenceReport] = []
        for ch_agent in self.registry.get_challenger_agents():
            rep = ch_agent.analyze(ctx, shared_state)
            challenger_reports.append(rep)
            all_reports.append(rep)
            activated_ids.append(ch_agent.agent_id)

        challenger_summary = consolidate_challenger_audit(challenger_reports, shared_state)

        # ------------------------------------------------------------------
        # STEP 8 — FINAL DECISION ENGINE & MANDATORY RISK VETO
        # ------------------------------------------------------------------
        reasons: List[str] = []
        demo_receipt: Optional[Dict[str, Any]] = None

        # Self-Trained Mistake-Prevention Memory Gate (learns from realized demo_trades losses)
        mistake_state = self.db.get_mistake_prevention_state(cooldown_minutes=180)
        learned_blocks: List[str] = []
        if selected_strategy is not None:
            if len(ctx.portfolio.open_positions) >= 5:
                learned_blocks.append(
                    f"[PORTFOLIO CONCENTRATION CAP] Already holding {len(ctx.portfolio.open_positions)} open positions "
                    f"(strict max = 5 concurrent positions for controlled multi-trade growth)."
                )

            cd_info = mistake_state.get("cooldowns", {}).get(ctx.instrument)
            if cd_info is not None:
                learned_blocks.append(
                    f"[LEARNED WHIPSAW COOLDOWN] {ctx.instrument} stopped out at {cd_info['realized_r']:+.2f}R "
                    f"{cd_info['minutes_ago']:.0f}m ago on {cd_info['strategy_id']}; 180m anti-whipsaw cooldown active."
                )

            exit_cd = mistake_state.get("post_exit_cooldowns", {}).get(ctx.instrument)
            if exit_cd is not None and cd_info is None:
                learned_blocks.append(
                    f"[POST-EXIT COOLDOWN] {ctx.instrument} closed {exit_cd['minutes_ago']:.0f}m ago at "
                    f"{exit_cd['realized_r']:+.2f}R on {exit_cd['strategy_id']}; 60m cooldown prevents immediate re-entry."
                )

            strat_stat = mistake_state.get("strategy_stats", {}).get(selected_strategy.strategy_id)
            if strat_stat is not None and (
                (int(strat_stat["count"]) >= 3 and float(strat_stat["avg_r"]) < -0.25)
                or (int(strat_stat["count"]) >= 2 and float(strat_stat["avg_r"]) <= -0.75)
            ):
                learned_blocks.append(
                    f"[SELF-TRAINED STRATEGY QUARANTINE] {selected_strategy.strategy_id} realized live expectancy "
                    f"is {strat_stat['avg_r']:+.2f}R across {strat_stat['count']} trades (win rate {strat_stat['win_rate']:.0%}); "
                    f"unconditionally quarantined."
                )

            correlated_clusters = (
                {"US100", "US500"},
                {"BTCUSD", "ETHUSD"},
                {"NVDA", "TSLA", "AAPL"},
                {"EURJPY", "GBPJPY"},
                {"AUDUSD", "USDCAD"},
                {"EURUSD", "GBPUSD"},
            )
            open_insts = {str(p.get("instrument", "")) for p in ctx.portfolio.open_positions}
            for cluster in correlated_clusters:
                if ctx.instrument in cluster:
                    overlap = (open_insts & cluster) - {ctx.instrument}
                    if overlap:
                        learned_blocks.append(
                            f"[LEARNED CORRELATION GUARD] Already holding correlated cluster peer {sorted(overlap)[0]}; "
                            f"blocking duplicate cluster risk on {ctx.instrument}."
                        )

            # Directional Currency/Factor Leg Exposure Cap (max net +-2.0 legs across all open + proposed positions)
            leg_net: Dict[str, float] = {}
            for p in ctx.portfolio.open_positions:
                p_legs = _instrument_factor_legs(str(p.get("instrument", "")), str(p.get("direction", "")))
                for lk, lv in p_legs.items():
                    leg_net[lk] = leg_net.get(lk, 0.0) + lv
            prop_legs = _instrument_factor_legs(ctx.instrument, selected_strategy.direction.value)
            for lk, lv in prop_legs.items():
                old_val = leg_net.get(lk, 0.0)
                new_val = old_val + lv
                if abs(new_val) > 2.0 + 1e-9 and abs(new_val) > abs(old_val) + 1e-9:
                    learned_blocks.append(
                        f"[CURRENCY LEG EXPOSURE CAP] Adding {ctx.instrument} ({selected_strategy.direction.value}) "
                        f"would concentrate net {lk} exposure to {new_val:+.1f} legs (max |leg| <= 2.0)."
                    )
                    break

            rolling_6h_pnl = float(mistake_state.get("rolling_6h_pnl_usd", 0.0))
            eff_intraday_pnl = min(rolling_6h_pnl, float(ctx.portfolio.daily_pnl_usd))
            eq_usd = max(float(ctx.portfolio.equity_usd), 50.0)
            if eff_intraday_pnl <= -(eq_usd * 0.015):
                learned_blocks.append(
                    f"[INTRADAY LOSS CIRCUIT BREAKER] Rolling 6h/daily realized PnL ({eff_intraday_pnl:+.2f} USD) "
                    f"exceeded -1.5% session loss cap; pausing new entries to protect capital."
                )

        if selected_strategy is None:
            outcome = FinalDecisionOutcome.NO_TRADE
            reasons.append("No approved strategy passed regime suitability, walk-forward efficiency, and cost gates.")
        elif learned_blocks:
            outcome = FinalDecisionOutcome.REJECTED
            reasons.append("BLOCKED BY SELF-TRAINED MISTAKE-PREVENTION MEMORY GATE.")
            reasons.extend(learned_blocks)
        elif not risk_veto.approved or risk_veto.veto_exercised:
            outcome = FinalDecisionOutcome.REJECTED
            reasons.append("VETOED BY INDEPENDENT RISK OFFICER (mandatory risk authority).")
            reasons.extend(risk_veto.veto_reasons)
        elif challenger_summary.requires_further_research:
            outcome = FinalDecisionOutcome.REQUIRES_FURTHER_RESEARCH
            reasons.append("Adversarial review detected covariate shift / unresolved structural conflict requiring deeper research.")
            reasons.extend(challenger_summary.blocking_reasons)
        elif not challenger_summary.passed_adversarial_gate:
            outcome = FinalDecisionOutcome.REJECTED
            reasons.append("Rejected by Team 8 Independent Challengers during adversarial review.")
            reasons.extend(challenger_summary.blocking_reasons)
        else:
            outcome = FinalDecisionOutcome.APPROVED_DEMO_TRADE
            reasons.append(
                f"Approved across {agg.effective_independent_sources:.2f} independent evidence clusters "
                f"(P={agg.calibrated_probability:.1%} >= {agg.calibrated_threshold:.1%}, net E={agg.expected_net_return_r:+.2f}R)."
            )
            reasons.append(
                f"Strategy {selected_strategy.strategy_id} selected on OOS Sharpe ({selected_strategy.oos_sharpe:.2f}), "
                f"WFE ({selected_strategy.walk_forward_efficiency:.2f}), and stressed historical challenger replay "
                f"({challenger_summary.historical_retest_net_expectancy_r:+.2f}R)."
            )
            reasons.append("Passed all 5 Team 8 Challengers and all 14 Independent Risk Officer statutory checks.")
            demo_receipt = self.broker.submit_demo_order(
                decision_id=decision_id,
                instrument=ctx.instrument,
                strategy=selected_strategy,
                risk_approval=risk_veto,
            )
            if self.broker.has_remote_credentials and demo_receipt is None:
                outcome = FinalDecisionOutcome.REJECTED
                reasons.append("Capital.com DEMO order rejected or unavailable; no phantom trade logged.")

        # Persist research reports, predictions, and final decision audit record
        self.db.log_reports_and_predictions(decision_id, all_reports, regime, ctx.session)

        final_decision = FinalDecision(
            decision_id=decision_id,
            timestamp=utc_now_iso(),
            outcome=outcome,
            instrument=ctx.instrument,
            market_class=ctx.market_class,
            direction=selected_strategy.direction.value if selected_strategy else agg.net_Assessment.value,
            strategy_id=selected_strategy.strategy_id if selected_strategy else None,
            strategy_name=selected_strategy.name if selected_strategy else None,
            timeframe=ctx.primary_timeframe,
            entry_type=selected_strategy.entry_type if selected_strategy else None,
            entry_conditions=selected_strategy.entry_conditions if selected_strategy else [],
            entry_price=selected_strategy.entry_price if selected_strategy else None,
            stop_loss=selected_strategy.stop_loss if selected_strategy else None,
            take_profit=selected_strategy.take_profit if selected_strategy else None,
            risk_reward=selected_strategy.risk_reward if selected_strategy else None,
            expected_probability=agg.calibrated_probability,
            expected_outcome_r=agg.expected_net_return_r,
            max_approved_risk_pct=risk_veto.approved_risk_pct,
            position_sizing_units=risk_veto.approved_position_units,
            position_notional_usd=risk_veto.approved_notional_usd,
            market_regime=regime,
            supporting_evidence=agg.supporting_evidence,
            contradictory_evidence=agg.contradictory_evidence + challenger_summary.blocking_reasons,
            agent_disagreements=agg.disagreements + challenger_summary.warnings,
            confidence=round(
                float(agg.calibrated_probability * (1.0 - 0.35 * agg.disagreement_index)), 4
            ),
            calibration_note=(
                f"Empirical-Bayes shrunk agent weights (prior=35 trials) + Platt/Log-Odds cluster "
                f"aggregation; regime threshold={agg.calibrated_threshold:.3f}."
            ),
            reasons_for_decision=reasons,
            rejected_alternatives=rejected_alternatives,
            risk_approval=risk_veto,
            activated_agent_ids=activated_ids,
            skipped_agent_count=51 - len(set(activated_ids)),
            spawned_subagents=sub_findings,
            demo_execution_receipt=demo_receipt,
        )
        self.db.log_final_decision(final_decision)
        return final_decision

    def evaluate_closed_demo_trade(
        self,
        deal_id: str,
        exit_price: float,
        realized_pnl_usd: float,
        realized_r: float,
        closed_at: Optional[str] = None,
        trade_direction: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Post-trade learning hook: activate Tier-4 post-trade agents & update Bayesian calibration."""
        trade_row = self.db.get_demo_trade_by_deal_id(deal_id)
        resolved_dir = trade_direction or (str(trade_row.get("direction")) if trade_row else None)
        decision_id = self.db.close_demo_trade(
            deal_id, exit_price, realized_pnl_usd, realized_r, closed_at=closed_at
        )
        if decision_id is None:
            return {"status": "not_found", "deal_id": deal_id}
        cal_update = self.db.record_post_trade_evaluation(
            decision_id, realized_r, trade_direction=resolved_dir
        )
        post_trade_agents = [a.agent_id for a in self.registry.get_post_trade_learning_agents()]
        return {
            "status": "evaluated",
            "deal_id": deal_id,
            "decision_id": decision_id,
            "realized_r": realized_r,
            "post_trade_agents_activated": post_trade_agents,
            **cal_update,
        }

    def _finalize_early(
        self,
        decision_id: str,
        ctx: MarketContext,
        outcome: FinalDecisionOutcome,
        regime: MarketRegime,
        reports: List[EvidenceReport],
        activated_ids: List[str],
        subagents: List[SubagentFinding],
        reason: str,
        agg_override: Any = None,
    ) -> FinalDecision:
        self.db.log_reports_and_predictions(decision_id, reports, regime, ctx.session)
        inactive_risk = RiskVetoDecision(
            approved=False,
            veto_exercised=False,
            veto_reasons=["No trade proposed; risk gate not invoked for execution."],
            checks_performed={},
            approved_risk_pct=0.0,
            approved_position_units=0.0,
            approved_notional_usd=0.0,
            max_loss_usd=0.0,
            effective_leverage=0.0,
            portfolio_heat_pct=0.0,
            spread_to_stop_pct=0.0,
            circuit_breaker_active=bool(
                any(r.raw_metrics.get("breaker_tripped") for r in reports)
            ),
        )
        decision = FinalDecision(
            decision_id=decision_id,
            timestamp=utc_now_iso(),
            outcome=outcome,
            instrument=ctx.instrument,
            market_class=ctx.market_class,
            direction=agg_override.net_Assessment.value if agg_override else DirectionalAssessment.NO_SIGNAL.value,
            strategy_id=None,
            strategy_name=None,
            timeframe=ctx.primary_timeframe,
            entry_type=None,
            entry_conditions=[],
            entry_price=None,
            stop_loss=None,
            take_profit=None,
            risk_reward=None,
            expected_probability=agg_override.calibrated_probability if agg_override else 0.50,
            expected_outcome_r=agg_override.expected_net_return_r if agg_override else 0.0,
            max_approved_risk_pct=0.0,
            position_sizing_units=0.0,
            position_notional_usd=0.0,
            market_regime=regime,
            supporting_evidence=agg_override.supporting_evidence if agg_override else [],
            contradictory_evidence=(
                agg_override.contradictory_evidence
                if agg_override
                else [c for r in reports for c in r.contradictory_evidence]
            ),
            agent_disagreements=agg_override.disagreements if agg_override else [],
            confidence=agg_override.calibrated_probability if agg_override else 0.50,
            calibration_note="Early conservative non-execution exit; zero capital at risk.",
            reasons_for_decision=[reason],
            rejected_alternatives=[],
            risk_approval=inactive_risk,
            activated_agent_ids=activated_ids,
            skipped_agent_count=51 - len(set(activated_ids)),
            spawned_subagents=subagents,
            demo_execution_receipt=None,
        )
        self.db.log_final_decision(decision)
        return decision
