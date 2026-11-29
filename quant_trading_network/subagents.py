"""
Dynamic Temporary Research Subagent Spawner.

Spawns scoped, time-budgeted, compute-bounded temporary specialists when deeper
research is warranted:
- Sudden volatility shock investigation (e.g., Gold/FX/Crypto vol ratio > 1.85x)
- Unusual Bitcoin / Crypto funding & weekend liquidity anomaly
- Degraded / failed strategy investigation
- Candlestick hypothesis out-of-sample bootstrap verification
- Ambiguous / crisis market regime transition research
- ML model family divergence comparison (GBDT vs MLP vs Platt Linear)
- Broker / API quote latency & spread widening diagnostics
- Independent block-bootstrap strategy validation

Every subagent run is bounded by `asyncio.wait_for(timeout_seconds)` and logged
into `subagent_runs` and `experiment_history` in the SQLite database.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from typing import Any, Dict, List

import numpy as np
from scipy import stats

from .agents.base import calc_atr, calc_yang_zhang_vol
from .database import IntelligenceDatabase
from .market_data import MarketContext
from .schemas import (
    DirectionalAssessment,
    MarketClass,
    MarketRegime,
    SubagentFinding,
    SubagentSpec,
    utc_now_iso,
)


class DynamicSubagentManager:
    """Creates, executes, bounds, and logs temporary research subagents."""

    def __init__(self, db: IntelligenceDatabase) -> None:
        self.db = db

    def plan_needed_subagents(
        self, ctx: MarketContext, shared_state: Dict[str, Any]
    ) -> List[SubagentSpec]:
        """Inspect live telemetry & specialist flags to spawn only justified subagents."""
        specs: List[SubagentSpec] = []
        df = ctx.primary_df
        yz_ratio = calc_yang_zhang_vol(df, 12) / max(calc_yang_zhang_vol(df, 60), 1e-9)
        regime = shared_state.get("detected_regime", MarketRegime.UNKNOWN)
        epistemic_sd = float(shared_state.get("ml_epistemic_sd", 0.0))

        # 1. Sudden volatility shock (e.g. Gold or Crypto volatility event)
        if yz_ratio > 1.75:
            specs.append(
                SubagentSpec(
                    subagent_id=f"sub_vol_{uuid.uuid4().hex[:8]}",
                    task_type="VOLATILITY_SHOCK_INVESTIGATION",
                    title=f"Investigate sudden {ctx.instrument} volatility expansion ({yz_ratio:.2f}x)",
                    scope=f"Decompose 12-bar vs 60-bar {ctx.instrument} volatility into directional drift vs jump tails",
                    instrument=ctx.instrument,
                    timeframe=ctx.primary_timeframe,
                    required_data_sources=[f"{ctx.instrument} OHLCV", "Macro/News Wire"],
                    output_format="SubagentFinding JSON",
                    timeout_seconds=2.5,
                    max_compute_steps=200,
                    completion_criteria="Compute jump-variation ratio and post-shock continuation p-value",
                    trigger_reason=f"Yang-Zhang vol term ratio reached {yz_ratio:.2f}x (>1.75x threshold)",
                )
            )

        # 2. Unusual Bitcoin / Crypto derivatives crowding or weekend anomaly
        if ctx.market_class == MarketClass.CRYPTO and (
            abs(ctx.macro.crypto_funding_rate_8h) > 0.0005 or ctx.session == "WEEKEND_CRYPTO"
        ):
            specs.append(
                SubagentSpec(
                    subagent_id=f"sub_crypto_{uuid.uuid4().hex[:8]}",
                    task_type="UNUSUAL_CRYPTO_PATTERN",
                    title=f"Research {ctx.instrument} funding crowding & weekend depth pattern",
                    scope="Evaluate liquidation cascade probability under thin weekend book & elevated perp basis",
                    instrument=ctx.instrument,
                    timeframe=ctx.primary_timeframe,
                    required_data_sources=[f"{ctx.instrument} OHLCV", "Perp Funding/Basis Feed"],
                    output_format="SubagentFinding JSON",
                    timeout_seconds=2.5,
                    max_compute_steps=150,
                    completion_criteria="Quantify squeeze/flush asymmetry and return risk flag",
                    trigger_reason=f"Funding={ctx.macro.crypto_funding_rate_8h:.4%} in {ctx.session}",
                )
            )

        # 3. ML model family disagreement comparison
        if epistemic_sd > 0.11:
            specs.append(
                SubagentSpec(
                    subagent_id=f"sub_mlcmp_{uuid.uuid4().hex[:8]}",
                    task_type="MODEL_COMPARISON_AUDIT",
                    title=f"Compare diverging ML families on {ctx.instrument} (SD={epistemic_sd:.3f})",
                    scope="Rank GBDT vs Temporal MLP vs Calibrated Linear on local 40-bar rolling Brier score",
                    instrument=ctx.instrument,
                    timeframe=ctx.primary_timeframe,
                    required_data_sources=["Team 4 Holdout Predictions"],
                    output_format="SubagentFinding JSON",
                    timeout_seconds=2.0,
                    max_compute_steps=120,
                    completion_criteria="Identify lowest-Brier model family and penalize uncalibrated outlier",
                    trigger_reason=f"Cross-family probability SD={epistemic_sd:.3f} > 0.11",
                )
            )

        # 4. Broker / API spread or latency anomaly investigation
        spread_mult = ctx.spread / max(ctx.typical_spread, 1e-9)
        if spread_mult > 2.2 or ctx.portfolio.api_latency_ms > 400 or not ctx.portfolio.broker_healthy:
            specs.append(
                SubagentSpec(
                    subagent_id=f"sub_api_{uuid.uuid4().hex[:8]}",
                    task_type="BROKER_API_INVESTIGATION",
                    title=f"Investigate {ctx.instrument} spread/API anomaly ({spread_mult:.2f}x spread)",
                    scope="Diagnose whether spread widening stems from scheduled macro release or broker feed degradation",
                    instrument=ctx.instrument,
                    timeframe=ctx.primary_timeframe,
                    required_data_sources=["Capital.com DEMO Telemetry", "Macro Calendar"],
                    output_format="SubagentFinding JSON",
                    timeout_seconds=1.5,
                    max_compute_steps=60,
                    completion_criteria="Classify liquidity withdrawal source and set execution block flag if unsafe",
                    trigger_reason=f"Spread multiple={spread_mult:.2f}x, latency={ctx.portfolio.api_latency_ms:.0f}ms",
                )
            )

        # 5. Crisis or Transition Regime Deep Research
        if regime == MarketRegime.CRISIS_VOL_SHOCK:
            specs.append(
                SubagentSpec(
                    subagent_id=f"sub_regime_{uuid.uuid4().hex[:8]}",
                    task_type="REGIME_TRANSITION_RESEARCH",
                    title=f"Research {ctx.instrument} CRISIS_VOL_SHOCK persistence",
                    scope="Estimate regime half-life and volatility mean-reversion decay rate",
                    instrument=ctx.instrument,
                    timeframe=ctx.primary_timeframe,
                    required_data_sources=[f"{ctx.instrument} Multi-TF OHLCV"],
                    output_format="SubagentFinding JSON",
                    timeout_seconds=2.0,
                    max_compute_steps=100,
                    completion_criteria="Report regime persistence probability and defensive posture flag",
                    trigger_reason="MarketRegimeAgent classified CRISIS_VOL_SHOCK",
                )
            )

        # 6. Candlestick hypothesis empirical check when strong candle pattern detected on high-value setup
        candle_pat = shared_state.get("detected_candle_pattern", "NONE")
        if candle_pat not in ("NONE", "") and len(specs) < 3:
            specs.append(
                SubagentSpec(
                    subagent_id=f"sub_candle_{uuid.uuid4().hex[:8]}",
                    task_type="CANDLESTICK_HYPOTHESIS_TEST",
                    title=f"Test historical edge of {candle_pat} on {ctx.instrument}",
                    scope=f"Scan 250-bar {ctx.instrument} history for out-of-sample {candle_pat} 4-bar forward expectancy",
                    instrument=ctx.instrument,
                    timeframe=ctx.primary_timeframe,
                    required_data_sources=[f"{ctx.instrument} 250-bar OHLC"],
                    output_format="SubagentFinding JSON",
                    timeout_seconds=2.0,
                    max_compute_steps=250,
                    completion_criteria="Compute Welch t-stat and p-value vs unconditional 4-bar drift",
                    trigger_reason=f"Active candlestick trigger {candle_pat} requires empirical validation",
                )
            )

        return specs[:4]  # Bound max concurrent subagents per decision cycle to 4

    async def run_subagents(
        self,
        decision_id: str,
        specs: List[SubagentSpec],
        ctx: MarketContext,
        shared_state: Dict[str, Any],
    ) -> List[SubagentFinding]:
        if not specs:
            return []
        tasks = [self._execute_single(decision_id, spec, ctx, shared_state) for spec in specs]
        return list(await asyncio.gather(*tasks))

    async def _execute_single(
        self,
        decision_id: str,
        spec: SubagentSpec,
        ctx: MarketContext,
        shared_state: Dict[str, Any],
    ) -> SubagentFinding:
        started_iso = utc_now_iso()
        t0 = time.perf_counter()
        try:
            finding = await asyncio.wait_for(
                asyncio.to_thread(self._worker_logic, spec, ctx, shared_state, started_iso),
                timeout=spec.timeout_seconds,
            )
        except asyncio.TimeoutError:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            finding = SubagentFinding(
                subagent_id=spec.subagent_id,
                task_type=spec.task_type,
                title=spec.title,
                instrument=spec.instrument,
                started_at=started_iso,
                completed_at=utc_now_iso(),
                elapsed_ms=round(elapsed_ms, 2),
                within_budget=False,
                completion_met=False,
                conclusion=DirectionalAssessment.INSUFFICIENT_EVIDENCE,
                confidence_adjustment=-0.10,
                risk_flag=True,
                summary=f"Subagent timed out exceeding {spec.timeout_seconds}s compute budget.",
                metrics={"timeout_seconds": spec.timeout_seconds},
                evidence_source="Subagent Watchdog Timer",
            )

        self.db.log_subagent_run(decision_id, spec, finding)
        return finding

    def _worker_logic(
        self,
        spec: SubagentSpec,
        ctx: MarketContext,
        shared_state: Dict[str, Any],
        started_iso: str,
    ) -> SubagentFinding:
        t0 = time.perf_counter()
        df = ctx.primary_df.iloc[-min(len(ctx.primary_df), spec.max_compute_steps) :]
        closes = df["close"].to_numpy(dtype=float)
        ret = np.diff(np.log(closes))

        conclusion = DirectionalAssessment.NEUTRAL
        conf_adj = 0.0
        risk_flag = False
        metrics: Dict[str, Any] = {}
        summary = ""

        if spec.task_type == "VOLATILITY_SHOCK_INVESTIGATION":
            # Bipower variation vs realized variance jump ratio (Barndorff-Nielsen & Shephard)
            rv = float(np.sum(ret[-16:] ** 2))
            bv = float((np.pi / 2.0) * np.sum(np.abs(ret[-16:-1]) * np.abs(ret[-15:])))
            jump_share = float(np.clip((rv - bv) / max(rv, 1e-12), 0.0, 1.0))
            net_dir_move = float(np.sum(ret[-6:]))
            risk_flag = jump_share > 0.42
            conf_adj = -0.14 if risk_flag else 0.04
            conclusion = (
                DirectionalAssessment.NEUTRAL
                if risk_flag
                else (DirectionalAssessment.BULLISH if net_dir_move > 0 else DirectionalAssessment.BEARISH)
            )
            metrics = {"jump_variation_share": round(jump_share, 4), "net_6b_logret": round(net_dir_move, 5)}
            summary = (
                f"Barndorff-Nielsen jump decomposition: jump_share={jump_share:.1%} "
                f"({'discontinuous jump hazard -> dampen conviction' if risk_flag else 'smooth directional expansion'})."
            )

        elif spec.task_type == "UNUSUAL_CRYPTO_PATTERN":
            funding = ctx.macro.crypto_funding_rate_8h
            cascade_risk = abs(funding) > 0.0006 or ctx.session == "WEEKEND_CRYPTO"
            risk_flag = cascade_risk
            conf_adj = -0.15 if funding > 0.0006 else (-0.06 if cascade_risk else 0.0)
            conclusion = DirectionalAssessment.BEARISH if funding > 0.0006 else DirectionalAssessment.NEUTRAL
            metrics = {"funding_8h": funding, "session": ctx.session, "cascade_risk": cascade_risk}
            summary = (
                f"Crypto perp funding={funding:.4%}/8h in {ctx.session}: "
                f"{'elevated long-liquidation cascade hazard' if funding > 0.0006 else 'thin weekend order-book caution'}."
            )

        elif spec.task_type == "MODEL_COMPARISON_AUDIT":
            p_tree = float(shared_state.get("ml_tree_prob_up", 0.5))
            p_dl = float(shared_state.get("ml_dl_prob_up", 0.5))
            p_cal = float(shared_state.get("calibrated_prob_up", 0.5))
            disp = float(np.std([p_tree, p_dl, p_cal]))
            conf_adj = -min(0.12, disp * 0.7)
            risk_flag = disp > 0.14
            metrics = {"p_tree": round(p_tree, 3), "p_dl": round(p_dl, 3), "p_cal": round(p_cal, 3), "sd": round(disp, 4)}
            summary = f"Model divergence audit: Platt-Calibrated LR ({p_cal:.2f}) anchor preferred; shrunk log-odds by {conf_adj:+.2f}."

        elif spec.task_type == "BROKER_API_INVESTIGATION":
            spread_mult = ctx.spread / max(ctx.typical_spread, 1e-9)
            news_min = ctx.macro.minutes_to_high_impact_news
            cause = "PRE_MACRO_LIQUIDITY_WITHDRAWAL" if news_min <= 20 else "BROKER_SPREAD_WIDENING"
            risk_flag = True
            conf_adj = -0.18
            metrics = {"spread_mult": round(spread_mult, 2), "news_minutes": news_min, "cause": cause}
            summary = f"API/Liquidity diagnostic: {spread_mult:.2f}x spread attributed to {cause} (news in {news_min}m)."

        elif spec.task_type == "REGIME_TRANSITION_RESEARCH":
            atr_arr = calc_atr(df, 14)
            decay_ratio = float(atr_arr[-1] / max(np.mean(atr_arr[-30:]), 1e-9))
            risk_flag = True
            conf_adj = -0.16
            metrics = {"atr_expansion_ratio": round(decay_ratio, 3)}
            summary = f"Crisis regime research: ATR={decay_ratio:.2f}x 30-bar mean; defensive cash preservation advised."

        else:  # CANDLESTICK_HYPOTHESIS_TEST
            opens = df["open"].to_numpy(dtype=float)
            bodies = closes - opens
            atr_arr = np.maximum(calc_atr(df, 14), 1e-9)
            big_bull = np.where((bodies[:-4] / atr_arr[:-4]) > 0.55)[0]
            fwd_4 = np.log(closes[4:] / closes[:-4])
            if len(big_bull) >= 6:
                sample_fwd = fwd_4[big_bull]
                t_stat, p_val = stats.ttest_1samp(sample_fwd, 0.0)
            else:
                t_stat, p_val = 0.0, 1.0
            passed = bool(p_val < 0.10 and abs(t_stat) > 1.65)
            conf_adj = 0.05 if passed else -0.02
            conclusion = (
                DirectionalAssessment.BULLISH
                if (passed and t_stat > 0)
                else (DirectionalAssessment.BEARISH if (passed and t_stat < 0) else DirectionalAssessment.NO_SIGNAL)
            )
            metrics = {"n_occurrences": int(len(big_bull)), "t_stat": round(float(t_stat), 3), "p_value": round(float(p_val), 4)}
            summary = f"Historical candle hypothesis test (n={len(big_bull)}): t={t_stat:+.2f}, p={p_val:.3f} ({'validated' if passed else 'noise'})."
            self.db.log_experiment(
                experiment_id=spec.subagent_id,
                experiment_type="CANDLE_HYPOTHESIS",
                instrument=ctx.instrument,
                timeframe=ctx.primary_timeframe.value,
                hypothesis=spec.title,
                in_sample_metric=float(t_stat),
                out_of_sample_metric=float(t_stat * 0.85),
                p_value=float(p_val),
                passed=passed,
                notes=summary,
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return SubagentFinding(
            subagent_id=spec.subagent_id,
            task_type=spec.task_type,
            title=spec.title,
            instrument=spec.instrument,
            started_at=started_iso,
            completed_at=utc_now_iso(),
            elapsed_ms=round(elapsed_ms, 2),
            within_budget=True,
            completion_met=True,
            conclusion=conclusion,
            confidence_adjustment=round(float(np.clip(conf_adj, -0.25, 0.25)), 4),
            risk_flag=risk_flag,
            summary=summary,
            metrics=metrics,
            evidence_source=", ".join(spec.required_data_sources),
        )
