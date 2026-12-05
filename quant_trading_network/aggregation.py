"""
Step 4 & Step 5 — Independence, Correlation Grouping, and Calibrated Evidence Aggregation.

Prevents collinear agent double-counting:
- Multiple agents sharing an `EvidenceCluster` (e.g., Momentum Agent + TSMOM Momentum Research,
  or Candlestick Pattern + Candle Sequence, or LightGBM + MLP + CalibratedLR + Ensemble)
  have their combined weight discounted by Kish's Effective Independent Sample Size:
      N_eff(C) = k / (1 + (k - 1) * rho_bar_C)
  where `rho_bar_C` blends structural domain priors with empirical pairwise correlations
  from `IntelligenceDatabase.get_empirical_signal_correlation`.
- Computes calibrated directional probability via shrunk log-odds, deducts live spread &
  slippage cost in R, penalizes specialist disagreement entropy, and defaults cleanly to
  `NO TRADE` whenever calibrated probability or net expected return falls short.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, List

import numpy as np

from .database import IntelligenceDatabase
from .market_data import MarketContext
from .schemas import (
    AggregationResult,
    ClusterSummary,
    DirectionalAssessment,
    EvidenceCluster,
    EvidenceReport,
    MarketRegime,
)


# Structural intra-cluster correlation priors (before empirical history overrides/blends)
STRUCTURAL_CLUSTER_CORR: Dict[EvidenceCluster, float] = {
    EvidenceCluster.CANDLE_ANATOMY: 0.72,
    EvidenceCluster.MOMENTUM_OSCILLATORS: 0.76,
    EvidenceCluster.TREND_BREAKOUT: 0.68,
    EvidenceCluster.ML_NONLINEAR_ENSEMBLE: 0.78,
    EvidenceCluster.STRUCTURE_LIQUIDITY_ZONES: 0.52,
    EvidenceCluster.STATISTICAL_MEAN_REVERSION: 0.58,
    EvidenceCluster.NEWS_GEOPOLITICAL: 0.48,
    EvidenceCluster.CROSS_ASSET_LINKS: 0.55,
    EvidenceCluster.VOLATILITY_REGIME: 0.60,
    EvidenceCluster.ASSET_MICROSTRUCTURE: 0.35,
    EvidenceCluster.MACRO_RATES: 0.35,
    EvidenceCluster.VOLUME_PARTICIPATION: 0.35,
    EvidenceCluster.MTF_ALIGNMENT: 0.40,
    EvidenceCluster.MARKET_SCAN_LIQUIDITY: 0.45,
    EvidenceCluster.SEASONALITY_CALENDAR: 0.25,
}

# Regime-calibrated minimum probability thresholds (validated on OOS experiments)
REGIME_CALIBRATED_THRESHOLDS: Dict[MarketRegime, float] = {
    MarketRegime.TRENDING_LOW_VOL: 0.565,
    MarketRegime.TRENDING_HIGH_VOL: 0.585,
    MarketRegime.MEAN_REVERTING_RANGE: 0.575,
    MarketRegime.CHOPPY_NOISE: 0.660,  # Almost impossible to clear intentionally in chop!
    MarketRegime.CRISIS_VOL_SHOCK: 0.700,
    MarketRegime.UNKNOWN: 0.600,
}


class DeCorrelatedEvidenceAggregator:
    """Synthesizes independent cluster log-odds without majority-vote fallacies."""

    def __init__(self, db: IntelligenceDatabase) -> None:
        self.db = db

    def aggregate(
        self,
        ctx: MarketContext,
        reports: List[EvidenceReport],
        regime: MarketRegime,
        estimated_cost_r: float,
        data_quality_score: float = 0.95,
        model_drift_psi: float = 0.08,
        subagent_conf_adj: float = 0.0,
    ) -> AggregationResult:
        by_cluster: Dict[EvidenceCluster, List[EvidenceReport]] = defaultdict(list)
        supporting: List[str] = []
        contradictory: List[str] = []

        # Exclude governance/execution/challenger non-signal clusters from directional vote
        excluded_clusters = {
            EvidenceCluster.MODEL_GOVERNANCE_DRIFT,
            EvidenceCluster.STRATEGY_EVALUATION,
            EvidenceCluster.RISK_GOVERNANCE,
            EvidenceCluster.EXECUTION_COSTS,
            EvidenceCluster.ADVERSARIAL_CHALLENGE,
        }

        raw_weighted_num = 0.0
        raw_weighted_den = 0.0
        uncertainties: List[float] = []

        for r in reports:
            for c_item in r.contradictory_evidence:
                contradictory.append(f"[{r.agent_name}] {c_item}")
            if r.cluster in excluded_clusters:
                continue
            if r.directional_assessment in (
                DirectionalAssessment.BULLISH,
                DirectionalAssessment.BEARISH,
            ):
                by_cluster[r.cluster].append(r)
                uncertainties.append(r.uncertainty)
                prof = self.db.get_agent_weight_profile(
                    r.agent_id,
                    ctx.instrument,
                    ctx.primary_timeframe.value,
                    regime.value,
                    ctx.session,
                )
                w = prof["evidence_weight"] * r.confidence
                raw_weighted_num += w * r.signal_strength
                raw_weighted_den += w

        raw_signal = raw_weighted_num / max(raw_weighted_den, 1e-9)

        cluster_summaries: List[ClusterSummary] = []
        total_eff_sources = 0.0
        log_odds_sum = 0.0
        bull_mass = 0.0
        bear_mass = 0.0

        for cluster, c_reports in by_cluster.items():
            k = len(c_reports)
            prior_rho = STRUCTURAL_CLUSTER_CORR.get(cluster, 0.50)

            # Blend structural prior with empirical prediction correlation when available
            emp_corrs: List[float] = []
            if k >= 2:
                for i in range(k):
                    for j in range(i + 1, k):
                        emp = self.db.get_empirical_signal_correlation(
                            c_reports[i].agent_id, c_reports[j].agent_id
                        )
                        if emp is not None:
                            emp_corrs.append(emp)
            avg_rho = 0.5 * prior_rho + 0.5 * float(np.mean(emp_corrs)) if emp_corrs else prior_rho
            avg_rho = float(np.clip(avg_rho, 0.05, 0.95))

            # Kish's effective independent sample size formula
            n_eff = float(k / (1.0 + (k - 1) * avg_rho)) if k > 1 else 1.0

            # Weighted average within cluster
            w_sigs = []
            w_confs = []
            weights = []
            for r in c_reports:
                prof = self.db.get_agent_weight_profile(
                    r.agent_id,
                    ctx.instrument,
                    ctx.primary_timeframe.value,
                    regime.value,
                    ctx.session,
                )
                w = prof["evidence_weight"]
                if cluster == EvidenceCluster.ML_NONLINEAR_ENSEMBLE and model_drift_psi > 0.22:
                    w *= max(0.35, 1.0 - 1.5 * (model_drift_psi - 0.22))
                weights.append(w)
                w_sigs.append(w * r.signal_strength)
                w_confs.append(w * r.confidence)

            w_sum = max(sum(weights), 1e-9)
            c_sig = float(sum(w_sigs) / w_sum)
            c_conf = float(sum(w_confs) / w_sum)
            dom_dir = (
                DirectionalAssessment.BULLISH
                if c_sig > 0.05
                else (DirectionalAssessment.BEARISH if c_sig < -0.05 else DirectionalAssessment.NEUTRAL)
            )

            # Independent cluster contribution scales sub-linearly with sqrt(N_eff), NOT linearly with k!
            cluster_info_weight = math.sqrt(n_eff) * c_conf * data_quality_score
            log_odds_sum += cluster_info_weight * c_sig * 0.46
            total_eff_sources += n_eff

            if c_sig > 0:
                bull_mass += cluster_info_weight * abs(c_sig)
                supporting.append(
                    f"{cluster.value} ({k} agents -> N_eff={n_eff:.2f}): BULLISH ({c_sig:+.2f}, conf={c_conf:.2f})"
                )
            elif c_sig < 0:
                bear_mass += cluster_info_weight * abs(c_sig)
                supporting.append(
                    f"{cluster.value} ({k} agents -> N_eff={n_eff:.2f}): BEARISH ({c_sig:+.2f}, conf={c_conf:.2f})"
                )

            cluster_summaries.append(
                ClusterSummary(
                    cluster=cluster,
                    member_agents=[r.agent_id for r in c_reports],
                    raw_agent_count=k,
                    avg_within_correlation=round(avg_rho, 3),
                    effective_independent_count=round(n_eff, 3),
                    cluster_signal=round(c_sig, 4),
                    cluster_confidence=round(c_conf, 4),
                    dominant_direction=dom_dir,
                )
            )

        # Disagreement index: 0 when unanimous across clusters, 1.0 when 50/50 split conflict
        total_mass = bull_mass + bear_mass
        if total_mass > 1e-9:
            minority_share = min(bull_mass, bear_mass) / total_mass
            disagreement_index = float(np.clip(2.0 * minority_share, 0.0, 1.0))
        else:
            disagreement_index = 0.0

        # Concave saturation prevents linear log-odds overflow, then apply disagreement, drift & subagent risk penalties
        if abs(log_odds_sum) > 1e-9:
            compressed_lo = math.copysign(1.25 * math.tanh(abs(log_odds_sum) / 1.85), log_odds_sum)
        else:
            compressed_lo = 0.0
        base_lo = compressed_lo * (1.0 - 0.55 * disagreement_index)
        drift_penalty = min(0.22, max(0.0, (model_drift_psi - 0.30) * 0.34))
        if abs(base_lo) > 1e-9:
            sign_lo = 1.0 if base_lo > 0 else -1.0
            shrunk_log_odds = sign_lo * max(0.0, abs(base_lo) - drift_penalty + subagent_conf_adj)
        else:
            shrunk_log_odds = 0.0
        decorrelated_signal = float(np.tanh(shrunk_log_odds))

        # Calibrated directional win probability (for the dominant direction)
        p_dominant = float(1.0 / (1.0 + math.exp(-abs(shrunk_log_odds) * 1.18)))
        p_dominant = float(np.clip(p_dominant, 0.50, 0.76))

        # Disagreement descriptions across clusters
        disagreements: List[str] = []
        bull_clusters = [c.cluster.value for c in cluster_summaries if c.cluster_signal > 0.12]
        bear_clusters = [c.cluster.value for c in cluster_summaries if c.cluster_signal < -0.12]
        if bull_clusters and bear_clusters:
            disagreements.append(
                f"Inter-cluster conflict (disagreement={disagreement_index:.2f}): Bullish {bull_clusters} vs Bearish {bear_clusters}."
            )

        threshold = REGIME_CALIBRATED_THRESHOLDS.get(regime, 0.58)
        # Expected gross return in R assuming realistic conservative payoff geometry
        expected_gross_r = p_dominant * 1.80 - (1.0 - p_dominant) * 1.0
        expected_net_r = expected_gross_r - estimated_cost_r
        model_uncertainty = float(np.mean(uncertainties)) if uncertainties else 0.55

        sufficient = (
            total_eff_sources >= 2.5
            and p_dominant >= threshold
            and expected_net_r >= 0.14
            and disagreement_index <= 0.58
            and data_quality_score >= 0.70
        )

        if not sufficient or abs(decorrelated_signal) < 0.15:
            net_dir = (
                DirectionalAssessment.INSUFFICIENT_EVIDENCE
                if total_eff_sources < 1.5
                else DirectionalAssessment.NO_SIGNAL
            )
            if abs(decorrelated_signal) >= 0.15 and bull_mass != bear_mass:
                # Preserve directional lean in raw metrics while marking insufficient for trade
                net_dir = DirectionalAssessment.BULLISH if shrunk_log_odds > 0 else DirectionalAssessment.BEARISH
        else:
            net_dir = DirectionalAssessment.BULLISH if shrunk_log_odds > 0 else DirectionalAssessment.BEARISH

        return AggregationResult(
            net_Assessment=net_dir,
            calibrated_probability=round(p_dominant, 4),
            calibrated_threshold=round(threshold, 4),
            raw_weighted_signal=round(raw_signal, 4),
            decorrelated_signal=round(decorrelated_signal, 4),
            effective_independent_sources=round(total_eff_sources, 3),
            total_reporting_agents=len(reports),
            disagreement_index=round(disagreement_index, 4),
            expected_gross_return_r=round(expected_gross_r, 4),
            expected_cost_r=round(estimated_cost_r, 4),
            expected_net_return_r=round(expected_net_r, 4),
            model_uncertainty=round(model_uncertainty, 4),
            data_quality_score=round(data_quality_score, 4),
            sufficient_evidence=sufficient,
            cluster_summaries=cluster_summaries,
            supporting_evidence=supporting,
            contradictory_evidence=contradictory,
            disagreements=disagreements,
        )
