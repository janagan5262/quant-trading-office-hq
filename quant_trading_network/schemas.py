"""Core domain schemas, enums, and strict evidence contracts for the 51-agent network."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class MarketClass(str, Enum):
    FOREX = "FOREX"
    GOLD = "GOLD"
    CRYPTO = "CRYPTO"
    EQUITIES = "EQUITIES"


class Timeframe(str, Enum):
    M5 = "M5"
    M15 = "M15"
    H1 = "H1"
    H4 = "H4"
    D1 = "D1"


class TeamID(str, Enum):
    TEAM_1_MARKET_INTEL = "TEAM_1_MARKET_INTELLIGENCE"
    TEAM_2_TECHNICAL = "TEAM_2_TECHNICAL_PRICE_ACTION"
    TEAM_3_QUANT_RESEARCH = "TEAM_3_QUANTITATIVE_RESEARCH"
    TEAM_4_AI_PREDICTION = "TEAM_4_AI_AND_PREDICTION"
    TEAM_5_STRATEGY = "TEAM_5_STRATEGY_DEVELOPMENT"
    TEAM_6_RISK_PORTFOLIO = "TEAM_6_RISK_AND_PORTFOLIO"
    TEAM_7_EXECUTION = "TEAM_7_EXECUTION"
    TEAM_8_CHALLENGERS = "TEAM_8_INDEPENDENT_CHALLENGERS"


class ActivationTier(str, Enum):
    TIER_0_CONTINUOUS_MONITOR = "TIER_0_CONTINUOUS_MONITOR"
    TIER_1_OPPORTUNITY_SPECIALIST = "TIER_1_OPPORTUNITY_SPECIALIST"
    TIER_2_DEEP_RESEARCH = "TIER_2_DEEP_RESEARCH"
    TIER_3_PRE_TRADE_GATE = "TIER_3_PRE_TRADE_GATE"
    TIER_4_POST_TRADE_LEARNING = "TIER_4_POST_TRADE_LEARNING"


class EvidenceCluster(str, Enum):
    """Correlation clusters used to prevent double-counting collinear signals."""

    MARKET_SCAN_LIQUIDITY = "CLUSTER_MARKET_SCAN_LIQUIDITY"
    ASSET_MICROSTRUCTURE = "CLUSTER_ASSET_MICROSTRUCTURE"
    MACRO_RATES = "CLUSTER_MACRO_RATES"
    NEWS_GEOPOLITICAL = "CLUSTER_NEWS_GEOPOLITICAL"
    CROSS_ASSET_LINKS = "CLUSTER_CROSS_ASSET_LINKS"
    CANDLE_ANATOMY = "CLUSTER_CANDLE_ANATOMY"
    STRUCTURE_LIQUIDITY_ZONES = "CLUSTER_STRUCTURE_LIQUIDITY_ZONES"
    TREND_BREAKOUT = "CLUSTER_TREND_BREAKOUT"
    MOMENTUM_OSCILLATORS = "CLUSTER_MOMENTUM_OSCILLATORS"
    VOLUME_PARTICIPATION = "CLUSTER_VOLUME_PARTICIPATION"
    MTF_ALIGNMENT = "CLUSTER_MTF_ALIGNMENT"
    STATISTICAL_MEAN_REVERSION = "CLUSTER_STATISTICAL_MEAN_REVERSION"
    VOLATILITY_REGIME = "CLUSTER_VOLATILITY_REGIME"
    SEASONALITY_CALENDAR = "CLUSTER_SEASONALITY_CALENDAR"
    ML_NONLINEAR_ENSEMBLE = "CLUSTER_ML_NONLINEAR_ENSEMBLE"
    MODEL_GOVERNANCE_DRIFT = "CLUSTER_MODEL_GOVERNANCE_DRIFT"
    STRATEGY_EVALUATION = "CLUSTER_STRATEGY_EVALUATION"
    RISK_GOVERNANCE = "CLUSTER_RISK_GOVERNANCE"
    EXECUTION_COSTS = "CLUSTER_EXECUTION_COSTS"
    ADVERSARIAL_CHALLENGE = "CLUSTER_ADVERSARIAL_CHALLENGE"


class DirectionalAssessment(str, Enum):
    BULLISH = "BULLISH"
    BEARISH = "BEARISH"
    NEUTRAL = "NEUTRAL"
    NO_SIGNAL = "NO_SIGNAL"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


class MarketRegime(str, Enum):
    TRENDING_LOW_VOL = "TRENDING_LOW_VOL"
    TRENDING_HIGH_VOL = "TRENDING_HIGH_VOL"
    MEAN_REVERTING_RANGE = "MEAN_REVERTING_RANGE"
    CHOPPY_NOISE = "CHOPPY_NOISE"
    CRISIS_VOL_SHOCK = "CRISIS_VOL_SHOCK"
    UNKNOWN = "UNKNOWN"


class FinalDecisionOutcome(str, Enum):
    APPROVED_DEMO_TRADE = "APPROVED DEMO TRADE"
    REJECTED = "REJECTED"
    NO_TRADE = "NO TRADE"
    WAIT_FOR_CONFIRMATION = "WAIT FOR CONFIRMATION"
    INSUFFICIENT_DATA = "INSUFFICIENT DATA"
    REQUIRES_FURTHER_RESEARCH = "REQUIRES FURTHER RESEARCH"


class StrategyLifecycleStatus(str, Enum):
    CANDIDATE = "CANDIDATE"
    APPROVED = "APPROVED"
    DEGRADED = "DEGRADED"
    QUARANTINED = "QUARANTINED"
    RETIRED = "RETIRED"


@dataclass
class HistoricalValidationRef:
    """Mandatory historical validation metadata attached to every conclusion."""

    sample_size: int
    win_rate_or_hit_rate: float
    brier_score: float
    out_of_sample_sharpe: float
    validation_window: str
    methodology_note: str


@dataclass
class EvidenceItem:
    """Single verifiable claim with mandatory provenance."""

    claim: str
    metric_name: str
    metric_value: float
    data_source: str
    timestamp: str
    method: str
    confidence: float
    limitations: str
    historical_validation: str


@dataclass
class EvidenceReport:
    """Structured report produced by each activated specialist agent (Step 3)."""

    agent_id: str
    agent_number: int
    agent_name: str
    agent_version: str
    team: TeamID
    cluster: EvidenceCluster
    analysis_timestamp: str
    instrument: str
    market_class: MarketClass
    timeframe: Timeframe
    directional_assessment: DirectionalAssessment
    signal_strength: float  # [-1.0, +1.0]; 0.0 when NO_SIGNAL / NEUTRAL / INSUFFICIENT_EVIDENCE
    confidence: float  # [0.0, 1.0] calibrated epistemic/statistical confidence
    uncertainty: float  # [0.0, 1.0] predictive/estimation uncertainty
    evidence: List[EvidenceItem]
    data_sources: List[str]
    methodology: str
    historical_performance: HistoricalValidationRef
    limitations: List[str]
    contradictory_evidence: List[str]
    recommendation: str
    raw_metrics: Dict[str, Any] = field(default_factory=dict)
    challenged_agents: List[str] = field(default_factory=list)

    def validate_contract(self) -> List[str]:
        """Verify that no unsupported conclusions or out-of-range confidence exist."""
        errors: List[str] = []
        if not self.agent_id or not self.analysis_timestamp:
            errors.append("Missing agent_id or analysis_timestamp.")
        if not (0.0 <= self.confidence <= 1.0):
            errors.append(f"Invalid confidence {self.confidence} outside [0, 1].")
        if not (0.0 <= self.uncertainty <= 1.0):
            errors.append(f"Invalid uncertainty {self.uncertainty} outside [0, 1].")
        if not (-1.0 <= self.signal_strength <= 1.0):
            errors.append(f"Invalid signal_strength {self.signal_strength} outside [-1, 1].")
        if self.directional_assessment in (
            DirectionalAssessment.BULLISH,
            DirectionalAssessment.BEARISH,
        ):
            if not self.evidence:
                errors.append("Directional assessment lacks supporting EvidenceItem entries.")
            if not self.data_sources:
                errors.append("Directional assessment lacks data_sources.")
            if not self.methodology.strip():
                errors.append("Missing methodology description.")
            if not self.limitations:
                errors.append("Directional assessment must explicitly state limitations.")
        return errors

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["team"] = self.team.value
        data["cluster"] = self.cluster.value
        data["market_class"] = self.market_class.value
        data["timeframe"] = self.timeframe.value
        data["directional_assessment"] = self.directional_assessment.value
        return data


@dataclass
class StrategyCandidate:
    """Candidate strategy evaluated by Team 5 (Strategy Development)."""

    strategy_id: str
    name: str
    family: str  # TREND_PULLBACK, LIQUIDITY_SWEEP_REVERSAL, VOL_SQUEEZE_BREAKOUT, OU_MEAN_REVERSION
    direction: DirectionalAssessment
    applicable_regimes: List[MarketRegime]
    applicable_markets: List[MarketClass]
    entry_type: str  # MARKET, LIMIT, STOP
    entry_price: float
    entry_conditions: List[str]
    stop_loss: float
    take_profit: float
    risk_reward: float
    historical_expectancy_r: float
    oos_sharpe: float
    walk_forward_efficiency: float
    paper_trading_expectancy_r: float
    max_drawdown_pct: float
    profit_factor: float
    sortino: float
    robustness_score: float  # [0, 1] parameter plateau stability
    estimated_cost_r: float
    model_drift_psi: float
    sample_trades: int
    lifecycle_status: StrategyLifecycleStatus = StrategyLifecycleStatus.APPROVED
    composite_selection_score: float = 0.0
    rejection_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["direction"] = self.direction.value
        d["applicable_regimes"] = [r.value for r in self.applicable_regimes]
        d["applicable_markets"] = [m.value for m in self.applicable_markets]
        d["lifecycle_status"] = self.lifecycle_status.value
        return d


@dataclass
class ClusterSummary:
    """De-correlated evidence group summary (Step 4)."""

    cluster: EvidenceCluster
    member_agents: List[str]
    raw_agent_count: int
    avg_within_correlation: float
    effective_independent_count: float
    cluster_signal: float  # [-1, +1]
    cluster_confidence: float
    dominant_direction: DirectionalAssessment


@dataclass
class AggregationResult:
    """Calibrated multi-cluster evidence synthesis (Step 5)."""

    net_Assessment: DirectionalAssessment
    calibrated_probability: float  # P(directional edge > costs) in [0, 1]
    calibrated_threshold: float  # Required threshold for trade consideration
    raw_weighted_signal: float
    decorrelated_signal: float
    effective_independent_sources: float
    total_reporting_agents: int
    disagreement_index: float  # [0, 1] normalized entropy / conflict score
    expected_gross_return_r: float
    expected_cost_r: float
    expected_net_return_r: float
    model_uncertainty: float
    data_quality_score: float
    sufficient_evidence: bool
    cluster_summaries: List[ClusterSummary]
    supporting_evidence: List[str]
    contradictory_evidence: List[str]
    disagreements: List[str]

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["net_Assessment"] = self.net_Assessment.value
        d["cluster_summaries"] = [
            {
                **asdict(cs),
                "cluster": cs.cluster.value,
                "dominant_direction": cs.dominant_direction.value,
            }
            for cs in self.cluster_summaries
        ]
        return d


@dataclass
class ChallengerAuditSummary:
    """Consolidated adversarial review from Team 8 (Agents 47–51)."""

    passed_adversarial_gate: bool
    requires_further_research: bool
    bear_case_severity: float  # [0, 1]
    overfitting_risk_score: float  # [0, 1]
    historical_retest_passed: bool
    historical_retest_net_expectancy_r: float
    stress_downside_tail_r: float
    provenance_audit_passed: bool
    blocking_reasons: List[str]
    warnings: List[str]
    challenger_reports: List[EvidenceReport] = field(default_factory=list)


@dataclass
class RiskVetoDecision:
    """Mandatory decision from the Independent Risk Officer (Agent 38)."""

    approved: bool
    veto_exercised: bool
    veto_reasons: List[str]
    checks_performed: Dict[str, bool]
    approved_risk_pct: float
    approved_position_units: float
    approved_notional_usd: float
    max_loss_usd: float
    effective_leverage: float
    portfolio_heat_pct: float
    spread_to_stop_pct: float
    circuit_breaker_active: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SubagentSpec:
    """Strict specification for a dynamically spawned temporary research subagent."""

    subagent_id: str
    task_type: str
    title: str
    scope: str
    instrument: str
    timeframe: Timeframe
    required_data_sources: List[str]
    output_format: str
    timeout_seconds: float
    max_compute_steps: int
    completion_criteria: str
    trigger_reason: str


@dataclass
class SubagentFinding:
    """Logged output from a dynamic temporary research subagent."""

    subagent_id: str
    task_type: str
    title: str
    instrument: str
    started_at: str
    completed_at: str
    elapsed_ms: float
    within_budget: bool
    completion_met: bool
    conclusion: DirectionalAssessment
    confidence_adjustment: float  # [-0.25, +0.25] bounded modifier
    risk_flag: bool
    summary: str
    metrics: Dict[str, Any]
    evidence_source: str

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["conclusion"] = self.conclusion.value
        return d


@dataclass
class FinalDecision:
    """Step 8 Final Decision Engine output with complete audit trail."""

    decision_id: str
    timestamp: str
    outcome: FinalDecisionOutcome
    instrument: str
    market_class: MarketClass
    direction: str
    strategy_id: Optional[str]
    strategy_name: Optional[str]
    timeframe: Timeframe
    entry_type: Optional[str]
    entry_conditions: List[str]
    entry_price: Optional[float]
    stop_loss: Optional[float]
    take_profit: Optional[float]
    risk_reward: Optional[float]
    expected_probability: float
    expected_outcome_r: float
    max_approved_risk_pct: float
    position_sizing_units: float
    position_notional_usd: float
    market_regime: MarketRegime
    supporting_evidence: List[str]
    contradictory_evidence: List[str]
    agent_disagreements: List[str]
    confidence: float
    calibration_note: str
    reasons_for_decision: List[str]
    rejected_alternatives: List[Dict[str, str]]
    risk_approval: RiskVetoDecision
    activated_agent_ids: List[str]
    skipped_agent_count: int
    spawned_subagents: List[SubagentFinding]
    demo_execution_receipt: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["outcome"] = self.outcome.value
        d["market_class"] = self.market_class.value
        d["timeframe"] = self.timeframe.value
        d["market_regime"] = self.market_regime.value
        d["spawned_subagents"] = [s.to_dict() for s in self.spawned_subagents]
        return d
