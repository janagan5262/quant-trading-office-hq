"""
51-Specialist Master Registry & Dynamic Activation Router.

Ensures:
- All 51 logical specialists across 8 teams are uniquely numbered (1..51),
  typed, and registered in the calibration database.
- Continuous monitoring uses ONLY 7 lightweight Tier-0 watcher agents.
- Potential trade opportunities activate ONLY the 12–20 relevant specialists
  for that instrument, market class, and regime (never blind 51-way voting!).
- Deep research (Tier-2) activates selectively on high-value or anomalous setups.
- Pre-trade Challengers (Team 8) and Independent Risk Officer (Agent 38) ALWAYS
  activate before any demo execution.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from ..database import IntelligenceDatabase
from ..market_data import MarketContext
from ..schemas import ActivationTier, MarketClass, MarketRegime, TeamID
from .base import SpecialistAgent
from .team1_market_intel import (
    CrossAssetCorrelationAgent,
    CryptoSpecialistAgent,
    ForexSpecialistAgent,
    GeopoliticalRiskAgent,
    GlobalMarketScannerAgent,
    GoldSpecialistAgent,
    MacroEconomicsAgent,
    NewsIntelligenceAgent,
)
from .team2_technical import (
    BreakoutAgent,
    CandleSequenceAgent,
    CandlestickPatternAgent,
    LiquidityAgent,
    MarketStructureAgent,
    MomentumAgent,
    MultiTimeframeAgent,
    SupportResistanceAgent,
    TrendAgent,
    VolumeAgent,
)
from .team3_quant_research import (
    CorrelationPairsAgent,
    FeatureEngineeringAgent,
    MarketRegimeAgent,
    MeanReversionAgent,
    MomentumResearchAgent,
    SeasonalityAgent,
    StatisticalAnalysisAgent,
    VolatilityResearchAgent,
)
from .team4_ai_prediction import (
    AIResearchAgent,
    BoostedTreesAgent,
    DeepLearningResearchAgent,
    EnsembleModelAgent,
    ModelDriftAgent,
    ProbabilityForecastingAgent,
)
from .team5_strategy import (
    PortfolioStrategyAgent,
    StrategyGeneratorAgent,
    StrategyLifecycleAgent,
    StrategyOptimizationAgent,
    StrategySelectionAgent,
)
from .team6_risk_portfolio import (
    DrawdownCircuitBreakerAgent,
    IndependentRiskOfficerAgent,
    PortfolioExposureAgent,
    PositionSizingAgent,
    StressTestingAgent,
)
from .team7_execution import (
    BrokerApiMonitorAgent,
    ExecutionOptimizerAgent,
    SpreadSlippageAgent,
    TradeManagementAgent,
)
from .team8_challengers import (
    BearCaseAgent,
    FinalEvidenceAuditorAgent,
    HistoricalStrategyChallengerAgent,
    IndependentRiskChallengerAgent,
    OverfittingAuditorAgent,
)


class SpecialistRegistry:
    """Owns all 51 logical specialist instances and selective routing logic."""

    def __init__(self, db: IntelligenceDatabase) -> None:
        self.agents_list: List[SpecialistAgent] = sorted(
            [
                # Team 1 (1-8)
                GlobalMarketScannerAgent(),
                ForexSpecialistAgent(),
                GoldSpecialistAgent(),
                CryptoSpecialistAgent(),
                MacroEconomicsAgent(),
                NewsIntelligenceAgent(),
                GeopoliticalRiskAgent(),
                CrossAssetCorrelationAgent(),
                # Team 2 (9-18)
                CandlestickPatternAgent(),
                CandleSequenceAgent(),
                MarketStructureAgent(),
                LiquidityAgent(),
                SupportResistanceAgent(),
                TrendAgent(),
                BreakoutAgent(),
                MomentumAgent(),
                VolumeAgent(),
                MultiTimeframeAgent(),
                # Team 3 (19-26)
                StatisticalAnalysisAgent(),
                MeanReversionAgent(),
                MomentumResearchAgent(),
                VolatilityResearchAgent(),
                SeasonalityAgent(),
                CorrelationPairsAgent(),
                FeatureEngineeringAgent(),
                MarketRegimeAgent(),
                # Team 4 (27-32)
                BoostedTreesAgent(),
                DeepLearningResearchAgent(),
                ProbabilityForecastingAgent(),
                EnsembleModelAgent(),
                ModelDriftAgent(),
                AIResearchAgent(),
                # Team 5 (33-37)
                StrategyGeneratorAgent(),
                StrategyOptimizationAgent(),
                StrategySelectionAgent(),
                PortfolioStrategyAgent(),
                StrategyLifecycleAgent(),
                # Team 6 (38-42)
                IndependentRiskOfficerAgent(),
                PositionSizingAgent(),
                PortfolioExposureAgent(),
                DrawdownCircuitBreakerAgent(),
                StressTestingAgent(),
                # Team 7 (43-46)
                ExecutionOptimizerAgent(),
                SpreadSlippageAgent(),
                TradeManagementAgent(),
                BrokerApiMonitorAgent(),
                # Team 8 (47-51)
                BearCaseAgent(),
                OverfittingAuditorAgent(),
                HistoricalStrategyChallengerAgent(),
                IndependentRiskChallengerAgent(),
                FinalEvidenceAuditorAgent(),
            ],
            key=lambda a: a.agent_number,
        )
        assert len(self.agents_list) == 51, f"Expected 51 agents, got {len(self.agents_list)}"
        assert [a.agent_number for a in self.agents_list] == list(range(1, 52))

        self.by_id: Dict[str, SpecialistAgent] = {a.agent_id: a for a in self.agents_list}
        self.by_number: Dict[int, SpecialistAgent] = {a.agent_number: a for a in self.agents_list}

        for a in self.agents_list:
            db.register_agent(
                agent_id=a.agent_id,
                agent_number=a.agent_number,
                agent_name=a.agent_name,
                agent_version=a.agent_version,
                team=a.team.value,
                cluster=a.cluster.value,
                seed_accuracy=a.seed_accuracy,
                seed_brier=a.seed_brier,
            )

    def get_tier0_watchers(self) -> List[SpecialistAgent]:
        """Return the 7 lightweight 24/7 continuous monitoring agents (5-8 target)."""
        return [a for a in self.agents_list if a.tier == ActivationTier.TIER_0_CONTINUOUS_MONITOR]

    def select_directional_specialists(
        self,
        ctx: MarketContext,
        regime: MarketRegime,
        deep_research: bool = False,
    ) -> Tuple[List[SpecialistAgent], List[str]]:
        """
        Dynamically select ONLY relevant analytical specialists (Teams 1-4) for Step 2:
        - Filters out wrong-asset specialists (e.g., Forex & Crypto dormant on Gold).
        - Filters out strategy-mismatched specialists by regime (e.g., Breakout & TSMOM
          dormant in tight MEAN_REVERTING_RANGE; MeanReversion dormant in strong TRENDING).
        - Keeps Tier-2 heavy research agents dormant unless `deep_research=True`.
        """
        selected: List[SpecialistAgent] = []
        skipped: List[str] = []

        analytical_teams = {
            TeamID.TEAM_1_MARKET_INTEL,
            TeamID.TEAM_2_TECHNICAL,
            TeamID.TEAM_3_QUANT_RESEARCH,
            TeamID.TEAM_4_AI_PREDICTION,
        }

        for a in self.agents_list:
            if a.team not in analytical_teams:
                continue
            if a.tier == ActivationTier.TIER_0_CONTINUOUS_MONITOR:
                # Already ran in Step 1 scan! Do not duplicate work.
                continue
            if not a.is_relevant(ctx, regime):
                skipped.append(f"{a.agent_id} (irrelevant to {ctx.market_class.value})")
                continue
            if a.tier == ActivationTier.TIER_2_DEEP_RESEARCH and not deep_research:
                skipped.append(f"{a.agent_id} (Tier-2 deep research not required)")
                continue

            # Regime-specific & redundancy-aware specialist routing (target: 10-20 specialists in Step 2)
            if regime in (MarketRegime.TRENDING_LOW_VOL, MarketRegime.TRENDING_HIGH_VOL):
                # Keep Agent 9 (Candlestick) & Agent 13 (HVN S/R) ACTIVE for climax/rejection gating;
                # keep collinear 3-bar thrust (10), counter-trend RSI oscillator (16), Stat/MeanRev/Pairs (19, 20, 24) dormant
                if a.agent_number in (10, 16, 19, 20, 24) or (a.agent_number == 23 and ctx.market_class != MarketClass.EQUITIES):
                    skipped.append(f"{a.agent_id} (not required for {regime.value} setup)")
                    continue
            elif regime == MarketRegime.MEAN_REVERTING_RANGE:
                # In range regimes, skip Breakout (15), Trend (14), TSMOM (21), & CandleSequence thrust (10)
                if a.agent_number in (10, 14, 15, 21):
                    skipped.append(f"{a.agent_id} (Breakout/Trend skipped in {regime.value})")
                    continue
            elif regime == MarketRegime.CHOPPY_NOISE:
                if not deep_research and a.agent_number in (9, 10, 15, 16, 21, 27):
                    skipped.append(f"{a.agent_id} (suppressed in CHOPPY_NOISE)")
                    continue

            if ctx.macro.geopolitical_stress_index < 0.45 and a.agent_number == 7:
                skipped.append(f"{a.agent_id} (Geopolitical stress below activation threshold)")
                continue

            selected.append(a)

        return selected, skipped

    def get_strategy_agents(self, deep_research: bool = False) -> List[SpecialistAgent]:
        # Agent 37 (Strategy Lifecycle) activates post-trade in Tier-4 learning loop
        ids = [33] + ([34] if deep_research else []) + [35, 36]
        return [self.by_number[i] for i in ids]

    def get_challenger_agents(self) -> List[SpecialistAgent]:
        return [self.by_number[i] for i in (47, 48, 49, 50, 51)]

    def get_pre_trade_risk_and_exec_agents(self) -> List[SpecialistAgent]:
        # Sizing (39) -> Exposure (40) -> Stress (42) -> Exec Opt (43) -> Mandatory Risk Officer Veto (38)
        return [self.by_number[i] for i in (39, 40, 42, 43, 38)]

    def get_post_trade_learning_agents(self) -> List[SpecialistAgent]:
        # Activated after trade closes: Strategy Lifecycle (37), Drawdown Monitor (41), Trade Management Attribution (45)
        return [self.by_number[i] for i in (37, 41, 45)]
