"""
Base SpecialistAgent contract and shared quantitative/econometric math primitives.

All 51 logical specialists inherit from `SpecialistAgent` and must attach
verifiable numerical metrics, data sources, methodology, limitations, and
historical validation references to every conclusion.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Set

import numpy as np
import pandas as pd
from scipy import stats

from ..market_data import MarketContext
from ..schemas import (
    ActivationTier,
    DirectionalAssessment,
    EvidenceCluster,
    EvidenceItem,
    EvidenceReport,
    HistoricalValidationRef,
    MarketClass,
    MarketRegime,
    TeamID,
    utc_now_iso,
)


# ---------------------------------------------------------------------------
# Quantitative & Econometric Indicator Primitives
# ---------------------------------------------------------------------------


def calc_ema(series: np.ndarray, span: int) -> np.ndarray:
    return pd.Series(series).ewm(span=span, adjust=False).mean().to_numpy(dtype=float)


def calc_atr(df: pd.DataFrame, period: int = 14) -> np.ndarray:
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)
    prev_close = np.roll(close, 1)
    prev_close[0] = close[0]
    tr = np.maximum(
        high - low,
        np.maximum(np.abs(high - prev_close), np.abs(low - prev_close)),
    )
    return pd.Series(tr).ewm(alpha=1.0 / period, adjust=False).mean().to_numpy(dtype=float)


def calc_rsi(close: np.ndarray, period: int = 14) -> np.ndarray:
    delta = np.diff(close, prepend=close[0])
    gains = np.where(delta > 0, delta, 0.0)
    losses = np.where(delta < 0, -delta, 0.0)
    avg_gain = pd.Series(gains).ewm(alpha=1.0 / period, adjust=False).mean().to_numpy(dtype=float)
    avg_loss = pd.Series(losses).ewm(alpha=1.0 / period, adjust=False).mean().to_numpy(dtype=float)
    rs = avg_gain / np.maximum(avg_loss, 1e-12)
    return 100.0 - (100.0 / (1.0 + rs))


def calc_adx(df: pd.DataFrame, period: int = 14) -> tuple[float, float, float]:
    """Return (adx, plus_di, minus_di) on latest bar."""
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    up_move = np.diff(high, prepend=high[0])
    down_move = -np.diff(low, prepend=low[0])
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    atr = np.maximum(calc_atr(df, period), 1e-12)
    plus_di = 100.0 * pd.Series(plus_dm).ewm(alpha=1.0 / period, adjust=False).mean().to_numpy() / atr
    minus_di = 100.0 * pd.Series(minus_dm).ewm(alpha=1.0 / period, adjust=False).mean().to_numpy() / atr
    dx = 100.0 * np.abs(plus_di - minus_di) / np.maximum(plus_di + minus_di, 1e-9)
    adx = pd.Series(dx).ewm(alpha=1.0 / period, adjust=False).mean().to_numpy()
    return float(adx[-1]), float(plus_di[-1]), float(minus_di[-1])


def calc_hurst_exponent(close: np.ndarray, max_lag: int = 32) -> float:
    """Estimate Hurst exponent H in (0, 1): H < 0.5 mean-reverting, H > 0.5 persistent."""
    log_p = np.log(np.maximum(close, 1e-9))
    lags = range(2, min(max_lag, len(log_p) // 3))
    tau = []
    valid_lags = []
    for lag in lags:
        diff = log_p[lag:] - log_p[:-lag]
        sd = float(np.std(diff))
        if sd > 1e-12:
            tau.append(sd)
            valid_lags.append(lag)
    if len(valid_lags) < 4:
        return 0.5
    slope, _, _, _, _ = stats.linregress(np.log(valid_lags), np.log(tau))
    return float(np.clip(slope, 0.05, 0.95))


def calc_ou_half_life(series: np.ndarray) -> tuple[float, float]:
    """Estimate Ornstein-Uhlenbeck AR(1) mean-reversion half-life (bars) and slope t-stat."""
    y = np.log(np.maximum(series, 1e-9))
    y_lag = y[:-1]
    dy = np.diff(y)
    if len(dy) < 20 or np.std(y_lag) < 1e-12:
        return 999.0, 0.0
    slope, _, _, _, std_err = stats.linregress(y_lag, dy)
    t_stat = slope / max(std_err, 1e-12)
    if slope >= -1e-6:
        return 999.0, float(t_stat)
    half_life = -np.log(2.0) / slope
    return float(np.clip(half_life, 1.0, 999.0)), float(t_stat)


def calc_yang_zhang_vol(df: pd.DataFrame, window: int = 20) -> float:
    """Minimum-variance open-high-low-close Yang-Zhang volatility estimator (per bar)."""
    sub = df.iloc[-window - 1 :]
    if len(sub) < 6:
        return 0.005
    o = np.log(sub["open"].to_numpy(dtype=float))
    h = np.log(sub["high"].to_numpy(dtype=float))
    l = np.log(sub["low"].to_numpy(dtype=float))
    c = np.log(sub["close"].to_numpy(dtype=float))
    overnight = o[1:] - c[:-1]
    open_close = c[1:] - o[1:]
    rs = (h[1:] - c[1:]) * (h[1:] - o[1:]) + (l[1:] - c[1:]) * (l[1:] - o[1:])
    n = len(overnight)
    k = 0.34 / (1.34 + (n + 1.0) / max(n - 1.0, 1.0))
    var_yz = np.var(overnight, ddof=1) + k * np.var(open_close, ddof=1) + (1.0 - k) * np.mean(rs)
    return float(np.sqrt(max(var_yz, 1e-12)))


def calc_variance_ratio(close: np.ndarray, q: int = 4) -> tuple[float, float]:
    """Lo-MacKinlay Variance Ratio VR(q) and z-statistic against Random Walk."""
    r = np.diff(np.log(np.maximum(close, 1e-9)))
    n = len(r)
    if n < q * 6:
        return 1.0, 0.0
    mu = np.mean(r)
    var_1 = np.sum((r - mu) ** 2) / (n - 1)
    if var_1 < 1e-16:
        return 1.0, 0.0
    rq = pd.Series(r).rolling(q).sum().dropna().to_numpy()
    m = q * (n - q + 1) * (1.0 - q / n)
    var_q = np.sum((rq - q * mu) ** 2) / max(m, 1.0)
    vr = var_q / var_1
    asymp_var = (2.0 * (2 * q - 1) * (q - 1)) / (3.0 * q * n)
    z = (vr - 1.0) / np.sqrt(max(asymp_var, 1e-12))
    return float(vr), float(z)


def calc_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 8) -> float:
    """Population Stability Index (PSI) measuring distributional shift."""
    if len(expected) < 16 or len(actual) < 16:
        return 0.0
    quantiles = np.linspace(0, 100, bins + 1)
    breaks = np.unique(np.percentile(expected, quantiles))
    if len(breaks) < 3:
        return 0.0
    breaks[0] = -np.inf
    breaks[-1] = np.inf
    e_counts, _ = np.histogram(expected, bins=breaks)
    a_counts, _ = np.histogram(actual, bins=breaks)
    e_pct = np.maximum(e_counts / max(len(expected), 1), 1e-4)
    a_pct = np.maximum(a_counts / max(len(actual), 1), 1e-4)
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


def build_feature_table(df: pd.DataFrame) -> pd.DataFrame:
    """Causal stationary multi-horizon feature matrix shared by ML & feature agents."""
    c = df["close"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    o = df["open"].astype(float)
    v = df["volume"].astype(float)

    log_ret = np.log(c / c.shift(1)).fillna(0.0)
    vol_10 = log_ret.rolling(10).std().bfill().replace(0, 1e-6)
    vol_30 = log_ret.rolling(30).std().bfill().replace(0, 1e-6)
    ema_12 = c.ewm(span=12, adjust=False).mean()
    ema_36 = c.ewm(span=36, adjust=False).mean()
    atr_14 = pd.Series(calc_atr(df, 14), index=df.index).replace(0, 1e-6)
    rsi_14 = pd.Series(calc_rsi(c.to_numpy(), 14), index=df.index)

    feats = pd.DataFrame(
        {
            "ret_1_z": (log_ret / vol_10).clip(-5, 5),
            "ret_3_z": (log_ret.rolling(3).sum() / (vol_10 * np.sqrt(3))).fillna(0.0).clip(-5, 5),
            "ret_8_z": (log_ret.rolling(8).sum() / (vol_10 * np.sqrt(8))).fillna(0.0).clip(-5, 5),
            "ema_spread_atr": ((ema_12 - ema_36) / atr_14).clip(-6, 6),
            "rsi_centered": (rsi_14 - 50.0) / 50.0,
            "vol_ratio": (vol_10 / vol_30).fillna(1.0).clip(0.2, 4.0),
            "body_to_range": ((c - o) / (h - l).replace(0, 1e-6)).clip(-1, 1),
            "upper_wick_ratio": ((h - np.maximum(o, c)) / (h - l).replace(0, 1e-6)).clip(0, 1),
            "lower_wick_ratio": ((np.minimum(o, c) - l) / (h - l).replace(0, 1e-6)).clip(0, 1),
            "vol_z": ((v - v.rolling(20).mean()) / v.rolling(20).std().replace(0, 1.0)).fillna(0.0).clip(-4, 4),
        },
        index=df.index,
    )
    return feats.replace([np.inf, -np.inf], 0.0).fillna(0.0)


# ---------------------------------------------------------------------------
# SpecialistAgent Base Class
# ---------------------------------------------------------------------------


class SpecialistAgent(ABC):
    """Abstract base class for each of the 51 specialist agents."""

    agent_number: int
    agent_id: str
    agent_name: str
    agent_version: str = "2.1.0"
    team: TeamID
    cluster: EvidenceCluster
    tier: ActivationTier
    applicable_markets: Set[MarketClass] = {
        MarketClass.FOREX,
        MarketClass.GOLD,
        MarketClass.CRYPTO,
        MarketClass.EQUITIES,
    }
    seed_accuracy: float = 0.56
    seed_brier: float = 0.215

    def is_relevant(self, ctx: MarketContext, regime: MarketRegime) -> bool:
        """Dynamic activation predicate so irrelevant specialists stay dormant."""
        return ctx.market_class in self.applicable_markets

    @abstractmethod
    def analyze(
        self,
        ctx: MarketContext,
        shared_state: Dict[str, Any],
    ) -> EvidenceReport:
        """Execute independent domain analysis and return a validated EvidenceReport."""

    def _make_evidence(
        self,
        ctx: MarketContext,
        claim: str,
        metric_name: str,
        metric_value: float,
        data_source: str,
        method: str,
        confidence: float,
        limitations: str,
        hist_note: str,
    ) -> EvidenceItem:
        return EvidenceItem(
            claim=claim,
            metric_name=metric_name,
            metric_value=round(float(metric_value), 6),
            data_source=data_source,
            timestamp=ctx.timestamp,
            method=method,
            confidence=round(float(np.clip(confidence, 0.05, 0.95)), 4),
            limitations=limitations,
            historical_validation=hist_note,
        )

    def _build_report(
        self,
        ctx: MarketContext,
        assessment: DirectionalAssessment,
        signal_strength: float,
        confidence: float,
        uncertainty: float,
        evidence: List[EvidenceItem],
        data_sources: List[str],
        methodology: str,
        limitations: List[str],
        contradictory_evidence: List[str],
        recommendation: str,
        hist_ref: HistoricalValidationRef,
        raw_metrics: Optional[Dict[str, Any]] = None,
        challenged_agents: Optional[List[str]] = None,
    ) -> EvidenceReport:
        if assessment in (
            DirectionalAssessment.NEUTRAL,
            DirectionalAssessment.NO_SIGNAL,
            DirectionalAssessment.INSUFFICIENT_EVIDENCE,
        ):
            signal_strength = 0.0

        return EvidenceReport(
            agent_id=self.agent_id,
            agent_number=self.agent_number,
            agent_name=self.agent_name,
            agent_version=self.agent_version,
            team=self.team,
            cluster=self.cluster,
            analysis_timestamp=utc_now_iso(),
            instrument=ctx.instrument,
            market_class=ctx.market_class,
            timeframe=ctx.primary_timeframe,
            directional_assessment=assessment,
            signal_strength=round(float(np.clip(signal_strength, -1.0, 1.0)), 4),
            confidence=round(float(np.clip(confidence, 0.05, 0.95)), 4),
            uncertainty=round(float(np.clip(uncertainty, 0.05, 0.95)), 4),
            evidence=evidence,
            data_sources=data_sources,
            methodology=methodology,
            historical_performance=hist_ref,
            limitations=limitations,
            contradictory_evidence=contradictory_evidence,
            recommendation=recommendation,
            raw_metrics=raw_metrics or {},
            challenged_agents=challenged_agents or [],
        )
