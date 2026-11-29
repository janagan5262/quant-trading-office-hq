"""
12-Agent Institutional Forex Quantitative Pipeline & Multi-Horizon Forecasting Engine.

Implements:
 1. `DataCollectionAgent`        — Multi-TF bar integrity, spread sanity, freshness & source quality audit
 2. `MacroAgent`                 — Two-sided BASE vs QUOTE real-yield, 2Y, GDP, PMI, CPI & labour differentials
 3. `CentralBankAgent`           — Fed, ECB, BoE, BoJ, RBA, RBNZ, BoC, SNB rate carry, 12m path & speech tone delta
 4. `NewsGeopoliticalAgent`      — Verified news currency delta + VIX/Gold safe-haven rotation (CHF/JPY/USD vs beta)
 5. `CurrencyStrengthAgent`      — Ranks all 8 G10 currencies (#1 Strongest to #8 Weakest, [-100, +100])
 6. `TechnicalAgent`             — W1/D1/H4/H1 EMA20/50 trends, HH/HL vs LH/LL, S/R zones, breakouts & sweeps
 7. `CandlePatternResearchAgent` — Detects 9 candlestick patterns on H1/H4 & backtests OOS net of spread
 8. `VolumeLiquidityAgent`       — OTC tick-volume surge vs CME futures OI, live spread & session liquidity
 9. `SentimentPositioningAgent`  — CFTC COT 52w z-score differential, crowded squeeze risk & 25d skew proxy
10. `QuantBacktestingAgent`      — 6 causal purged walk-forward OOS strategies + 300-path bootstrap Monte Carlo
11. `MarketRegimeAgent`          — Classifies TRENDING / RANGING / VOLATILITY / RISK_ON / RISK_OFF / NEWS / CB regimes
12. `ChiefForexIntelligenceEngine` — Synthesizes agent opinions, disagreement, independent pillars, pair rankings,
                                     60-bar multi-TF chart candles, and calibrated 1H / 4H / 1D / 1W probabilities.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

try:
    from .data_sources import FOREX_PAIRS, G8_MACRO_PROFILES, G10_CURRENCIES, PAIR_METADATA
except ImportError:
    from quant_trading_network.forex_desk.data_sources import (
        FOREX_PAIRS,
        G8_MACRO_PROFILES,
        G10_CURRENCIES,
        PAIR_METADATA,
    )


def _direction_from_score(score: float, threshold: float = 0.08) -> str:
    if score >= threshold:
        return "BULLISH"
    if score <= -threshold:
        return "BEARISH"
    return "NEUTRAL"


def _ema(arr: np.ndarray, span: int) -> np.ndarray:
    if len(arr) == 0:
        return arr
    alpha = 2.0 / (span + 1.0)
    out = np.empty_like(arr, dtype=float)
    out[0] = float(arr[0])
    for i in range(1, len(arr)):
        out[i] = alpha * float(arr[i]) + (1.0 - alpha) * out[i - 1]
    return out


def _rsi(closes: np.ndarray, period: int = 14) -> np.ndarray:
    n = len(closes)
    out = np.full(n, 50.0, dtype=float)
    if n <= period:
        return out
    deltas = np.diff(closes)
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)
    avg_g = float(np.mean(gains[:period]))
    avg_l = float(np.mean(losses[:period]))
    for i in range(period, n - 1):
        avg_g = (avg_g * (period - 1) + float(gains[i])) / period
        avg_l = (avg_l * (period - 1) + float(losses[i])) / period
        if avg_l <= 1e-12:
            out[i + 1] = 100.0 if avg_g > 0 else 50.0
        else:
            rs = avg_g / avg_l
            out[i + 1] = 100.0 - (100.0 / (1.0 + rs))
    return out


def _atr(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int = 14) -> np.ndarray:
    n = len(closes)
    if n == 0:
        return np.array([], dtype=float)
    tr = np.empty(n, dtype=float)
    tr[0] = max(float(highs[0] - lows[0]), 1e-8)
    for i in range(1, n):
        tr[i] = max(
            float(highs[i] - lows[i]),
            abs(float(highs[i] - closes[i - 1])),
            abs(float(lows[i] - closes[i - 1])),
        )
    out = np.empty(n, dtype=float)
    init_k = min(period, n)
    out[:init_k] = float(np.mean(tr[:init_k]))
    for i in range(init_k, n):
        out[i] = (out[i - 1] * (period - 1) + tr[i]) / period
    return out


def _adx(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int = 14) -> float:
    n = len(closes)
    if n < period * 2 + 2:
        return 20.0
    up_move = highs[1:] - highs[:-1]
    down_move = lows[:-1] - lows[1:]
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    tr = np.maximum(
        highs[1:] - lows[1:],
        np.maximum(np.abs(highs[1:] - closes[:-1]), np.abs(lows[1:] - closes[:-1])),
    )
    atr_s = _ema(tr, period)
    plus_di = 100.0 * _ema(plus_dm, period) / np.maximum(atr_s, 1e-10)
    minus_di = 100.0 * _ema(minus_dm, period) / np.maximum(atr_s, 1e-10)
    dx = 100.0 * np.abs(plus_di - minus_di) / np.maximum(plus_di + minus_di, 1e-10)
    adx_series = _ema(dx, period)
    return float(np.clip(adx_series[-1], 5.0, 75.0))


def _hurst_exponent(closes: np.ndarray) -> float:
    if len(closes) < 40:
        return 0.50
    log_p = np.log(np.maximum(closes[-160:], 1e-10))
    lags = np.arange(2, 21)
    tau = []
    valid_lags = []
    for lag in lags:
        diff = log_p[lag:] - log_p[:-lag]
        sd = float(np.std(diff))
        if sd > 1e-12:
            tau.append(sd)
            valid_lags.append(lag)
    if len(valid_lags) < 5:
        return 0.50
    slope, _ = np.polyfit(np.log(valid_lags), np.log(tau), 1)
    return float(np.clip(slope, 0.18, 0.82))


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert numpy scalars/arrays into pure JSON-safe Python primitives."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if math.isnan(val) or math.isinf(val):
            return 0.0
        return val
    return obj


# ============================================================================
# 1. DataCollectionAgent
# ============================================================================
class DataCollectionAgent:
    """Audits multi-timeframe bar counts, OHLC invariants, spread sanity, freshness & source health."""

    AGENT_ID = "data_collection_agent"
    AGENT_NAME = "Data Collection & Feed Integrity Agent"

    def evaluate_pair(self, pair_data: Dict[str, Any], sources_health: List[Dict[str, Any]]) -> Dict[str, Any]:
        ohlcv = pair_data.get("ohlcv", {})
        counts = {tf: int(len(ohlcv.get(tf, []))) for tf in ("H1", "H4", "D1", "W1")}
        min_targets = {"H1": 120, "H4": 100, "D1": 100, "W1": 25}

        warnings: List[str] = []
        bar_coverage_scores: List[float] = []
        ohlc_clean = True
        for tf, req in min_targets.items():
            c = counts[tf]
            bar_coverage_scores.append(min(c / float(req), 1.0))
            if c < req:
                warnings.append(f"Low {tf} bar depth ({c}/{req})")
            df = ohlcv.get(tf)
            if df is not None and not df.empty:
                bad_hl = bool((df["high"] < df["low"]).any())
                has_nan = bool(df[["open", "high", "low", "close"]].isna().any().any())
                if bad_hl or has_nan:
                    ohlc_clean = False
                    warnings.append(f"OHLC integrity warning on {tf}")

        spread = float(pair_data.get("spread", 0.0))
        typ_spread = max(float(pair_data.get("typical_spread", 1e-6)), 1e-8)
        spread_ratio = round(spread / typ_spread, 3)
        if spread_ratio > 2.5:
            warnings.append(f"Elevated spread ({spread_ratio:.2f}x typical)")

        quote_age = float(pair_data.get("quote_age_seconds", 0.5))
        if quote_age > 30.0:
            warnings.append(f"Stale quote ({quote_age:.1f}s)")

        src_q = float(np.mean([float(s.get("quality_score", 0.85)) for s in sources_health])) if sources_health else 0.85
        spread_pen = 0.0 if spread_ratio <= 1.8 else min(0.25, (spread_ratio - 1.8) * 0.12)
        integrity_pen = 0.0 if ohlc_clean else 0.25
        quality = float(np.clip(0.55 * float(np.mean(bar_coverage_scores)) + 0.45 * src_q - spread_pen - integrity_pen, 0.1, 0.99))
        tradeable_ok = bool(
            ohlc_clean
            and counts["H1"] >= 60
            and counts["H4"] >= 40
            and spread_ratio <= 3.5
            and pair_data.get("market_status") == "TRADEABLE"
        )

        summary = (
            f"Feed {'HEALTHY' if tradeable_ok else 'DEGRADED'} | Bars H1={counts['H1']}, H4={counts['H4']}, "
            f"D1={counts['D1']}, W1={counts['W1']} | Spread {pair_data.get('spread_pips', 0):.2f}p ({spread_ratio:.2f}x typical)."
        )
        return {
            "agent_id": self.AGENT_ID,
            "agent_name": self.AGENT_NAME,
            "direction": "NEUTRAL",
            "score": 0.0,
            "confidence": round(quality, 4),
            "summary": summary,
            "metrics": {
                "bar_counts": counts,
                "spread_ratio": spread_ratio,
                "quote_age_seconds": quote_age,
                "source_quality_mean": round(src_q, 4),
                "data_quality_score": round(quality, 4),
                "tradeable_data_ok": tradeable_ok,
                "warnings": warnings,
            },
        }


# ============================================================================
# 2. MacroAgent
# ============================================================================
class MacroAgent:
    """Evaluates two-sided BASE - QUOTE differentials across yields, growth, PMI, CPI & terms-of-trade."""

    AGENT_ID = "macro_agent"
    AGENT_NAME = "G8 Macro & Terms-of-Trade Agent"

    def evaluate_pair(
        self,
        pair_data: Dict[str, Any],
        macro_profiles: Dict[str, Dict[str, Any]],
        benchmarks: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        base = str(pair_data["base"])
        quote = str(pair_data["quote"])
        b_m = macro_profiles[base]
        q_m = macro_profiles[quote]

        real_10y_diff = float(b_m["real_yield_10y_pct"]) - float(q_m["real_yield_10y_pct"])
        yield_2y_diff = float(b_m["yield_2y_pct"]) - float(q_m["yield_2y_pct"])
        gdp_diff = float(b_m["gdp_yoy_pct"]) - float(q_m["gdp_yoy_pct"])
        b_comp_pmi = 0.4 * float(b_m["manufacturing_pmi"]) + 0.6 * float(b_m["services_pmi"])
        q_comp_pmi = 0.4 * float(q_m["manufacturing_pmi"]) + 0.6 * float(q_m["services_pmi"])
        pmi_diff = b_comp_pmi - q_comp_pmi

        b_cpi_gap = float(b_m["core_cpi_yoy_pct"]) - float(b_m.get("inflation_target_pct", 2.0))
        q_cpi_gap = float(q_m["core_cpi_yoy_pct"]) - float(q_m.get("inflation_target_pct", 2.0))
        cpi_gap_diff = b_cpi_gap - q_cpi_gap

        # Lower unemployment = tighter labour market supporting currency
        labour_tightness_diff = float(q_m["unemployment_pct"]) - float(b_m["unemployment_pct"])

        # Live commodity terms-of-trade impulse (Gold, Oil, Copper 5d returns)
        tot_impulse = 0.0
        for comm in ("GOLD", "OIL", "COPPER"):
            c_ret5 = float(benchmarks.get(comm, {}).get("return_5d", 0.0))
            sens_diff = float(b_m["commodity_export_sensitivity"].get(comm, 0.0)) - float(
                q_m["commodity_export_sensitivity"].get(comm, 0.0)
            )
            tot_impulse += sens_diff * (c_ret5 * 18.0)

        raw = (
            0.30 * np.tanh(real_10y_diff / 1.6)
            + 0.22 * np.tanh(yield_2y_diff / 2.2)
            + 0.16 * np.tanh(gdp_diff / 1.8)
            + 0.14 * np.tanh(pmi_diff / 4.0)
            + 0.08 * np.tanh(cpi_gap_diff / 1.5)
            + 0.10 * np.tanh(labour_tightness_diff / 2.2)
            + float(np.clip(tot_impulse, -0.25, 0.25))
        )
        score = float(np.clip(raw, -0.95, 0.95))
        direction = _direction_from_score(score, 0.08)
        conf = float(np.clip(0.52 + 0.42 * abs(score), 0.45, 0.92))

        summary = (
            f"{base} vs {quote} Macro: Real 10Y diff {real_10y_diff:+.2f}%, 2Y diff {yield_2y_diff:+.2f}%, "
            f"GDP diff {gdp_diff:+.1f}%, Composite PMI diff {pmi_diff:+.1f}, ToT impulse {tot_impulse:+.2f}."
        )
        return {
            "agent_id": self.AGENT_ID,
            "agent_name": self.AGENT_NAME,
            "direction": direction,
            "score": round(score, 4),
            "confidence": round(conf, 4),
            "summary": summary,
            "metrics": {
                "real_yield_10y_diff_pct": round(real_10y_diff, 3),
                "yield_2y_diff_pct": round(yield_2y_diff, 3),
                "gdp_yoy_diff_pct": round(gdp_diff, 3),
                "composite_pmi_diff": round(pmi_diff, 3),
                "core_cpi_target_gap_diff_pct": round(cpi_gap_diff, 3),
                "labour_tightness_diff_pct": round(labour_tightness_diff, 3),
                "terms_of_trade_impulse": round(tot_impulse, 4),
            },
        }


# ============================================================================
# 3. CentralBankAgent
# ============================================================================
class CentralBankAgent:
    """Compares BASE central bank vs QUOTE central bank carry, 12m forward curve & guidance tone."""

    AGENT_ID = "central_bank_agent"
    AGENT_NAME = "G8 Central Bank Policy Divergence Agent"

    def evaluate_pair(
        self,
        pair_data: Dict[str, Any],
        macro_profiles: Dict[str, Dict[str, Any]],
        economic_calendar: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        base = str(pair_data["base"])
        quote = str(pair_data["quote"])
        b_m = macro_profiles[base]
        q_m = macro_profiles[quote]

        rate_carry = float(b_m["policy_rate_pct"]) - float(q_m["policy_rate_pct"])
        exp_12m_diff_bps = float(b_m["expected_rate_change_12m_bps"]) - float(q_m["expected_rate_change_12m_bps"])
        tone_delta = float(b_m["cb_tone_score"]) - float(q_m["cb_tone_score"])

        # Recent data surprise shift on central bank reaction function
        surprise_diff = 0.0
        for ev in economic_calendar:
            if int(ev.get("minutes_until", 999)) <= 0:
                sz = float(ev.get("surprise_z", 0.0))
                if ev.get("currency") == base:
                    surprise_diff += sz * 0.12
                elif ev.get("currency") == quote:
                    surprise_diff -= sz * 0.12

        raw = (
            0.36 * np.tanh(rate_carry / 2.8)
            + 0.32 * np.tanh(exp_12m_diff_bps / 85.0)
            + 0.32 * np.tanh(tone_delta / 0.85)
            + float(np.clip(surprise_diff, -0.18, 0.18))
        )
        score = float(np.clip(raw, -0.96, 0.96))
        direction = _direction_from_score(score, 0.08)
        conf = float(np.clip(0.55 + 0.40 * abs(score), 0.48, 0.94))

        summary = (
            f"{b_m['central_bank']} ({b_m['policy_rate_pct']:.2f}%, {b_m['expected_rate_change_12m_bps']:+.0f}bp 12m, "
            f"tone {b_m['cb_tone_score']:+.2f}) vs {q_m['central_bank']} ({q_m['policy_rate_pct']:.2f}%, "
            f"{q_m['expected_rate_change_12m_bps']:+.0f}bp 12m, tone {q_m['cb_tone_score']:+.2f})."
        )
        return {
            "agent_id": self.AGENT_ID,
            "agent_name": self.AGENT_NAME,
            "direction": direction,
            "score": round(score, 4),
            "confidence": round(conf, 4),
            "summary": summary,
            "metrics": {
                "base_central_bank": b_m["central_bank"],
                "quote_central_bank": q_m["central_bank"],
                "policy_rate_carry_pct": round(rate_carry, 3),
                "expected_12m_rate_diff_bps": round(exp_12m_diff_bps, 1),
                "cb_tone_delta": round(tone_delta, 3),
                "macro_surprise_reaction_delta": round(surprise_diff, 3),
            },
        }


# ============================================================================
# 4. NewsGeopoliticalAgent
# ============================================================================
class NewsGeopoliticalAgent:
    """Evaluates verified news currency polarity + geopolitical safe-haven vs high-beta rotation."""

    AGENT_ID = "news_geopolitical_agent"
    AGENT_NAME = "Verified News & Geopolitical Shock Agent"

    def evaluate_pair(
        self,
        pair_data: Dict[str, Any],
        macro_profiles: Dict[str, Dict[str, Any]],
        news_wire: Dict[str, Any],
        benchmarks: Dict[str, Dict[str, Any]],
        economic_calendar: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        base = str(pair_data["base"])
        quote = str(pair_data["quote"])
        ccy_sent = news_wire.get("currency_sentiment", {})
        news_diff = float(ccy_sent.get(base, 0.0)) - float(ccy_sent.get(quote, 0.0))

        vix_px = float(benchmarks.get("VIX", {}).get("price", 16.5))
        gold_ret5 = float(benchmarks.get("GOLD", {}).get("return_5d", 0.0))
        spx_ret5 = float(benchmarks.get("SPX", {}).get("return_5d", 0.0))
        wire_geo = float(news_wire.get("geopolitical_risk_index", 0.25))

        # Blended geopolitical & cross-asset risk stress [0, 1]
        geo_stress = float(
            np.clip(
                0.55 * wire_geo
                + 0.30 * np.clip((vix_px - 13.0) / 18.0, 0.0, 1.0)
                + 0.15 * np.clip(gold_ret5 * 10.0, 0.0, 1.0),
                0.05,
                0.98,
            )
        )

        haven_diff = float(macro_profiles[base]["safe_haven_beta"]) - float(macro_profiles[quote]["safe_haven_beta"])
        # When geo_stress > 0.42, safe-havens (CHF, JPY, USD) gain; when < 0.32 & SPX rising, high-beta FX gains
        risk_off_tilt = (geo_stress - 0.36) * 1.15 - (spx_ret5 * 6.0)
        haven_impulse = haven_diff * float(np.clip(risk_off_tilt, -0.55, 0.65))

        upcoming_mins = [
            int(ev["minutes_until"])
            for ev in economic_calendar
            if ev.get("currency") in (base, quote)
            and ev.get("impact") == "HIGH"
            and int(ev.get("minutes_until", 9999)) > 0
        ]
        min_to_high = min(upcoming_mins) if upcoming_mins else 999

        raw = 0.62 * news_diff + 0.38 * haven_impulse
        score = float(np.clip(raw, -0.92, 0.92))
        direction = _direction_from_score(score, 0.07)
        conf_pen = 0.15 if min_to_high <= 60 else 0.0
        conf = float(np.clip(0.50 + 0.38 * abs(score) - conf_pen, 0.35, 0.88))

        relevant_headlines = [
            it["title"]
            for it in news_wire.get("items", [])
            if base in it.get("currencies", []) or quote in it.get("currencies", [])
        ][:2]

        summary = (
            f"Verified News delta ({base}-{quote})={news_diff:+.2f}, GeoStress={geo_stress:.2f} "
            f"(VIX {vix_px:.1f}), Safe-haven impulse={haven_impulse:+.2f}; next high-impact in {min_to_high}m."
        )
        return {
            "agent_id": self.AGENT_ID,
            "agent_name": self.AGENT_NAME,
            "direction": direction,
            "score": round(score, 4),
            "confidence": round(conf, 4),
            "summary": summary,
            "metrics": {
                "news_sentiment_diff": round(news_diff, 4),
                "geopolitical_stress_index": round(geo_stress, 4),
                "safe_haven_beta_diff": round(haven_diff, 3),
                "safe_haven_rotation_impulse": round(haven_impulse, 4),
                "minutes_to_high_impact_event": min_to_high,
                "relevant_headlines": relevant_headlines,
            },
        }


# ============================================================================
# 5. CurrencyStrengthAgent
# ============================================================================
class CurrencyStrengthAgent:
    """
    Ranks all 8 G10 currencies (`USD, EUR, GBP, JPY, AUD, NZD, CAD, CHF`) from #1 Strongest
    to #8 Weakest (`score` in `[-100, +100]`), combining empirical 1H/4H/1D/1W cross-pair
    strength, real yield & carry, central bank stance, live commodity terms-of-trade, and VIX/SPX sentiment.
    """

    AGENT_ID = "currency_strength_agent"
    AGENT_NAME = "G8 Cross-Sectional Currency Strength Agent"

    def rank_currencies(self, universe: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
        pairs = universe["pairs"]
        macro = universe["macro_profiles"]
        bench = universe["benchmarks"]

        horizons = ("1H", "4H", "1D", "1W")
        emp_buckets: Dict[str, Dict[str, List[float]]] = {
            c: {h: [] for h in horizons} for c in G10_CURRENCIES
        }
        for p_name, p_data in pairs.items():
            b, q = str(p_data["base"]), str(p_data["quote"])
            rets = p_data.get("returns", {})
            for h in horizons:
                r = float(rets.get(h, 0.0))
                if b in emp_buckets:
                    emp_buckets[b][h].append(r)
                if q in emp_buckets:
                    emp_buckets[q][h].append(-r)

        mean_real_y = float(np.mean([float(macro[c]["real_yield_10y_pct"]) for c in G10_CURRENCIES]))
        mean_rate = float(np.mean([float(macro[c]["policy_rate_pct"]) for c in G10_CURRENCIES]))

        oil_r5 = float(bench.get("OIL", {}).get("return_5d", 0.0))
        gold_r5 = float(bench.get("GOLD", {}).get("return_5d", 0.0))
        cop_r5 = float(bench.get("COPPER", {}).get("return_5d", 0.0))
        vix_px = float(bench.get("VIX", {}).get("price", 16.5))
        spx_r5 = float(bench.get("SPX", {}).get("return_5d", 0.0))
        risk_state = float(np.clip(((16.5 - vix_px) / 10.0) + spx_r5 * 8.0, -1.0, 1.0))  # + = risk-on, - = risk-off

        raw_rows: List[Dict[str, Any]] = []
        for c in G10_CURRENCIES:
            m = macro[c]
            r_1h = float(np.mean(emp_buckets[c]["1H"])) if emp_buckets[c]["1H"] else 0.0
            r_4h = float(np.mean(emp_buckets[c]["4H"])) if emp_buckets[c]["4H"] else 0.0
            r_1d = float(np.mean(emp_buckets[c]["1D"])) if emp_buckets[c]["1D"] else 0.0
            r_1w = float(np.mean(emp_buckets[c]["1W"])) if emp_buckets[c]["1W"] else 0.0

            emp_comp = float(
                np.clip(
                    0.18 * np.tanh(r_1h / 0.0020)
                    + 0.27 * np.tanh(r_4h / 0.0040)
                    + 0.30 * np.tanh(r_1d / 0.0060)
                    + 0.25 * np.tanh(r_1w / 0.0120),
                    -1.0,
                    1.0,
                )
            )
            carry_comp = float(
                np.clip(
                    0.55 * np.tanh((float(m["real_yield_10y_pct"]) - mean_real_y) / 1.4)
                    + 0.45 * np.tanh((float(m["policy_rate_pct"]) - mean_rate) / 2.0),
                    -1.0,
                    1.0,
                )
            )
            cb_comp = float(
                np.clip(
                    0.60 * float(m["cb_tone_score"])
                    + 0.40 * np.tanh(float(m["expected_rate_change_12m_bps"]) / 65.0),
                    -1.0,
                    1.0,
                )
            )
            sens = m["commodity_export_sensitivity"]
            comm_comp = float(
                np.clip(
                    np.tanh(
                        (
                            float(sens.get("OIL", 0.0)) * oil_r5
                            + float(sens.get("GOLD", 0.0)) * gold_r5
                            + float(sens.get("COPPER", 0.0)) * cop_r5
                        )
                        * 32.0
                    ),
                    -1.0,
                    1.0,
                )
            )
            # Safe-haven currencies benefit when risk_state < 0; negative safe_haven_beta (high-beta) benefit when risk_state > 0
            sent_comp = float(np.clip(-float(m["safe_haven_beta"]) * risk_state, -1.0, 1.0))

            total_score = float(
                np.clip(
                    100.0
                    * (
                        0.42 * emp_comp
                        + 0.20 * carry_comp
                        + 0.18 * cb_comp
                        + 0.10 * comm_comp
                        + 0.10 * sent_comp
                    ),
                    -100.0,
                    100.0,
                )
            )
            raw_rows.append(
                {
                    "currency": c,
                    "central_bank": m["central_bank"],
                    "policy_rate_pct": float(m["policy_rate_pct"]),
                    "real_yield_10y_pct": float(m["real_yield_10y_pct"]),
                    "score": round(total_score, 2),
                    "components": {
                        "empirical_price": round(emp_comp * 100.0, 1),
                        "carry_real_yield": round(carry_comp * 100.0, 1),
                        "central_bank": round(cb_comp * 100.0, 1),
                        "commodity_tot": round(comm_comp * 100.0, 1),
                        "risk_sentiment": round(sent_comp * 100.0, 1),
                    },
                    "returns_by_horizon": {
                        "1H": round(r_1h * 100.0, 3),
                        "4H": round(r_4h * 100.0, 3),
                        "1D": round(r_1d * 100.0, 3),
                        "1W": round(r_1w * 100.0, 3),
                    },
                }
            )

        raw_rows.sort(key=lambda x: float(x["score"]), reverse=True)
        by_ccy: Dict[str, Dict[str, Any]] = {}
        for idx, item in enumerate(raw_rows, start=1):
            sc = float(item["score"])
            if idx <= 2:
                tier = "STRONGEST"
            elif idx <= 4:
                tier = "BULLISH" if sc >= 0 else "NEUTRAL"
            elif idx <= 6:
                tier = "NEUTRAL" if sc >= -8 else "WEAK"
            else:
                tier = "WEAKEST"
            comps = item["components"]
            top_driver = max(comps.items(), key=lambda kv: abs(float(kv[1])))
            item["rank"] = idx
            item["tier"] = tier
            item["explanation"] = (
                f"#{idx} {item['currency']} ({sc:+.1f}/100, {tier}): 1W rel return "
                f"{item['returns_by_horizon']['1W']:+.2f}%, {item['central_bank']} policy "
                f"{item['policy_rate_pct']:.2f}% (real 10Y {item['real_yield_10y_pct']:+.2f}%), "
                f"primary driver {top_driver[0]} ({top_driver[1]:+.1f})."
            )
            by_ccy[item["currency"]] = item

        return raw_rows, by_ccy

    def evaluate_pair(
        self, pair_data: Dict[str, Any], strength_by_ccy: Dict[str, Dict[str, Any]]
    ) -> Dict[str, Any]:
        base = str(pair_data["base"])
        quote = str(pair_data["quote"])
        b_s = strength_by_ccy[base]
        q_s = strength_by_ccy[quote]
        diff = float(b_s["score"]) - float(q_s["score"])
        score = float(np.clip(np.tanh(diff / 55.0), -0.96, 0.96))
        direction = _direction_from_score(score, 0.08)
        rank_gap = abs(int(b_s["rank"]) - int(q_s["rank"]))
        conf = float(np.clip(0.48 + 0.055 * rank_gap + 0.20 * abs(score), 0.45, 0.94))

        summary = (
            f"Strength Pairing: #{b_s['rank']} {base} ({b_s['score']:+.1f}) vs "
            f"#{q_s['rank']} {quote} ({q_s['score']:+.1f}) -> differential {diff:+.1f} pts."
        )
        return {
            "agent_id": self.AGENT_ID,
            "agent_name": self.AGENT_NAME,
            "direction": direction,
            "score": round(score, 4),
            "confidence": round(conf, 4),
            "summary": summary,
            "metrics": {
                "base_rank": int(b_s["rank"]),
                "quote_rank": int(q_s["rank"]),
                "base_strength_score": float(b_s["score"]),
                "quote_strength_score": float(q_s["score"]),
                "strength_differential": round(diff, 2),
                "strongest_vs_weakest_setup": bool(rank_gap >= 5),
            },
        }


# ============================================================================
# 6. TechnicalAgent
# ============================================================================
class TechnicalAgent:
    """Multi-timeframe W1/D1/H4/H1 trend, HH/HL structure, S/R zones, breakouts & liquidity sweeps."""

    AGENT_ID = "technical_agent"
    AGENT_NAME = "Multi-Timeframe Technical & Market Structure Agent"

    def _tf_trend_signal(self, df: pd.DataFrame) -> Tuple[float, str, float, float, float]:
        if df is None or len(df) < 20:
            return 0.0, "NEUTRAL", 50.0, 0.0, 0.0
        closes = df["close"].to_numpy(dtype=float)
        highs = df["high"].to_numpy(dtype=float)
        lows = df["low"].to_numpy(dtype=float)
        ema20 = _ema(closes, min(20, len(closes)))
        ema50 = _ema(closes, min(50, len(closes)))
        rsi14 = float(_rsi(closes, 14)[-1])
        atr14 = float(_atr(highs, lows, closes, 14)[-1])

        px = float(closes[-1])
        e20 = float(ema20[-1])
        e50 = float(ema50[-1])
        denom = max(atr14, px * 0.001, 1e-8)
        align = np.tanh(((px - e20) + 1.2 * (e20 - e50)) / (2.2 * denom))
        label = "BULLISH" if (px > e20 and e20 > e50) else ("BEARISH" if (px < e20 and e20 < e50) else "MIXED")
        return float(align), label, rsi14, atr14, e20

    def evaluate_pair(self, pair_data: Dict[str, Any]) -> Dict[str, Any]:
        ohlcv = pair_data["ohlcv"]
        dec = int(pair_data["decimals"])
        pip = float(pair_data["pip_size"])
        px = float(pair_data["mid"])

        s_h1, lbl_h1, rsi_h1, atr_h1, ema20_h1 = self._tf_trend_signal(ohlcv["H1"])
        s_h4, lbl_h4, rsi_h4, atr_h4, ema20_h4 = self._tf_trend_signal(ohlcv["H4"])
        s_d1, lbl_d1, rsi_d1, atr_d1, ema20_d1 = self._tf_trend_signal(ohlcv["D1"])
        s_w1, lbl_w1, rsi_w1, atr_w1, _ = self._tf_trend_signal(ohlcv["W1"])

        df_h4 = ohlcv["H4"]
        h4_h = df_h4["high"].to_numpy(dtype=float)
        h4_l = df_h4["low"].to_numpy(dtype=float)
        h4_c = df_h4["close"].to_numpy(dtype=float)
        ema50_h4 = float(_ema(h4_c, min(50, len(h4_c)))[-1])

        # HH/HL vs LH/LL swing structure comparing recent 15 bars vs prior 15 bars on H4
        if len(h4_c) >= 32:
            rec_hi, prev_hi = float(np.max(h4_h[-15:])), float(np.max(h4_h[-30:-15]))
            rec_lo, prev_lo = float(np.min(h4_l[-15:])), float(np.min(h4_l[-30:-15]))
            if rec_hi > prev_hi and rec_lo > prev_lo:
                structure = "HH_HL_UPTREND"
                struct_bonus = 0.16
            elif rec_hi < prev_hi and rec_lo < prev_lo:
                structure = "LH_LL_DOWNTREND"
                struct_bonus = -0.16
            else:
                structure = "CONSOLIDATION"
                struct_bonus = 0.0
        else:
            structure = "CONSOLIDATION"
            struct_bonus = 0.0

        # Breakout / pullback / liquidity sweep on H1
        df_h1 = ohlcv["H1"]
        h1_h = df_h1["high"].to_numpy(dtype=float)
        h1_l = df_h1["low"].to_numpy(dtype=float)
        h1_c = df_h1["close"].to_numpy(dtype=float)
        prior_20_hi = float(np.max(h1_h[-22:-2])) if len(h1_h) >= 24 else float(np.max(h1_h))
        prior_20_lo = float(np.min(h1_l[-22:-2])) if len(h1_l) >= 24 else float(np.min(h1_l))

        liquidity_sweep = "NONE"
        sweep_bonus = 0.0
        if float(h1_l[-1]) < prior_20_lo and float(h1_c[-1]) > prior_20_lo:
            liquidity_sweep = "BULLISH_STOP_SWEEP"
            sweep_bonus = 0.14
        elif float(h1_h[-1]) > prior_20_hi and float(h1_c[-1]) < prior_20_hi:
            liquidity_sweep = "BEARISH_STOP_SWEEP"
            sweep_bonus = -0.14

        if float(h1_c[-1]) > prior_20_hi:
            breakout_state = "BULLISH_BREAKOUT"
        elif float(h1_c[-1]) < prior_20_lo:
            breakout_state = "BEARISH_BREAKOUT"
        elif lbl_h4 == "BULLISH" and abs(px - ema20_h4) <= 0.8 * max(atr_h4, pip):
            breakout_state = "BULLISH_PULLBACK"
        elif lbl_h4 == "BEARISH" and abs(px - ema20_h4) <= 0.8 * max(atr_h4, pip):
            breakout_state = "BEARISH_PULLBACK"
        else:
            breakout_state = "RANGE_BOUND"

        # Support & Resistance levels guaranteed strictly ordered around current mid price
        ref_atr = max(atr_h4, px * 0.0025)
        raw_s1 = min(float(np.min(h1_l[-24:])), px - 0.85 * ref_atr)
        raw_s2 = min(float(np.min(h4_l[-40:])), raw_s1 - 1.10 * ref_atr)
        raw_r1 = max(float(np.max(h1_h[-24:])), px + 0.85 * ref_atr)
        raw_r2 = max(float(np.max(h4_h[-40:])), raw_r1 + 1.10 * ref_atr)

        support_1 = round(raw_s1, dec)
        support_2 = round(min(raw_s2, support_1 - 5.0 * pip), dec)
        resistance_1 = round(raw_r1, dec)
        resistance_2 = round(max(raw_r2, resistance_1 + 5.0 * pip), dec)

        raw = 0.20 * s_h1 + 0.34 * s_h4 + 0.28 * s_d1 + 0.18 * s_w1 + struct_bonus + sweep_bonus
        score = float(np.clip(raw, -0.96, 0.96))
        direction = _direction_from_score(score, 0.08)
        tf_agree = sum(1 for s in (s_h1, s_h4, s_d1, s_w1) if np.sign(s) == np.sign(score) and abs(s) > 0.08)
        conf = float(np.clip(0.46 + 0.10 * tf_agree + 0.15 * abs(score), 0.42, 0.94))

        summary = (
            f"Trends W1={lbl_w1}, D1={lbl_d1}, H4={lbl_h4}, H1={lbl_h1} | Structure={structure} "
            f"({breakout_state}) | S1={support_1}, R1={resistance_1} | RSI(H4)={rsi_h4:.1f}."
        )
        return {
            "agent_id": self.AGENT_ID,
            "agent_name": self.AGENT_NAME,
            "direction": direction,
            "score": round(score, 4),
            "confidence": round(conf, 4),
            "summary": summary,
            "metrics": {
                "tf_trends": {"W1": lbl_w1, "D1": lbl_d1, "H4": lbl_h4, "H1": lbl_h1},
                "tf_scores": {
                    "W1": round(s_w1, 3),
                    "D1": round(s_d1, 3),
                    "H4": round(s_h4, 3),
                    "H1": round(s_h1, 3),
                },
                "rsi": {"H1": round(rsi_h1, 1), "H4": round(rsi_h4, 1), "D1": round(rsi_d1, 1), "W1": round(rsi_w1, 1)},
                "atr": {
                    "H1": round(atr_h1, dec + 1),
                    "H4": round(atr_h4, dec + 1),
                    "D1": round(atr_d1, dec + 1),
                    "W1": round(atr_w1, dec + 1),
                },
                "atr_pips": {
                    "H1": round(atr_h1 / pip, 1),
                    "H4": round(atr_h4 / pip, 1),
                    "D1": round(atr_d1 / pip, 1),
                    "W1": round(atr_w1 / pip, 1),
                },
                "structure": structure,
                "breakout_state": breakout_state,
                "liquidity_sweep": liquidity_sweep,
                "support_1": support_1,
                "support_2": support_2,
                "resistance_1": resistance_1,
                "resistance_2": resistance_2,
                "ema20_h1": round(ema20_h1, dec),
                "ema20_h4": round(ema20_h4, dec),
                "ema50_h4": round(ema50_h4, dec),
                "ema20_d1": round(ema20_d1, dec),
            },
        }


# ============================================================================
# 7. CandlePatternResearchAgent
# ============================================================================
class CandlePatternResearchAgent:
    """
    Identifies 9 canonical candlestick patterns on H1 & H4 AND statistically backtests the
    exact pattern out-of-sample across prior historical bars (4-bar forward net return after spread).
    Zeros directional signal whenever `not statistically_validated`!
    """

    AGENT_ID = "candle_pattern_research_agent"
    AGENT_NAME = "Statistical Candlestick Pattern Research Agent"

    PATTERNS: Tuple[str, ...] = (
        "BULLISH_ENGULFING",
        "BEARISH_ENGULFING",
        "DOJI",
        "PIN_BAR",
        "HAMMER",
        "SHOOTING_STAR",
        "INSIDE_BAR",
        "MORNING_STAR",
        "EVENING_STAR",
    )

    def _detect_at(
        self, o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, i: int
    ) -> List[Tuple[str, int]]:
        """Return list of `(pattern_name, implied_sign)` present at bar `i` (`+1` bull, `-1` bear)."""
        if i < 3:
            return []
        found: List[Tuple[str, int]] = []
        body = abs(c[i] - o[i])
        rng = max(h[i] - l[i], 1e-10)
        upper_w = h[i] - max(o[i], c[i])
        lower_w = min(o[i], c[i]) - l[i]

        prev_body = abs(c[i - 1] - o[i - 1])
        prev_rng = max(h[i - 1] - l[i - 1], 1e-10)
        prior_drift = c[i - 1] - c[max(0, i - 5)]

        # 1. BULLISH_ENGULFING
        if c[i - 1] < o[i - 1] and c[i] > o[i] and c[i] >= o[i - 1] and o[i] <= c[i - 1] and body > prev_body * 1.02:
            found.append(("BULLISH_ENGULFING", +1))

        # 2. BEARISH_ENGULFING
        if c[i - 1] > o[i - 1] and c[i] < o[i] and c[i] <= o[i - 1] and o[i] >= c[i - 1] and body > prev_body * 1.02:
            found.append(("BEARISH_ENGULFING", -1))

        # 3. MORNING_STAR
        b2 = abs(c[i - 2] - o[i - 2])
        if (
            c[i - 2] < o[i - 2]
            and b2 > 0.35 * max(h[i - 2] - l[i - 2], 1e-10)
            and prev_body <= 0.45 * b2
            and c[i] > o[i]
            and c[i] >= 0.5 * (o[i - 2] + c[i - 2])
        ):
            found.append(("MORNING_STAR", +1))

        # 4. EVENING_STAR
        if (
            c[i - 2] > o[i - 2]
            and b2 > 0.35 * max(h[i - 2] - l[i - 2], 1e-10)
            and prev_body <= 0.45 * b2
            and c[i] < o[i]
            and c[i] <= 0.5 * (o[i - 2] + c[i - 2])
        ):
            found.append(("EVENING_STAR", -1))

        # 5. HAMMER
        if lower_w >= 1.9 * max(body, rng * 0.08) and upper_w <= 0.35 * rng and prior_drift <= 0:
            found.append(("HAMMER", +1))

        # 6. SHOOTING_STAR
        if upper_w >= 1.9 * max(body, rng * 0.08) and lower_w <= 0.35 * rng and prior_drift >= 0:
            found.append(("SHOOTING_STAR", -1))

        # 7. PIN_BAR (general long-wick rejection)
        if lower_w >= 2.1 * max(body, rng * 0.08) and upper_w <= 0.28 * rng:
            found.append(("PIN_BAR", +1))
        elif upper_w >= 2.1 * max(body, rng * 0.08) and lower_w <= 0.28 * rng:
            found.append(("PIN_BAR", -1))

        # 8. INSIDE_BAR (continuation of prior impulse)
        if h[i] < h[i - 1] and l[i] > l[i - 1] and rng < 0.85 * prev_rng:
            imp_sign = +1 if (c[i - 1] >= o[i - 1]) else -1
            found.append(("INSIDE_BAR", imp_sign))

        # 9. DOJI (indecision / mild fade of short-term extension)
        if body <= 0.12 * rng:
            doji_sign = -1 if prior_drift > 0 else +1
            found.append(("DOJI", doji_sign))

        return found

    def _backtest_pattern_oos(
        self, df: pd.DataFrame, pattern_name: str, target_sign: int, spread: float
    ) -> Dict[str, Any]:
        """Strictly historical out-of-sample backtest (`0 .. n-6`) of 4-bar net return in R after spread."""
        o = df["open"].to_numpy(dtype=float)
        h = df["high"].to_numpy(dtype=float)
        l = df["low"].to_numpy(dtype=float)
        c = df["close"].to_numpy(dtype=float)
        atr_s = _atr(h, l, c, 14)

        r_outcomes: List[float] = []
        last_hist_idx = len(c) - 6
        i = 14
        while i <= last_hist_idx:
            hits = self._detect_at(o, h, l, c, i)
            matched = [sgn for (p_nm, sgn) in hits if p_nm == pattern_name and sgn == target_sign]
            if matched:
                risk_1r = max(float(atr_s[i]), 3.0 * spread, 1e-8)
                gross = float(target_sign) * (float(c[i + 4]) - float(c[i]))
                net_r = (gross - spread) / risk_1r
                r_outcomes.append(float(np.clip(net_r, -4.0, 4.0)))
                i += 4  # non-overlapping forward evaluation horizon
            else:
                i += 1

        n_obs = len(r_outcomes)
        if n_obs == 0:
            return {
                "sample_size": 0,
                "win_rate": 0.0,
                "expectancy_r": 0.0,
                "t_stat": 0.0,
                "p_value": 1.0,
                "statistically_validated": False,
            }

        arr = np.array(r_outcomes, dtype=float)
        win_rate = float(np.mean(arr > 0.0))
        exp_r = float(np.mean(arr))
        if n_obs >= 2 and float(np.std(arr, ddof=1)) > 1e-9:
            se = float(np.std(arr, ddof=1)) / math.sqrt(n_obs)
            t_stat = exp_r / se
            p_val = float(sp_stats.t.sf(t_stat, df=n_obs - 1)) if t_stat > 0 else 1.0
        else:
            t_stat = 0.0
            p_val = 1.0

        validated = bool(n_obs >= 6 and exp_r > 0.05 and p_val <= 0.15)
        return {
            "sample_size": n_obs,
            "win_rate": round(win_rate, 4),
            "expectancy_r": round(exp_r, 4),
            "t_stat": round(t_stat, 3),
            "p_value": round(p_val, 4),
            "statistically_validated": validated,
        }

    def evaluate_pair(self, pair_data: Dict[str, Any]) -> Dict[str, Any]:
        spread = float(pair_data["spread"])
        ohlcv = pair_data["ohlcv"]

        candidates: List[Dict[str, Any]] = []
        for tf in ("H4", "H1"):
            df = ohlcv[tf]
            if df is None or len(df) < 40:
                continue
            o = df["open"].to_numpy(dtype=float)
            h = df["high"].to_numpy(dtype=float)
            l = df["low"].to_numpy(dtype=float)
            c = df["close"].to_numpy(dtype=float)
            # Check latest bar and prior bar
            for lookback_offset in (1, 2):
                idx = len(c) - lookback_offset
                for pat_name, sgn in self._detect_at(o, h, l, c, idx):
                    stats_res = self._backtest_pattern_oos(df, pat_name, sgn, spread)
                    candidates.append(
                        {
                            "timeframe": tf,
                            "bar_offset": lookback_offset - 1,
                            "pattern": pat_name,
                            "implied_direction": "BULLISH" if sgn > 0 else "BEARISH",
                            "implied_sign": sgn,
                            **stats_res,
                        }
                    )
                if candidates:
                    break

        if not candidates:
            return {
                "agent_id": self.AGENT_ID,
                "agent_name": self.AGENT_NAME,
                "direction": "NEUTRAL",
                "score": 0.0,
                "confidence": 0.40,
                "summary": "No active H1/H4 candlestick pattern on latest bars; directional signal held at 0.0.",
                "metrics": {
                    "active_pattern": "NONE",
                    "timeframe": "H1",
                    "statistically_validated": False,
                    "sample_size": 0,
                    "win_rate": 0.0,
                    "expectancy_r": 0.0,
                    "t_stat": 0.0,
                    "p_value": 1.0,
                    "all_detected": [],
                },
            }

        # Prioritize validated patterns with highest expectancy, else best sample size for transparent reporting
        candidates.sort(
            key=lambda x: (bool(x["statistically_validated"]), float(x["expectancy_r"]), int(x["sample_size"])),
            reverse=True,
        )
        best = candidates[0]
        validated = bool(best["statistically_validated"])

        if validated:
            raw_mag = min(0.85, 0.32 + 0.55 * float(best["expectancy_r"]) + 0.12 * (1.0 - float(best["p_value"])))
            score = float(best["implied_sign"]) * raw_mag
            direction = str(best["implied_direction"])
            conf = float(np.clip(0.55 + 0.30 * (1.0 - float(best["p_value"])), 0.52, 0.88))
            summary = (
                f"VALIDATED {best['pattern']} on {best['timeframe']} ({direction}): OOS n={best['sample_size']}, "
                f"win={best['win_rate']*100:.1f}%, E[R]={best['expectancy_r']:+.3f}R (t={best['t_stat']:.2f}, p={best['p_value']:.3f})."
            )
        else:
            # STRICT ZERO-ASSUMPTION RULE: zero directional signal if not statistically validated!
            score = 0.0
            direction = "NEUTRAL"
            conf = 0.38
            summary = (
                f"UNVALIDATED {best['pattern']} on {best['timeframe']}: OOS n={best['sample_size']}, "
                f"E[R]={best['expectancy_r']:+.3f}R (p={best['p_value']:.3f}) failed validation threshold -> signal zeroed."
            )

        return {
            "agent_id": self.AGENT_ID,
            "agent_name": self.AGENT_NAME,
            "direction": direction,
            "score": round(score, 4),
            "confidence": round(conf, 4),
            "summary": summary,
            "metrics": {
                "active_pattern": best["pattern"],
                "timeframe": best["timeframe"],
                "raw_pattern_direction": best["implied_direction"],
                "statistically_validated": validated,
                "sample_size": int(best["sample_size"]),
                "win_rate": float(best["win_rate"]),
                "expectancy_r": float(best["expectancy_r"]),
                "t_stat": float(best["t_stat"]),
                "p_value": float(best["p_value"]),
                "all_detected": candidates[:4],
            },
        }


# ============================================================================
# 8. VolumeLiquidityAgent
# ============================================================================
class VolumeLiquidityAgent:
    """
    Analyses OTC broker tick-volume surge ratio, CME FX futures open interest participation proxy,
    live spread vs median spread, and session liquidity, explicitly documenting OTC vs exchange volume.
    """

    AGENT_ID = "volume_liquidity_agent"
    AGENT_NAME = "FX Tick-Volume, CME OI & Session Liquidity Agent"

    METHODOLOGY_NOTE = (
        "Spot FX is decentralized OTC: broker candles report tick-volume (quote update frequency), "
        "which correlates strongly with institutional activity, cross-checked here against centralized "
        "CME IMM FX futures open interest and live bid/ask spread depth."
    )

    def evaluate_pair(
        self,
        pair_data: Dict[str, Any],
        cot_positioning: Dict[str, Dict[str, Any]],
        session: str,
    ) -> Dict[str, Any]:
        base = str(pair_data["base"])
        quote = str(pair_data["quote"])
        df_h1 = pair_data["ohlcv"]["H1"]
        vols = df_h1["volume"].to_numpy(dtype=float)
        closes = df_h1["close"].to_numpy(dtype=float)

        med_vol20 = float(np.median(vols[-24:-4])) if len(vols) >= 25 else float(np.median(vols))
        recent_vol = float(np.mean(vols[-3:])) if len(vols) >= 3 else float(vols[-1])
        surge_ratio = recent_vol / max(med_vol20, 1.0)

        spread_ratio = float(pair_data["spread"]) / max(float(pair_data["typical_spread"]), 1e-8)
        spread_state = "LIQUID" if spread_ratio <= 1.15 else ("NORMAL" if spread_ratio <= 1.65 else "WIDE_ILLIQUID")

        sess_scores = {
            "LONDON_NY_OVERLAP": 1.00,
            "LONDON": 0.88,
            "NEW_YORK": 0.82,
            "ASIA": 0.62,
            "WEEKEND_CLOSED": 0.15,
        }
        sess_liq = float(sess_scores.get(session, 0.75))
        if session == "ASIA" and ("JPY" in (base, quote) or "AUD" in (base, quote) or "NZD" in (base, quote)):
            sess_liq = 0.82

        b_cot = cot_positioning.get(base, {})
        q_cot = cot_positioning.get(quote, {})
        combined_cme_oi = int(b_cot.get("cme_open_interest", 150000)) + int(q_cot.get("cme_open_interest", 150000))
        oi_wk_chg = 0.5 * (
            float(b_cot.get("weekly_change_pct", 0.0)) + abs(float(q_cot.get("weekly_change_pct", 0.0)))
        )

        # Volume confirms the direction of the 6-bar impulse when surge_ratio > 1.15 & spread healthy
        ret_6 = (float(closes[-1]) / max(float(closes[-7]), 1e-8)) - 1.0 if len(closes) >= 8 else 0.0
        breakout_confirmed = bool(surge_ratio >= 1.18 and spread_ratio <= 1.60)
        impulse_dir = np.sign(ret_6)
        vol_factor = np.tanh((surge_ratio - 1.0) * 1.4) if surge_ratio >= 1.0 else 0.0
        liq_health = float(np.clip(0.60 * sess_liq + 0.40 * np.clip(1.5 - 0.5 * spread_ratio, 0.1, 1.0), 0.15, 1.0))

        score = float(np.clip(impulse_dir * vol_factor * liq_health * 0.75, -0.80, 0.80))
        direction = _direction_from_score(score, 0.08)
        conf = float(np.clip(0.45 + 0.45 * liq_health, 0.35, 0.90))

        summary = (
            f"OTC Tick-Vol surge={surge_ratio:.2f}x 20b median, CME FX OI={combined_cme_oi:,} "
            f"({oi_wk_chg:+.1f}% wk), Spread={spread_state} ({spread_ratio:.2f}x), Session={session} ({sess_liq:.2f})."
        )
        return {
            "agent_id": self.AGENT_ID,
            "agent_name": self.AGENT_NAME,
            "direction": direction,
            "score": round(score, 4),
            "confidence": round(conf, 4),
            "summary": summary,
            "metrics": {
                "tick_volume_surge_ratio": round(surge_ratio, 3),
                "cme_combined_open_interest": combined_cme_oi,
                "cme_oi_weekly_activity_pct": round(oi_wk_chg, 2),
                "spread_to_median_ratio": round(spread_ratio, 3),
                "spread_state": spread_state,
                "session": session,
                "session_liquidity_score": round(sess_liq, 3),
                "breakout_volume_confirmed": breakout_confirmed,
                "volume_methodology_note": self.METHODOLOGY_NOTE,
            },
        }


# ============================================================================
# 9. SentimentPositioningAgent
# ============================================================================
class SentimentPositioningAgent:
    """Analyses Base vs Quote CFTC COT z-scores, crowded squeeze risk (|z|>=1.75), retail & 25d skew proxy."""

    AGENT_ID = "sentiment_positioning_agent"
    AGENT_NAME = "CFTC COT Positioning & Risk-Reversal Skew Agent"

    def evaluate_pair(
        self, pair_data: Dict[str, Any], cot_positioning: Dict[str, Dict[str, Any]]
    ) -> Dict[str, Any]:
        base = str(pair_data["base"])
        quote = str(pair_data["quote"])
        b_cot = cot_positioning[base]
        q_cot = cot_positioning[quote]

        b_z = float(b_cot["z_score_52w"])
        q_z = float(q_cot["z_score_52w"])
        cot_z_diff = b_z - q_z

        # Crowded-trade squeeze detection (|z| >= 1.75)
        crowded_flags: List[str] = []
        squeeze_adj = 0.0
        if abs(b_z) >= 1.75:
            crowded_flags.append(f"{base}_{b_cot['crowded_side']}")
            squeeze_adj -= 0.28 * np.sign(b_z)
        if abs(q_z) >= 1.75:
            crowded_flags.append(f"{quote}_{q_cot['crowded_side']}")
            squeeze_adj += 0.28 * np.sign(q_z)

        # Realized 25-delta risk-reversal skew proxy from H4 upside vs downside semivolatility
        closes_h4 = pair_data["ohlcv"]["H4"]["close"].to_numpy(dtype=float)
        rets_h4 = np.diff(np.log(np.maximum(closes_h4[-65:], 1e-10)))
        up_r = rets_h4[rets_h4 > 0]
        dn_r = rets_h4[rets_h4 < 0]
        up_vol = float(np.sqrt(np.mean(up_r**2))) if len(up_r) > 2 else 0.001
        dn_vol = float(np.sqrt(np.mean(dn_r**2))) if len(dn_r) > 2 else 0.001
        rr25_proxy = float(np.clip((up_vol - dn_vol) / max(up_vol + dn_vol, 1e-8) * 3.5, -1.0, 1.0))

        # Retail contrarian proxy: retail traders fade 5-day trends -> institutional fade of retail = trend continuation unless COT crowded
        ret_5d = float(pair_data["returns"].get("1W", 0.0))
        retail_net_long_est = float(np.clip(50.0 - np.tanh(ret_5d / 0.012) * 24.0, 22.0, 78.0))
        retail_contrarian_signal = float(np.clip((50.0 - retail_net_long_est) / 30.0, -0.85, 0.85))

        # Moderate institutional COT alignment + contrarian squeeze protection + skew + retail contrarian
        inst_flow = 0.35 * np.tanh(cot_z_diff / 2.2) + squeeze_adj
        raw = 0.45 * inst_flow + 0.30 * rr25_proxy + 0.25 * retail_contrarian_signal
        score = float(np.clip(raw, -0.92, 0.92))
        direction = _direction_from_score(score, 0.08)
        conf = float(np.clip(0.50 + 0.35 * abs(score), 0.44, 0.88))

        summary = (
            f"COT 52w z: {base}={b_z:+.2f} vs {quote}={q_z:+.2f} (crowded={crowded_flags or ['NONE']}), "
            f"25d RR skew proxy={rr25_proxy:+.2f}, est retail long={retail_net_long_est:.0f}%."
        )
        return {
            "agent_id": self.AGENT_ID,
            "agent_name": self.AGENT_NAME,
            "direction": direction,
            "score": round(score, 4),
            "confidence": round(conf, 4),
            "summary": summary,
            "metrics": {
                "base_cot_z_52w": b_z,
                "quote_cot_z_52w": q_z,
                "cot_z_differential": round(cot_z_diff, 3),
                "crowded_squeeze_flags": crowded_flags,
                "crowded_squeeze_risk": bool(len(crowded_flags) > 0),
                "risk_reversal_25d_proxy": round(rr25_proxy, 4),
                "estimated_retail_long_pct": round(retail_net_long_est, 1),
                "retail_contrarian_signal": round(retail_contrarian_signal, 4),
            },
        }


# ============================================================================
# 10. QuantBacktestingAgent
# ============================================================================
class QuantBacktestingAgent:
    """
    Evaluates 6 strategy archetypes (`TREND_FOLLOWING`, `MOMENTUM`, `MEAN_REVERSION`, `BREAKOUT`,
    `CARRY`, `PURGED_ML_LOGISTIC`) via strictly causal purged walk-forward out-of-sample validation
    (5-bar embargo gap -> zero look-ahead leakage!) + 300-path bootstrap Monte Carlo.
    """

    AGENT_ID = "quant_backtesting_agent"
    AGENT_NAME = "Purged Walk-Forward Quant & ML Backtesting Agent"

    ARCHETYPES: Tuple[str, ...] = (
        "TREND_FOLLOWING",
        "MOMENTUM",
        "MEAN_REVERSION",
        "BREAKOUT",
        "CARRY",
        "PURGED_ML_LOGISTIC",
    )

    def _build_causal_features(self, df: pd.DataFrame, carry_sign: float) -> Dict[str, np.ndarray]:
        c = df["close"].to_numpy(dtype=float)
        h = df["high"].to_numpy(dtype=float)
        l = df["low"].to_numpy(dtype=float)
        v = df["volume"].to_numpy(dtype=float)
        n = len(c)

        ema20 = _ema(c, 20)
        ema50 = _ema(c, 50)
        rsi14 = _rsi(c, 14)
        atr14 = _atr(h, l, c, 14)

        ret1 = np.zeros(n, dtype=float)
        ret4 = np.zeros(n, dtype=float)
        ret12 = np.zeros(n, dtype=float)
        z20 = np.zeros(n, dtype=float)
        donch_hi = np.zeros(n, dtype=float)
        donch_lo = np.zeros(n, dtype=float)
        vol_surge = np.ones(n, dtype=float)

        for t in range(25, n):
            ret1[t] = (c[t] / max(c[t - 1], 1e-10)) - 1.0
            ret4[t] = (c[t] / max(c[t - 4], 1e-10)) - 1.0
            ret12[t] = (c[t] / max(c[t - 12], 1e-10)) - 1.0
            win20 = c[t - 20 : t + 1]
            sd20 = float(np.std(win20))
            z20[t] = (c[t] - float(np.mean(win20))) / max(sd20, 1e-10)
            donch_hi[t] = float(np.max(h[t - 20 : t]))
            donch_lo[t] = float(np.min(l[t - 20 : t]))
            vol_surge[t] = v[t] / max(float(np.median(v[t - 20 : t])), 1.0)

        ema_gap = (ema20 - ema50) / np.maximum(atr14, 1e-8)
        X = np.column_stack(
            [
                ret1 * 100.0,
                ret4 * 100.0,
                ret12 * 100.0,
                (rsi14 - 50.0) / 25.0,
                ema_gap,
                z20,
                np.clip(vol_surge - 1.0, -1.0, 3.0),
                np.full(n, carry_sign, dtype=float),
            ]
        )
        return {
            "c": c,
            "h": h,
            "l": l,
            "atr": atr14,
            "ema20": ema20,
            "ema50": ema50,
            "rsi14": rsi14,
            "ret4": ret4,
            "ret12": ret12,
            "z20": z20,
            "donch_hi": donch_hi,
            "donch_lo": donch_lo,
            "vol_surge": vol_surge,
            "X": X,
        }

    def _compute_oos_metrics(self, trade_rs: List[float], seed: int) -> Dict[str, float]:
        n_tr = len(trade_rs)
        if n_tr < 3:
            return {
                "oos_trades": n_tr,
                "oos_win_rate": 0.0,
                "oos_expectancy_r": 0.0,
                "oos_sharpe": 0.0,
                "oos_profit_factor": 1.0,
                "mc_95_max_dd_r": 0.0,
            }
        arr = np.array(trade_rs, dtype=float)
        win_rate = float(np.mean(arr > 0.0))
        exp_r = float(np.mean(arr))
        sd_r = float(np.std(arr, ddof=1))
        # Annualized OOS Sharpe proxy (~260 non-overlapping 4-bar H1 windows / year -> sqrt(180) conservative scaling)
        sharpe = (exp_r / max(sd_r, 1e-6)) * math.sqrt(min(n_tr * 3.0, 140.0))
        gross_win = float(np.sum(arr[arr > 0.0]))
        gross_loss = abs(float(np.sum(arr[arr < 0.0])))
        pf = gross_win / max(gross_loss, 0.05) if gross_win > 0 else 0.0

        # 300-path bootstrap Monte Carlo max drawdown in R-multiples
        rng = np.random.default_rng(seed)
        boot_idx = rng.integers(0, n_tr, size=(300, n_tr))
        paths = arr[boot_idx]
        eq = np.cumsum(paths, axis=1)
        peaks = np.maximum.accumulate(np.maximum(eq, 0.0), axis=1)
        dds = peaks - eq
        max_dds = np.max(dds, axis=1)
        mc_95_dd = float(np.percentile(max_dds, 95))

        return {
            "oos_trades": n_tr,
            "oos_win_rate": round(win_rate, 4),
            "oos_expectancy_r": round(exp_r, 4),
            "oos_sharpe": round(float(np.clip(sharpe, -4.5, 5.5)), 3),
            "oos_profit_factor": round(float(np.clip(pf, 0.0, 6.0)), 3),
            "mc_95_max_dd_r": round(mc_95_dd, 3),
        }

    def evaluate_pair(
        self, pair_data: Dict[str, Any], macro_profiles: Dict[str, Dict[str, Any]]
    ) -> Dict[str, Any]:
        df = pair_data["ohlcv"]["H1"]
        spread = float(pair_data["spread"])
        base, quote = str(pair_data["base"]), str(pair_data["quote"])
        rate_diff = float(macro_profiles[base]["policy_rate_pct"]) - float(macro_profiles[quote]["policy_rate_pct"])
        carry_sign = 1.0 if rate_diff > 0.25 else (-1.0 if rate_diff < -0.25 else 0.0)

        feats = self._build_causal_features(df, carry_sign)
        c = feats["c"]
        atr = feats["atr"]
        X = feats["X"]
        n = len(c)
        horizon = 4
        embargo = 5  # strictly > horizon so zero label overlap across train/test fold boundary!

        # 3 expanding purged walk-forward folds covering indices [75 .. n - horizon - 1]
        max_eval_idx = n - horizon - 1
        fold_edges = [75, 115, 155, max_eval_idx]
        oos_r_by_strat: Dict[str, List[float]] = {k: [] for k in self.ARCHETYPES}
        brier_losses: List[float] = []

        for f_i in range(len(fold_edges) - 1):
            test_start = fold_edges[f_i]
            test_end = fold_edges[f_i + 1]
            train_end = test_start - embargo
            if train_end <= 32 or test_end <= test_start:
                continue

            # Fit purged ML model strictly on [26 : train_end]
            X_tr = X[26:train_end]
            y_tr = (c[26 + horizon : train_end + horizon] > c[26:train_end]).astype(int)
            ml_ready = len(np.unique(y_tr)) >= 2 and len(y_tr) >= 20
            scaler = StandardScaler()
            clf: Optional[LogisticRegression] = None
            if ml_ready:
                X_tr_s = scaler.fit_transform(X_tr)
                clf = LogisticRegression(C=0.5, max_iter=200, solver="lbfgs")
                clf.fit(X_tr_s, y_tr)

            # Evaluate non-overlapping OOS bars in [test_start : test_end]
            for t in range(test_start, test_end, horizon):
                risk_1r = max(float(atr[t]), 3.0 * spread, 1e-8)
                fwd_diff = float(c[t + horizon] - c[t])
                up_actual = 1.0 if fwd_diff > 0 else 0.0

                # Causal signals at bar t
                s_trend = (
                    1
                    if (c[t] > feats["ema20"][t] and feats["ema20"][t] > feats["ema50"][t])
                    else (-1 if (c[t] < feats["ema20"][t] and feats["ema20"][t] < feats["ema50"][t]) else 0)
                )
                s_mom = (
                    1
                    if (feats["ret12"][t] > 0 and 52.0 <= feats["rsi14"][t] <= 76.0)
                    else (-1 if (feats["ret12"][t] < 0 and 24.0 <= feats["rsi14"][t] <= 48.0) else 0)
                )
                s_mr = 1 if feats["z20"][t] <= -1.45 else (-1 if feats["z20"][t] >= 1.45 else 0)
                s_brk = (
                    1
                    if (c[t] > feats["donch_hi"][t] and feats["vol_surge"][t] >= 1.05)
                    else (-1 if (c[t] < feats["donch_lo"][t] and feats["vol_surge"][t] >= 1.05) else 0)
                )
                s_carry = (
                    int(carry_sign)
                    if (carry_sign != 0.0 and carry_sign * (c[t] - feats["ema50"][t]) >= -0.6 * float(atr[t]))
                    else 0
                )
                s_ml = 0
                if clf is not None:
                    p_up = float(clf.predict_proba(scaler.transform(X[t : t + 1]))[0, 1])
                    brier_losses.append((p_up - up_actual) ** 2)
                    if p_up >= 0.545:
                        s_ml = 1
                    elif p_up <= 0.455:
                        s_ml = -1

                sig_map = {
                    "TREND_FOLLOWING": s_trend,
                    "MOMENTUM": s_mom,
                    "MEAN_REVERSION": s_mr,
                    "BREAKOUT": s_brk,
                    "CARRY": s_carry,
                    "PURGED_ML_LOGISTIC": s_ml,
                }
                for st_name, sig in sig_map.items():
                    if sig != 0:
                        # Include annualized carry accrual over 4 hours for CARRY / all positions
                        carry_pnl = float(sig) * (rate_diff / 100.0) * float(c[t]) * (4.0 / 8760.0)
                        net_r = float(np.clip((float(sig) * fwd_diff + carry_pnl - spread) / risk_1r, -4.0, 4.0))
                        oos_r_by_strat[st_name].append(net_r)

        # Compute current live causal signal at latest bar `n - 1`
        t_now = n - 1
        live_ml_sig = 0
        live_ml_prob_up = 0.50
        if max_eval_idx > 40:
            X_all = X[26 : n - embargo]
            y_all = (c[26 + horizon : n - embargo + horizon] > c[26 : n - embargo]).astype(int)
            if len(np.unique(y_all)) >= 2:
                sc_live = StandardScaler()
                clf_live = LogisticRegression(C=0.5, max_iter=200, solver="lbfgs")
                clf_live.fit(sc_live.fit_transform(X_all), y_all)
                live_ml_prob_up = float(clf_live.predict_proba(sc_live.transform(X[t_now : t_now + 1]))[0, 1])
                if live_ml_prob_up >= 0.54:
                    live_ml_sig = 1
                elif live_ml_prob_up <= 0.46:
                    live_ml_sig = -1

        live_signals: Dict[str, int] = {
            "TREND_FOLLOWING": (
                1
                if (c[t_now] > feats["ema20"][t_now] and feats["ema20"][t_now] > feats["ema50"][t_now])
                else (-1 if (c[t_now] < feats["ema20"][t_now] and feats["ema20"][t_now] < feats["ema50"][t_now]) else 0)
            ),
            "MOMENTUM": (
                1
                if (feats["ret12"][t_now] > 0 and 50.0 <= feats["rsi14"][t_now] <= 78.0)
                else (-1 if (feats["ret12"][t_now] < 0 and 22.0 <= feats["rsi14"][t_now] <= 50.0) else 0)
            ),
            "MEAN_REVERSION": 1 if feats["z20"][t_now] <= -1.35 else (-1 if feats["z20"][t_now] >= 1.35 else 0),
            "BREAKOUT": 1 if c[t_now] >= feats["donch_hi"][t_now] else (-1 if c[t_now] <= feats["donch_lo"][t_now] else 0),
            "CARRY": int(carry_sign),
            "PURGED_ML_LOGISTIC": live_ml_sig,
        }

        strat_reports: Dict[str, Dict[str, Any]] = {}
        best_strat = "TREND_FOLLOWING"
        best_rank_val = -999.0
        seed_base = sum(ord(ch) for ch in str(pair_data["pair"])) * 37

        for idx, st_name in enumerate(self.ARCHETYPES):
            m = self._compute_oos_metrics(oos_r_by_strat[st_name], seed=seed_base + idx)
            m["live_signal"] = int(live_signals[st_name])
            strat_reports[st_name] = m
            # Rank strategies by OOS expectancy & Sharpe, requiring >= 5 OOS trades
            elig_pen = 0.0 if m["oos_trades"] >= 5 else -1.5
            rank_val = (
                1.8 * float(m["oos_expectancy_r"])
                + 0.45 * float(m["oos_sharpe"])
                - 0.08 * float(m["mc_95_max_dd_r"])
                + elig_pen
            )
            if rank_val > best_rank_val:
                best_rank_val = rank_val
                best_strat = st_name

        best_m = strat_reports[best_strat]
        mean_brier = float(np.mean(brier_losses)) if brier_losses else 0.245
        # Reliability in [0.48, 0.94]: Brier < 0.25 beats coin-flip baseline
        brier_reliability = float(np.clip(0.74 + (0.25 - mean_brier) * 2.8, 0.48, 0.94))

        # Ensemble live score weighted strictly by positive OOS expectancy strategies
        weighted_num = 0.0
        weight_den = 0.0
        for st_name, m in strat_reports.items():
            w = max(0.0, float(m["oos_expectancy_r"]) + 0.12 * max(float(m["oos_sharpe"]), 0.0))
            if m["oos_trades"] >= 4 and w > 0.0:
                weighted_num += w * float(m["live_signal"])
                weight_den += w

        if weight_den > 1e-6:
            ens_dir = weighted_num / weight_den
            edge_scale = float(np.clip(0.35 + 0.95 * max(float(best_m["oos_expectancy_r"]), 0.0), 0.25, 0.95))
            score = float(np.clip(ens_dir * edge_scale, -0.92, 0.92))
        else:
            score = 0.0

        direction = _direction_from_score(score, 0.08)
        conf = float(
            np.clip(
                0.42 + 0.25 * max(float(best_m["oos_sharpe"]) / 2.0, 0.0) + 0.22 * abs(score),
                0.38,
                0.92,
            )
        )

        summary = (
            f"Best OOS Strategy={best_strat}: win={best_m['oos_win_rate']*100:.1f}%, "
            f"E[R]={best_m['oos_expectancy_r']:+.3f}R, Sharpe={best_m['oos_sharpe']:.2f}, "
            f"PF={best_m['oos_profit_factor']:.2f}, MC95 DD={best_m['mc_95_max_dd_r']:.2f}R."
        )
        return {
            "agent_id": self.AGENT_ID,
            "agent_name": self.AGENT_NAME,
            "direction": direction,
            "score": round(score, 4),
            "confidence": round(conf, 4),
            "summary": summary,
            "metrics": {
                "best_strategy": best_strat,
                "oos_trades": int(best_m["oos_trades"]),
                "oos_win_rate": float(best_m["oos_win_rate"]),
                "oos_expectancy_r": float(best_m["oos_expectancy_r"]),
                "oos_sharpe": float(best_m["oos_sharpe"]),
                "oos_profit_factor": float(best_m["oos_profit_factor"]),
                "mc_95_max_dd_r": float(best_m["mc_95_max_dd_r"]),
                "oos_brier_score": round(mean_brier, 4),
                "oos_brier_reliability": round(brier_reliability, 4),
                "ml_live_prob_up": round(live_ml_prob_up, 4),
                "strategies": strat_reports,
            },
        }


# ============================================================================
# 11. MarketRegimeAgent
# ============================================================================
class MarketRegimeAgent:
    """
    Classifies pair + global state into `primary_regime` (`TRENDING`, `RANGING`, `HIGH_VOLATILITY`,
    `LOW_VOLATILITY`, `RISK_ON`, `RISK_OFF`, `NEWS_DRIVEN`, `CENTRAL_BANK_DRIVEN`) + `volatility_regime`
    + `sentiment_regime` + `hurst_exponent` + `adx`.
    """

    AGENT_ID = "market_regime_agent"
    AGENT_NAME = "Market Regime, ADX & Hurst Classification Agent"

    def evaluate_pair(
        self,
        pair_data: Dict[str, Any],
        benchmarks: Dict[str, Dict[str, Any]],
        cb_opinion: Dict[str, Any],
        news_opinion: Dict[str, Any],
        tech_opinion: Dict[str, Any],
    ) -> Dict[str, Any]:
        df_h4 = pair_data["ohlcv"]["H4"]
        h = df_h4["high"].to_numpy(dtype=float)
        l = df_h4["low"].to_numpy(dtype=float)
        c = df_h4["close"].to_numpy(dtype=float)

        adx_val = _adx(h, l, c, 14)
        hurst_val = _hurst_exponent(pair_data["ohlcv"]["H1"]["close"].to_numpy(dtype=float))
        atr_s = _atr(h, l, c, 14)
        atr_pctile = float(np.mean(atr_s <= atr_s[-1])) if len(atr_s) > 5 else 0.50

        if atr_pctile >= 0.82:
            vol_regime = "HIGH_VOLATILITY"
        elif atr_pctile <= 0.22:
            vol_regime = "LOW_VOLATILITY"
        else:
            vol_regime = "NORMAL_VOLATILITY"

        vix_px = float(benchmarks.get("VIX", {}).get("price", 16.5))
        spx_r5 = float(benchmarks.get("SPX", {}).get("return_5d", 0.0))
        geo_stress = float(news_opinion["metrics"].get("geopolitical_stress_index", 0.25))
        if geo_stress >= 0.62 or vix_px >= 23.5:
            sent_regime = "RISK_OFF"
        elif vix_px <= 15.0 and spx_r5 >= 0.008:
            sent_regime = "RISK_ON"
        else:
            sent_regime = "NEUTRAL"

        min_to_news = int(news_opinion["metrics"].get("minutes_to_high_impact_event", 999))
        cb_tone_delta = abs(float(cb_opinion["metrics"].get("cb_tone_delta", 0.0)))

        if min_to_news <= 60:
            primary_regime = "NEWS_DRIVEN"
        elif sent_regime == "RISK_OFF" and geo_stress >= 0.68:
            primary_regime = "RISK_OFF"
        elif vol_regime == "HIGH_VOLATILITY" and adx_val < 26.0:
            primary_regime = "HIGH_VOLATILITY"
        elif adx_val >= 25.0 or hurst_val >= 0.56:
            primary_regime = "TRENDING"
        elif cb_tone_delta >= 0.88 and abs(float(cb_opinion["score"])) >= 0.55:
            primary_regime = "CENTRAL_BANK_DRIVEN"
        elif sent_regime == "RISK_ON" and ("AUD" in (pair_data["base"], pair_data["quote"]) or "NZD" in (pair_data["base"], pair_data["quote"])):
            primary_regime = "RISK_ON"
        elif vol_regime == "LOW_VOLATILITY" and adx_val < 19.0:
            primary_regime = "LOW_VOLATILITY"
        else:
            primary_regime = "RANGING"

        # Regime-aligned directional lean: follow technicals in TRENDING, fade extremes gently in RANGING
        tech_score = float(tech_opinion["score"])
        if primary_regime == "TRENDING":
            score = float(np.clip(0.65 * tech_score, -0.75, 0.75))
        elif primary_regime in ("CENTRAL_BANK_DRIVEN",):
            score = float(np.clip(0.65 * float(cb_opinion["score"]), -0.75, 0.75))
        elif primary_regime in ("RISK_OFF", "NEWS_DRIVEN"):
            score = float(np.clip(0.55 * float(news_opinion["score"]), -0.65, 0.65))
        else:
            score = float(np.clip(0.25 * tech_score, -0.35, 0.35))

        direction = _direction_from_score(score, 0.09)
        conf = float(np.clip(0.54 + 0.30 * abs(hurst_val - 0.50) * 2.0 + 0.12 * (adx_val / 45.0), 0.48, 0.90))

        summary = (
            f"Primary Regime={primary_regime} | Volatility={vol_regime} (ATR pctile {atr_pctile*100:.0f}%) | "
            f"Sentiment={sent_regime} | ADX={adx_val:.1f}, Hurst={hurst_val:.3f}."
        )
        return {
            "agent_id": self.AGENT_ID,
            "agent_name": self.AGENT_NAME,
            "direction": direction,
            "score": round(score, 4),
            "confidence": round(conf, 4),
            "summary": summary,
            "metrics": {
                "primary_regime": primary_regime,
                "volatility_regime": vol_regime,
                "sentiment_regime": sent_regime,
                "adx": round(adx_val, 2),
                "hurst_exponent": round(hurst_val, 4),
                "atr_percentile": round(atr_pctile, 3),
            },
        }


# ============================================================================
# 12. ChiefForexIntelligenceEngine
# ============================================================================
class ChiefForexIntelligenceEngine:
    """
    Master institutional synthesizer combining all specialized Forex agents into:
    - Full 8-currency G10 strength leaderboard (`#1` to `#8`)
    - Per-pair multi-pillar consensus, disagreement score, and independent bullish/bearish pillars
    - Calibrated 3-class probabilities (`bullish_prob`, `bearish_prob`, `neutral_prob` summing to 1.0)
      across `1H`, `4H`, `1D`, and `1W` with volatility, S/R levels, catalysts, and invalidation
    - Ranked 11-pair conviction table (`pair_rankings`) and 60-bar multi-TF `charts_by_pair`.
    """

    def __init__(self) -> None:
        self.data_agent = DataCollectionAgent()
        self.macro_agent = MacroAgent()
        self.cb_agent = CentralBankAgent()
        self.news_agent = NewsGeopoliticalAgent()
        self.strength_agent = CurrencyStrengthAgent()
        self.tech_agent = TechnicalAgent()
        self.candle_agent = CandlePatternResearchAgent()
        self.volume_agent = VolumeLiquidityAgent()
        self.sentiment_agent = SentimentPositioningAgent()
        self.quant_agent = QuantBacktestingAgent()
        self.regime_agent = MarketRegimeAgent()

    @staticmethod
    def _calibrated_probabilities(
        horizon_score: float, disagreement: float, brier_reliability: float
    ) -> Tuple[float, float, float, str]:
        """
        Temperature-scaled 3-class softmax shrunk by disagreement & OOS Brier reliability,
        strictly rounded to 4 decimals and guaranteed to sum to 1.0!
        """
        s = float(np.clip(horizon_score, -1.0, 1.0))
        d = float(np.clip(disagreement, 0.0, 1.0))
        r = float(np.clip(brier_reliability, 0.45, 0.95))

        beta = 2.65 * r * (1.0 - 0.52 * d)
        z_bull = beta * s
        z_bear = -beta * s
        z_neut = 0.22 + 1.15 * d - 1.42 * abs(s)

        z = np.array([z_bull, z_bear, z_neut], dtype=float)
        z = z - np.max(z)
        probs = np.exp(z) / np.sum(np.exp(z))

        # Shrink gently toward uniform prior by calibration uncertainty
        shrink = 0.22 * (1.0 - r)
        probs = (1.0 - shrink) * probs + shrink * (1.0 / 3.0)
        probs = np.clip(probs, 0.02, 0.92)
        probs = probs / np.sum(probs)

        p_bull = round(float(probs[0]), 4)
        p_bear = round(float(probs[1]), 4)
        p_neut = round(1.0 - p_bull - p_bear, 4)

        # Guarantee non-negative bounds and exact 1.0000 sum
        arr_r = [max(0.0001, p_bull), max(0.0001, p_bear), max(0.0001, p_neut)]
        residual = round(1.0 - sum(arr_r), 4)
        max_idx = int(np.argmax(arr_r))
        arr_r[max_idx] = round(arr_r[max_idx] + residual, 4)
        p_bull, p_bear, p_neut = arr_r[0], arr_r[1], arr_r[2]

        if p_bull > max(p_bear, p_neut):
            dom_dir = "BULLISH"
        elif p_bear > max(p_bull, p_neut):
            dom_dir = "BEARISH"
        else:
            dom_dir = "NEUTRAL"
        return p_bull, p_bear, p_neut, dom_dir

    @staticmethod
    def _pack_candles(df: pd.DataFrame, decimals: int, max_bars: int = 60) -> List[Dict[str, Any]]:
        if df is None or df.empty:
            return []
        tail = df.iloc[-max_bars:]
        out: List[Dict[str, Any]] = []
        for _, row in tail.iterrows():
            out.append(
                {
                    "t": str(row["timestamp"]),
                    "o": round(float(row["open"]), decimals),
                    "h": round(float(row["high"]), decimals),
                    "l": round(float(row["low"]), decimals),
                    "c": round(float(row["close"]), decimals),
                    "v": round(float(row["volume"]), 1),
                }
            )
        return out

    def _build_horizon_forecasts(
        self,
        pair_data: Dict[str, Any],
        opinions_map: Dict[str, Dict[str, Any]],
        disagreement: float,
        brier_rel: float,
    ) -> Dict[str, Dict[str, Any]]:
        dec = int(pair_data["decimals"])
        pip = float(pair_data["pip_size"])
        mid = float(pair_data["mid"])
        base, quote = str(pair_data["base"]), str(pair_data["quote"])

        tech_m = opinions_map["tech"]["metrics"]
        tf_s = tech_m["tf_scores"]
        atr_map = tech_m["atr"]

        s_macro = float(opinions_map["macro"]["score"])
        s_cb = float(opinions_map["cb"]["score"])
        s_news = float(opinions_map["news"]["score"])
        s_str = float(opinions_map["strength"]["score"])
        s_candle = float(opinions_map["candle"]["score"])
        s_vol = float(opinions_map["volume"]["score"])
        s_sent = float(opinions_map["sentiment"]["score"])
        s_quant = float(opinions_map["quant"]["score"])

        horizon_scores = {
            "1H": (
                0.30 * float(tf_s["H1"])
                + 0.18 * s_candle
                + 0.16 * s_vol
                + 0.16 * s_quant
                + 0.12 * s_news
                + 0.08 * s_str
            ),
            "4H": (
                0.26 * float(tf_s["H4"])
                + 0.20 * s_quant
                + 0.18 * s_str
                + 0.12 * s_cb
                + 0.10 * s_candle
                + 0.08 * s_news
                + 0.06 * s_vol
            ),
            "1D": (
                0.24 * float(tf_s["D1"])
                + 0.22 * s_str
                + 0.20 * s_cb
                + 0.16 * s_macro
                + 0.10 * s_sent
                + 0.08 * s_quant
            ),
            "1W": (
                0.28 * s_macro
                + 0.26 * s_cb
                + 0.22 * float(tf_s["W1"])
                + 0.14 * s_sent
                + 0.10 * s_str
            ),
        }

        tf_key_map = {"1H": "H1", "4H": "H4", "1D": "D1", "1W": "W1"}
        vol_mult_map = {"1H": 1.05, "4H": 1.15, "1D": 1.10, "1W": 1.15}

        forecasts: Dict[str, Dict[str, Any]] = {}
        for hz in ("1H", "4H", "1D", "1W"):
            h_sc = float(np.clip(horizon_scores[hz], -1.0, 1.0))
            p_bull, p_bear, p_neut, dom_dir = self._calibrated_probabilities(h_sc, disagreement, brier_rel)
            tf_k = tf_key_map[hz]
            raw_atr = max(float(atr_map.get(tf_k, 0.0)), pip * 8.0)
            exp_move = raw_atr * vol_mult_map[hz]
            exp_vol_pips = round(exp_move / pip, 1)
            exp_vol_pct = round((exp_move / max(mid, 1e-8)) * 100.0, 4)

            if hz in ("1H", "4H"):
                s1 = float(tech_m["support_1"]) if hz == "4H" else round(max(float(tech_m["support_1"]), mid - 1.15 * exp_move), dec)
                s2 = float(tech_m["support_2"]) if hz == "4H" else round(s1 - 1.10 * exp_move, dec)
                r1 = float(tech_m["resistance_1"]) if hz == "4H" else round(min(float(tech_m["resistance_1"]), mid + 1.15 * exp_move), dec)
                r2 = float(tech_m["resistance_2"]) if hz == "4H" else round(r1 + 1.10 * exp_move, dec)
            else:
                s1 = round(mid - 0.95 * exp_move, dec)
                s2 = round(mid - 1.85 * exp_move, dec)
                r1 = round(mid + 0.95 * exp_move, dec)
                r2 = round(mid + 1.85 * exp_move, dec)

            # Ensure strict ordering around mid
            s1 = round(min(s1, mid - 3.0 * pip), dec)
            s2 = round(min(s2, s1 - 4.0 * pip), dec)
            r1 = round(max(r1, mid + 3.0 * pip), dec)
            r2 = round(max(r2, r1 + 4.0 * pip), dec)

            catalysts = [
                f"{opinions_map['cb']['metrics']['base_central_bank']} vs {opinions_map['cb']['metrics']['quote_central_bank']} carry ({opinions_map['cb']['metrics']['policy_rate_carry_pct']:+.2f}%)",
                f"Currency Strength #{opinions_map['strength']['metrics']['base_rank']} {base} vs #{opinions_map['strength']['metrics']['quote_rank']} {quote}",
                f"{tf_k} technical structure ({tech_m['tf_trends'][tf_k]}) & OOS {opinions_map['quant']['metrics']['best_strategy']}",
            ]
            if dom_dir == "BULLISH":
                invalidation = f"Sustained {tf_k} close below support {s1} or hawkish {quote} policy surprise."
            elif dom_dir == "BEARISH":
                invalidation = f"Sustained {tf_k} close above resistance {r1} or hawkish {base} policy surprise."
            else:
                invalidation = f"Breakout outside [{s1}, {r1}] range accompanied by >1.25x tick-volume surge."

            conf = float(
                np.clip(
                    (max(p_bull, p_bear, p_neut) - 0.3333) * 1.45 * (1.0 - 0.35 * disagreement) + 0.35,
                    0.25,
                    0.94,
                )
            )
            forecasts[hz] = {
                "horizon": hz,
                "direction": dom_dir,
                "bullish_prob": p_bull,
                "bearish_prob": p_bear,
                "neutral_prob": p_neut,
                "confidence": round(conf, 4),
                "horizon_score": round(h_sc, 4),
                "expected_volatility_pips": exp_vol_pips,
                "expected_volatility_pct": exp_vol_pct,
                "support_levels": [s1, s2],
                "resistance_levels": [r1, r2],
                "catalysts": catalysts,
                "invalidation": invalidation,
            }

        return forecasts

    def analyze_universe(self, universe: Dict[str, Any]) -> Dict[str, Any]:
        """Run all 12 institutional Forex agents across all 8 currencies & 11 pairs."""
        sources_health = universe.get("data_sources_health", [])
        macro_profiles = universe["macro_profiles"]
        benchmarks = universe["benchmarks"]
        cot_positioning = universe["cot_positioning"]
        economic_calendar = universe["economic_calendar"]
        news_wire = universe["news_wire"]
        session = str(universe.get("session", "LONDON"))

        # Step 1: Cross-sectional G8 Currency Strength Ranking (#1 to #8)
        currency_rankings, strength_by_ccy = self.strength_agent.rank_currencies(universe)

        pairs_intel: Dict[str, Dict[str, Any]] = {}
        pair_rankings: List[Dict[str, Any]] = []
        charts_by_pair: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}

        for pair_name in FOREX_PAIRS:
            p_data = universe["pairs"][pair_name]
            dec = int(p_data["decimals"])

            op_data = self.data_agent.evaluate_pair(p_data, sources_health)
            op_macro = self.macro_agent.evaluate_pair(p_data, macro_profiles, benchmarks)
            op_cb = self.cb_agent.evaluate_pair(p_data, macro_profiles, economic_calendar)
            op_news = self.news_agent.evaluate_pair(p_data, macro_profiles, news_wire, benchmarks, economic_calendar)
            op_strength = self.strength_agent.evaluate_pair(p_data, strength_by_ccy)
            op_tech = self.tech_agent.evaluate_pair(p_data)
            op_candle = self.candle_agent.evaluate_pair(p_data)
            op_volume = self.volume_agent.evaluate_pair(p_data, cot_positioning, session)
            op_sentiment = self.sentiment_agent.evaluate_pair(p_data, cot_positioning)
            op_quant = self.quant_agent.evaluate_pair(p_data, macro_profiles)
            op_regime = self.regime_agent.evaluate_pair(p_data, benchmarks, op_cb, op_news, op_tech)

            agent_opinions = [
                op_data,
                op_macro,
                op_cb,
                op_news,
                op_strength,
                op_tech,
                op_candle,
                op_volume,
                op_sentiment,
                op_quant,
                op_regime,
            ]

            primary_regime = str(op_regime["metrics"]["primary_regime"])
            # Dynamic regime-aware weights across directional agents
            weights = {
                "macro": 0.14,
                "cb": 0.16,
                "news": 0.08,
                "strength": 0.18,
                "tech": 0.18,
                "candle": 0.05,
                "volume": 0.05,
                "sentiment": 0.06,
                "quant": 0.10,
            }
            if primary_regime == "TRENDING":
                weights.update({"tech": 0.24, "strength": 0.22, "quant": 0.14, "sentiment": 0.04, "news": 0.06})
            elif primary_regime == "RANGING":
                weights.update({"tech": 0.14, "sentiment": 0.12, "quant": 0.16, "candle": 0.08})
            elif primary_regime in ("CENTRAL_BANK_DRIVEN",):
                weights.update({"cb": 0.26, "macro": 0.18, "strength": 0.18})
            elif primary_regime in ("NEWS_DRIVEN", "RISK_OFF"):
                weights.update({"news": 0.22, "sentiment": 0.10, "tech": 0.14})

            op_map = {
                "data": op_data,
                "macro": op_macro,
                "cb": op_cb,
                "news": op_news,
                "strength": op_strength,
                "tech": op_tech,
                "candle": op_candle,
                "volume": op_volume,
                "sentiment": op_sentiment,
                "quant": op_quant,
                "regime": op_regime,
            }

            w_num = 0.0
            w_den = 0.0
            active_scores: List[float] = []
            for k, w in weights.items():
                sc = float(op_map[k]["score"])
                cf = float(op_map[k]["confidence"])
                w_num += w * cf * sc
                w_den += w * cf
                if abs(sc) > 0.05:
                    active_scores.append(sc)

            composite_score = float(np.clip(w_num / max(w_den, 1e-8), -0.96, 0.96))

            # Disagreement score [0, 1]: measures conflicting directional mass + score dispersion
            pos_mass = sum(s for s in active_scores if s > 0)
            neg_mass = sum(-s for s in active_scores if s < 0)
            tot_mass = pos_mass + neg_mass
            conflict_ratio = (2.0 * min(pos_mass, neg_mass) / tot_mass) if tot_mass > 1e-6 else 0.5
            dispersion = float(np.std(active_scores)) if len(active_scores) >= 2 else 0.25
            disagreement = float(np.clip(0.65 * conflict_ratio + 0.35 * min(dispersion / 0.55, 1.0), 0.02, 0.96))

            # Independent analytical pillars (7 orthogonal institutional dimensions)
            pillar_defs = {
                "MACRO_FUNDAMENTALS": float(op_macro["score"]),
                "CENTRAL_BANK_POLICY": float(op_cb["score"]),
                "CURRENCY_STRENGTH": float(op_strength["score"]),
                "TECHNICAL_STRUCTURE": float(op_tech["score"]),
                "QUANT_OOS_BACKTEST": float(op_quant["score"]),
                "VOLUME_COT_SENTIMENT": 0.5 * float(op_volume["score"]) + 0.5 * float(op_sentiment["score"]),
                "NEWS_OR_VALIDATED_CANDLE": (
                    float(op_candle["score"])
                    if bool(op_candle["metrics"]["statistically_validated"])
                    else float(op_news["score"])
                ),
            }
            bull_pillars = [p_nm for p_nm, p_sc in pillar_defs.items() if p_sc >= 0.10]
            bear_pillars = [p_nm for p_nm, p_sc in pillar_defs.items() if p_sc <= -0.10]

            brier_rel = float(op_quant["metrics"]["oos_brier_reliability"])
            forecasts = self._build_horizon_forecasts(p_data, op_map, disagreement, brier_rel)

            # Primary tactical alignment anchored to 4H / composite consensus
            primary_dir = forecasts["4H"]["direction"]
            if primary_dir == "NEUTRAL" and abs(composite_score) >= 0.16:
                primary_dir = "BULLISH" if composite_score > 0 else "BEARISH"

            data_q = float(op_data["metrics"]["data_quality_score"])
            confidence = float(
                np.clip(
                    (0.38 + 0.48 * abs(composite_score)) * (1.0 - 0.38 * disagreement) * data_q,
                    0.20,
                    0.94,
                )
            )

            # Chief synthesis opinion appended as #12 in agent_opinions for complete transparency
            chief_summary = (
                f"Consensus {primary_dir} (score={composite_score:+.3f}, conf={confidence:.2f}, "
                f"disagreement={disagreement:.2f}) | Pillars: {len(bull_pillars)} Bull vs {len(bear_pillars)} Bear | "
                f"Regime={primary_regime}."
            )
            agent_opinions_with_chief = list(agent_opinions) + [
                {
                    "agent_id": "chief_forex_intelligence_engine",
                    "agent_name": "Chief Forex Quantitative Intelligence Engine",
                    "direction": primary_dir,
                    "score": round(composite_score, 4),
                    "confidence": round(confidence, 4),
                    "summary": chief_summary,
                    "metrics": {
                        "disagreement_score": round(disagreement, 4),
                        "bullish_pillars": bull_pillars,
                        "bearish_pillars": bear_pillars,
                    },
                }
            ]

            oos_sharpe = float(op_quant["metrics"]["oos_sharpe"])
            oos_exp_r = float(op_quant["metrics"]["oos_expectancy_r"])
            dom_pillar_cnt = len(bull_pillars) if composite_score >= 0 else len(bear_pillars)
            spread_pen = max(0.0, float(op_data["metrics"]["spread_ratio"]) - 1.2) * 6.0

            conviction_score = float(
                np.clip(
                    100.0
                    * (
                        0.42 * abs(composite_score)
                        + 0.22 * confidence
                        + 0.16 * (1.0 - disagreement)
                        + 0.12 * np.clip(oos_sharpe / 2.5, -0.2, 1.0)
                        + 0.08 * (dom_pillar_cnt / 7.0)
                    )
                    - spread_pen,
                    0.0,
                    99.0,
                )
            )

            min_to_event = int(op_news["metrics"]["minutes_to_high_impact_event"])
            pair_events = [
                ev
                for ev in economic_calendar
                if ev.get("currency") in (p_data["base"], p_data["quote"])
            ]

            pair_bundle = {
                "pair": pair_name,
                "epic": p_data["epic"],
                "base": p_data["base"],
                "quote": p_data["quote"],
                "bid": p_data["bid"],
                "ask": p_data["ask"],
                "mid": p_data["mid"],
                "spread": p_data["spread"],
                "spread_pips": p_data["spread_pips"],
                "typical_spread": p_data["typical_spread"],
                "typical_spread_pips": p_data["typical_spread_pips"],
                "pip_size": p_data["pip_size"],
                "decimals": dec,
                "market_status": p_data["market_status"],
                "dealing_rules": p_data["dealing_rules"],
                "direction": primary_dir,
                "composite_score": round(composite_score, 4),
                "confidence": round(confidence, 4),
                "conviction_score": round(conviction_score, 2),
                "disagreement_score": round(disagreement, 4),
                "independent_bullish_pillars": bull_pillars,
                "independent_bearish_pillars": bear_pillars,
                "independent_bullish_pillar_count": len(bull_pillars),
                "independent_bearish_pillar_count": len(bear_pillars),
                "regime": op_regime["metrics"],
                "technical_levels": {
                    "support_1": op_tech["metrics"]["support_1"],
                    "support_2": op_tech["metrics"]["support_2"],
                    "resistance_1": op_tech["metrics"]["resistance_1"],
                    "resistance_2": op_tech["metrics"]["resistance_2"],
                    "atr": op_tech["metrics"]["atr"],
                    "atr_pips": op_tech["metrics"]["atr_pips"],
                    "structure": op_tech["metrics"]["structure"],
                    "breakout_state": op_tech["metrics"]["breakout_state"],
                    "liquidity_sweep": op_tech["metrics"]["liquidity_sweep"],
                },
                "macro_differential": {
                    "policy_rate_carry_pct": op_cb["metrics"]["policy_rate_carry_pct"],
                    "expected_12m_rate_diff_bps": op_cb["metrics"]["expected_12m_rate_diff_bps"],
                    "cb_tone_delta": op_cb["metrics"]["cb_tone_delta"],
                    "real_yield_10y_diff_pct": op_macro["metrics"]["real_yield_10y_diff_pct"],
                    "strength_differential": op_strength["metrics"]["strength_differential"],
                    "cot_z_differential": op_sentiment["metrics"]["cot_z_differential"],
                },
                "quant_backtest": op_quant["metrics"],
                "candle_research": op_candle["metrics"],
                "volume_liquidity": op_volume["metrics"],
                "sentiment_positioning": op_sentiment["metrics"],
                "data_audit": op_data["metrics"],
                "event_risk": {
                    "minutes_to_high_impact": min_to_event,
                    "imminent_high_impact": bool(min_to_event <= 45),
                    "events": pair_events,
                },
                "forecasts": forecasts,
                "agent_opinions": agent_opinions_with_chief,
                "rationale": chief_summary,
            }
            pairs_intel[pair_name] = pair_bundle

            pair_rankings.append(
                {
                    "pair": pair_name,
                    "epic": p_data["epic"],
                    "base": p_data["base"],
                    "quote": p_data["quote"],
                    "mid": p_data["mid"],
                    "spread_pips": p_data["spread_pips"],
                    "direction": primary_dir,
                    "composite_score": round(composite_score, 4),
                    "confidence": round(confidence, 4),
                    "conviction_score": round(conviction_score, 2),
                    "disagreement_score": round(disagreement, 4),
                    "primary_regime": primary_regime,
                    "best_strategy": op_quant["metrics"]["best_strategy"],
                    "oos_expectancy_r": oos_exp_r,
                    "oos_sharpe": oos_sharpe,
                    "bullish_pillars": len(bull_pillars),
                    "bearish_pillars": len(bear_pillars),
                    "atr_h4_pips": op_tech["metrics"]["atr_pips"]["H4"],
                    "forecasts": forecasts,
                    "summary": chief_summary,
                }
            )

            charts_by_pair[pair_name] = {
                tf: self._pack_candles(p_data["ohlcv"][tf], decimals=dec, max_bars=60)
                for tf in ("H1", "H4", "D1", "W1")
            }

        pair_rankings.sort(key=lambda r: float(r["conviction_score"]), reverse=True)
        for rk_i, row in enumerate(pair_rankings, start=1):
            row["rank"] = rk_i
            pairs_intel[row["pair"]]["conviction_rank"] = rk_i

        # Global cross-asset regime summary
        regime_counts: Dict[str, int] = {}
        for p_b in pairs_intel.values():
            pr = str(p_b["regime"]["primary_regime"])
            regime_counts[pr] = regime_counts.get(pr, 0) + 1
        dominant_global_regime = max(regime_counts.items(), key=lambda kv: kv[1])[0]

        bench_summary = {
            k: {
                "epic": v["epic"],
                "price": v["price"],
                "bid": v["bid"],
                "ask": v["ask"],
                "market_status": v.get("market_status", "TRADEABLE"),
                "return_1h": round(float(v.get("return_1h", 0.0)), 5),
                "return_1d": round(float(v.get("return_1d", 0.0)), 5),
                "return_5d": round(float(v.get("return_5d", 0.0)), 5),
                "return_20d": round(float(v.get("return_20d", 0.0)), 5),
            }
            for k, v in benchmarks.items()
        }

        global_regime = {
            "primary_regime": dominant_global_regime,
            "regime_distribution": regime_counts,
            "session": session,
            "vix_level": bench_summary["VIX"]["price"],
            "dxy_level": bench_summary["DXY"]["price"],
            "gold_price": bench_summary["GOLD"]["price"],
            "oil_price": bench_summary["OIL"]["price"],
            "copper_price": bench_summary["COPPER"]["price"],
            "spx_level": bench_summary["SPX"]["price"],
            "geopolitical_risk_index": news_wire.get("geopolitical_risk_index", 0.25),
            "strongest_currency": currency_rankings[0]["currency"],
            "weakest_currency": currency_rankings[-1]["currency"],
            "top_conviction_pair": pair_rankings[0]["pair"],
        }

        return _sanitize_json(
            {
                "timestamp": universe["timestamp"],
                "mode": universe["mode"],
                "session": session,
                "api_latency_ms": universe.get("api_latency_ms", 0.0),
                "account_summary": universe.get("account_summary", {}),
                "global_regime": global_regime,
                "currency_strength": currency_rankings,
                "currency_strength_by_ccy": strength_by_ccy,
                "pair_rankings": pair_rankings,
                "pairs": pairs_intel,
                "charts_by_pair": charts_by_pair,
                "benchmarks": bench_summary,
                "macro_profiles": macro_profiles,
                "cot_positioning": cot_positioning,
                "economic_calendar": economic_calendar,
                "news_wire": news_wire,
                "data_sources_health": sources_health,
            }
        )
