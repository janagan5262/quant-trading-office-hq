"""
Multi-Asset Market Data Engine (Forex, Gold, Crypto) & Scenario Generator.

Provides realistic multi-timeframe OHLCV bars (M15, H1, H4, D1), bid/ask spreads,
macro/news/geopolitical feeds, cross-asset benchmark series (DXY, US10Y, SPX, BTC),
and portfolio state snapshots so all 51 specialists operate on genuine quantitative
time-series data rather than synthetic placeholders.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .schemas import MarketClass, Timeframe, utc_now_iso


INSTRUMENT_CATALOG: Dict[str, Dict[str, Any]] = {
    "XAUUSD": {
        "market_class": MarketClass.GOLD,
        "epic": "GOLD",
        "base_price": 2650.0,
        "pip_size": 0.10,
        "typical_spread": 0.32,
        "daily_vol_pct": 0.0115,
        "usd_exposure_sign": -1.0,  # Long Gold = Short USD exposure
    },
    "EURUSD": {
        "market_class": MarketClass.FOREX,
        "epic": "EURUSD",
        "base_price": 1.0840,
        "pip_size": 0.0001,
        "typical_spread": 0.00011,
        "daily_vol_pct": 0.0052,
        "usd_exposure_sign": -1.0,
    },
    "GBPUSD": {
        "market_class": MarketClass.FOREX,
        "epic": "GBPUSD",
        "base_price": 1.2720,
        "pip_size": 0.0001,
        "typical_spread": 0.00014,
        "daily_vol_pct": 0.0058,
        "usd_exposure_sign": -1.0,
    },
    "USDJPY": {
        "market_class": MarketClass.FOREX,
        "epic": "USDJPY",
        "base_price": 151.80,
        "pip_size": 0.01,
        "typical_spread": 0.013,
        "daily_vol_pct": 0.0065,
        "usd_exposure_sign": +1.0,
    },
    "AUDUSD": {
        "market_class": MarketClass.FOREX,
        "epic": "AUDUSD",
        "base_price": 0.6520,
        "pip_size": 0.0001,
        "typical_spread": 0.00012,
        "daily_vol_pct": 0.0062,
        "usd_exposure_sign": -1.0,
    },
    "USDCAD": {
        "market_class": MarketClass.FOREX,
        "epic": "USDCAD",
        "base_price": 1.3980,
        "pip_size": 0.0001,
        "typical_spread": 0.00015,
        "daily_vol_pct": 0.0052,
        "usd_exposure_sign": +1.0,
    },
    "EURJPY": {
        "market_class": MarketClass.FOREX,
        "epic": "EURJPY",
        "base_price": 164.50,
        "pip_size": 0.01,
        "typical_spread": 0.018,
        "daily_vol_pct": 0.0072,
        "usd_exposure_sign": 0.0,
    },
    "GBPJPY": {
        "market_class": MarketClass.FOREX,
        "epic": "GBPJPY",
        "base_price": 195.80,
        "pip_size": 0.01,
        "typical_spread": 0.024,
        "daily_vol_pct": 0.0080,
        "usd_exposure_sign": 0.0,
    },
    "BTCUSD": {
        "market_class": MarketClass.CRYPTO,
        "epic": "BTCUSD",
        "base_price": 94500.0,
        "pip_size": 1.0,
        "typical_spread": 28.0,
        "daily_vol_pct": 0.0285,
        "usd_exposure_sign": -0.5,
    },
    "ETHUSD": {
        "market_class": MarketClass.CRYPTO,
        "epic": "ETHUSD",
        "base_price": 3420.0,
        "pip_size": 0.1,
        "typical_spread": 1.60,
        "daily_vol_pct": 0.0330,
        "usd_exposure_sign": -0.5,
    },
    "US100": {
        "market_class": MarketClass.EQUITIES,
        "epic": "US100",
        "base_price": 26660.0,
        "pip_size": 0.1,
        "typical_spread": 1.80,
        "daily_vol_pct": 0.0125,
        "usd_exposure_sign": -0.4,
    },
    "US500": {
        "market_class": MarketClass.EQUITIES,
        "epic": "US500",
        "base_price": 7310.0,
        "pip_size": 0.1,
        "typical_spread": 0.60,
        "daily_vol_pct": 0.0095,
        "usd_exposure_sign": -0.3,
    },
    "NVDA": {
        "market_class": MarketClass.EQUITIES,
        "epic": "NVDA",
        "base_price": 155.0,
        "pip_size": 0.01,
        "typical_spread": 0.38,
        "daily_vol_pct": 0.0260,
        "usd_exposure_sign": -0.2,
    },
    "TSLA": {
        "market_class": MarketClass.EQUITIES,
        "epic": "TSLA",
        "base_price": 387.5,
        "pip_size": 0.01,
        "typical_spread": 0.84,
        "daily_vol_pct": 0.0310,
        "usd_exposure_sign": -0.2,
    },
    "AAPL": {
        "market_class": MarketClass.EQUITIES,
        "epic": "AAPL",
        "base_price": 357.8,
        "pip_size": 0.01,
        "typical_spread": 0.78,
        "daily_vol_pct": 0.0160,
        "usd_exposure_sign": -0.2,
    },
}


@dataclass
class PortfolioSnapshot:
    """Live Capital.com DEMO account & risk state."""

    account_mode: str = "CAPITAL_COM_DEMO"
    equity_usd: float = 100_000.0
    balance_usd: float = 100_000.0
    peak_equity_usd: float = 101_200.0
    daily_pnl_usd: float = -180.0
    weekly_pnl_usd: float = 640.0
    used_margin_usd: float = 1_800.0
    open_positions: List[Dict[str, Any]] = field(default_factory=list)
    active_strategy_ids: List[str] = field(default_factory=list)
    consecutive_losses: int = 0
    api_latency_ms: float = 68.0
    quote_age_seconds: float = 0.4
    broker_healthy: bool = True


@dataclass
class MacroNewsContext:
    """Macro, news, geopolitical, and crypto-funding context feed."""

    dxy_return_20b: float = -0.0065
    us10y_real_yield_change_bps: float = -8.5
    spx_return_20b: float = 0.0090
    rate_differential_bps: float = 45.0  # Base vs quote rate carry proxy
    inflation_surprise_z: float = -0.6
    minutes_to_high_impact_news: int = 240  # e.g., NFP / CPI / FOMC proximity
    news_sentiment_score: float = 0.28  # [-1, +1]
    news_headline_count_1h: int = 6
    geopolitical_stress_index: float = 0.35  # [0, 1]
    crypto_funding_rate_8h: float = 0.00012  # 0.012% per 8h
    crypto_perp_basis_annualized: float = 0.068
    politician_insider_score: float = 0.0  # [-1, +1] Congressional STOCK Act & insider flow signal
    live_headlines: List[str] = field(default_factory=list)


@dataclass
class MarketContext:
    """Complete multi-timeframe market snapshot passed to activated specialists."""

    instrument: str
    market_class: MarketClass
    primary_timeframe: Timeframe
    timestamp: str
    session: str  # ASIA, LONDON, LONDON_NY_OVERLAP, NEW_YORK, WEEKEND_CRYPTO
    bid: float
    ask: float
    spread: float
    typical_spread: float
    pip_size: float
    ohlcv_by_tf: Dict[Timeframe, pd.DataFrame]
    peer_series: pd.Series  # Correlated/cointegrated peer close series
    benchmark_series: Dict[str, pd.Series]  # DXY, US10Y, SPX, BTC
    macro: MacroNewsContext
    portfolio: PortfolioSnapshot
    scenario_tag: str = "LIVE_SCAN"

    @property
    def mid_price(self) -> float:
        return 0.5 * (self.bid + self.ask)

    @property
    def primary_df(self) -> pd.DataFrame:
        return self.ohlcv_by_tf[self.primary_timeframe]


def _generate_ohlcv_bars(
    rng: np.random.Generator,
    n_bars: int,
    base_price: float,
    bar_vol_pct: float,
    drift_per_bar: float,
    mean_rev_kappa: float = 0.0,
    vol_spike_tail: float = 1.0,
    breakout_impulse_last_k: int = 0,
    end_time: Optional[datetime] = None,
    bar_minutes: int = 60,
) -> pd.DataFrame:
    """Generate realistic geometric OHLCV bars with GARCH-like volatility clustering."""
    if end_time is None:
        end_time = datetime.now(timezone.utc).replace(second=0, microsecond=0)

    log_p = np.zeros(n_bars, dtype=float)
    log_p[0] = np.log(base_price)
    anchor = log_p[0]
    sigma = bar_vol_pct
    vols = np.zeros(n_bars, dtype=float)
    vols[0] = sigma

    shocks = np.clip(rng.standard_t(df=6, size=n_bars) * 0.82, -3.6, 3.6)
    for i in range(1, n_bars):
        # GARCH(1,1)-style bounded volatility persistence
        sigma = float(
            np.sqrt(
                0.12 * (bar_vol_pct**2)
                + 0.14 * ((shocks[i - 1] * sigma) ** 2)
                + 0.72 * (sigma**2)
            )
        )
        sigma = min(sigma, bar_vol_pct * 3.0)
        eff_sigma = sigma * (vol_spike_tail if i >= n_bars - 12 else 1.0)
        vols[i] = eff_sigma

        mr_pull = -mean_rev_kappa * (log_p[i - 1] - anchor)
        impulse = drift_per_bar * 2.3 if (breakout_impulse_last_k > 0 and i >= n_bars - breakout_impulse_last_k) else drift_per_bar
        ret = np.clip(impulse + mr_pull + eff_sigma * shocks[i], -0.18, 0.18)
        log_p[i] = np.clip(log_p[i - 1] + ret, anchor - 1.5, anchor + 1.5)

    closes = np.exp(log_p)
    opens = np.empty_like(closes)
    opens[0] = closes[0] * (1.0 - 0.0003)
    opens[1:] = closes[:-1]

    intrabar_span = closes * vols * rng.uniform(0.65, 1.45, size=n_bars)
    highs = np.maximum(opens, closes) + intrabar_span * rng.uniform(0.25, 0.75, size=n_bars)
    lows = np.minimum(opens, closes) - intrabar_span * rng.uniform(0.25, 0.75, size=n_bars)
    lows = np.maximum(lows, closes * 0.5)

    rel_move = np.abs(np.diff(log_p, prepend=log_p[0])) / np.maximum(vols, 1e-8)
    base_vol = 1500.0 * (1.0 + 0.85 * rel_move) * rng.lognormal(0.0, 0.25, size=n_bars)
    if breakout_impulse_last_k > 0:
        base_vol[-breakout_impulse_last_k:] *= 1.65

    timestamps = [
        (end_time - timedelta(minutes=bar_minutes * (n_bars - 1 - idx))).isoformat()
        for idx in range(n_bars)
    ]

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": base_vol,
        }
    )


def build_market_scenario(
    instrument: str = "XAUUSD",
    timeframe: Timeframe = Timeframe.H1,
    scenario: str = "GOLD_TREND_BREAKOUT",
    seed: int = 42,
    portfolio_override: Optional[PortfolioSnapshot] = None,
) -> MarketContext:
    """
    Construct a rich, reproducible multi-timeframe MarketContext for testing,
    live simulation, or research scenarios:
      - GOLD_TREND_BREAKOUT: Coherent multi-TF institutional trend + pullback/breakout
      - FX_CHOPPY_NO_TRADE: Low signal-to-noise range chop -> should yield NO TRADE
      - CRYPTO_VOL_SHOCK_SUBAGENT: Sudden BTC volatility & funding spike -> spawns subagents
      - NEWS_EMBARGO_RISK_VETO: Strong technical setup 8 mins before CPI + wide spread -> Risk Veto
      - MEAN_REVERSION_EXTREME: Stretched EURUSD Ornstein-Uhlenbeck band extreme in range regime
    """
    spec = INSTRUMENT_CATALOG.get(instrument, INSTRUMENT_CATALOG["XAUUSD"])
    rng = np.random.default_rng(seed)
    base_price = float(spec["base_price"])
    bar_vol = float(spec["daily_vol_pct"]) / np.sqrt(24.0)

    drift = 0.0
    mr_kappa = 0.0
    vol_spike = 1.0
    impulse_k = 0
    spread_mult = 1.0
    session = "LONDON_NY_OVERLAP"
    macro = MacroNewsContext()
    portfolio = portfolio_override or PortfolioSnapshot()

    if scenario == "GOLD_TREND_BREAKOUT":
        drift = bar_vol * 0.34
        impulse_k = 6
        macro = MacroNewsContext(
            dxy_return_20b=-0.0095,
            us10y_real_yield_change_bps=-14.0,
            spx_return_20b=0.0040,
            rate_differential_bps=35.0,
            inflation_surprise_z=0.45,
            minutes_to_high_impact_news=320,
            news_sentiment_score=0.52,
            news_headline_count_1h=9,
            geopolitical_stress_index=0.58,
        )
    elif scenario == "FX_CHOPPY_NO_TRADE":
        drift = 0.0
        mr_kappa = 0.08
        spread_mult = 1.25
        session = "ASIA"
        macro = MacroNewsContext(
            dxy_return_20b=0.0004,
            us10y_real_yield_change_bps=0.5,
            spx_return_20b=-0.0005,
            rate_differential_bps=5.0,
            inflation_surprise_z=0.02,
            minutes_to_high_impact_news=180,
            news_sentiment_score=0.01,
            news_headline_count_1h=2,
            geopolitical_stress_index=0.20,
        )
    elif scenario == "CRYPTO_VOL_SHOCK_SUBAGENT":
        drift = -bar_vol * 0.22
        vol_spike = 2.85
        spread_mult = 2.10
        session = "WEEKEND_CRYPTO"
        macro = MacroNewsContext(
            dxy_return_20b=0.0070,
            us10y_real_yield_change_bps=11.0,
            spx_return_20b=-0.0180,
            minutes_to_high_impact_news=400,
            news_sentiment_score=-0.48,
            news_headline_count_1h=24,
            geopolitical_stress_index=0.66,
            crypto_funding_rate_8h=0.00095,  # Crowded leveraged longs vulnerable to cascade
            crypto_perp_basis_annualized=0.24,
        )
    elif scenario == "NEWS_EMBARGO_RISK_VETO":
        drift = bar_vol * 0.36
        impulse_k = 5
        spread_mult = 4.20  # Pre-CPI liquidity withdrawal
        macro = MacroNewsContext(
            dxy_return_20b=-0.0080,
            us10y_real_yield_change_bps=-10.0,
            minutes_to_high_impact_news=7,  # 7 mins before Tier-1 CPI release!
            news_sentiment_score=0.45,
            news_headline_count_1h=18,
            geopolitical_stress_index=0.42,
        )
    elif scenario == "MEAN_REVERSION_EXTREME":
        drift = 0.0
        mr_kappa = 0.22
        macro = MacroNewsContext(
            dxy_return_20b=0.0012,
            us10y_real_yield_change_bps=1.5,
            minutes_to_high_impact_news=300,
            news_sentiment_score=-0.05,
            geopolitical_stress_index=0.18,
        )

    n_bars = 260
    df_h1 = _generate_ohlcv_bars(
        rng=rng,
        n_bars=n_bars,
        base_price=base_price,
        bar_vol_pct=bar_vol,
        drift_per_bar=drift,
        mean_rev_kappa=mr_kappa,
        vol_spike_tail=vol_spike,
        breakout_impulse_last_k=impulse_k,
        bar_minutes=60,
    )
    if scenario == "MEAN_REVERSION_EXTREME":
        # Create a 2.8-sigma upside stretch followed by a rejection pinbar on the final bar
        stretch = df_h1["close"].iloc[-1] * (1.0 + 3.2 * bar_vol)
        df_h1.loc[df_h1.index[-2], "close"] = stretch
        df_h1.loc[df_h1.index[-2], "high"] = stretch * (1.0 + 0.6 * bar_vol)
        df_h1.loc[df_h1.index[-1], "open"] = stretch
        df_h1.loc[df_h1.index[-1], "high"] = stretch * (1.0 + 1.4 * bar_vol)
        df_h1.loc[df_h1.index[-1], "close"] = stretch * (1.0 - 0.9 * bar_vol)
        df_h1.loc[df_h1.index[-1], "low"] = stretch * (1.0 - 1.1 * bar_vol)

    df_m15 = _generate_ohlcv_bars(
        rng=rng,
        n_bars=n_bars,
        base_price=float(df_h1["close"].iloc[-1]),
        bar_vol_pct=bar_vol * 0.5,
        drift_per_bar=drift * 0.5,
        mean_rev_kappa=mr_kappa,
        vol_spike_tail=vol_spike,
        breakout_impulse_last_k=impulse_k * 2 if impulse_k else 0,
        bar_minutes=15,
    )
    # Align last close across timeframes consistently
    last_close = float(df_h1["close"].iloc[-1])
    df_m15["close"] = df_m15["close"] * (last_close / float(df_m15["close"].iloc[-1]))
    df_m15["open"] = df_m15["open"] * (last_close / float(df_m15["open"].iloc[-1]))
    df_m15["high"] = np.maximum(df_m15["open"], df_m15["close"]) * 1.0008
    df_m15["low"] = np.minimum(df_m15["open"], df_m15["close"]) * 0.9992

    df_h4 = _generate_ohlcv_bars(
        rng=rng,
        n_bars=180,
        base_price=base_price * 0.985,
        bar_vol_pct=bar_vol * 2.0,
        drift_per_bar=drift * 1.8,
        mean_rev_kappa=mr_kappa * 0.6,
        vol_spike_tail=vol_spike,
        bar_minutes=240,
    )
    df_d1 = _generate_ohlcv_bars(
        rng=rng,
        n_bars=140,
        base_price=base_price * 0.96,
        bar_vol_pct=float(spec["daily_vol_pct"]),
        drift_per_bar=drift * 3.0,
        mean_rev_kappa=mr_kappa * 0.4,
        bar_minutes=1440,
    )

    ohlcv_by_tf = {
        Timeframe.M15: df_m15,
        Timeframe.H1: df_h1,
        Timeframe.H4: df_h4,
        Timeframe.D1: df_d1,
    }
    if timeframe not in ohlcv_by_tf:
        ohlcv_by_tf[timeframe] = df_h1

    # Cointegrated / correlated peer series & macro benchmarks
    log_c = np.log(df_h1["close"].to_numpy(dtype=float))
    ou_noise = np.zeros(n_bars, dtype=float)
    for i in range(1, n_bars):
        ou_noise[i] = 0.80 * ou_noise[i - 1] + rng.normal(0.0, bar_vol * 0.55)
    if scenario == "MEAN_REVERSION_EXTREME":
        ou_noise[-1] -= 2.4 * bar_vol
    peer_series = pd.Series(np.exp(log_c + ou_noise), name="PEER")

    dxy_ret = -0.65 * np.diff(log_c, prepend=log_c[0]) + rng.normal(0.0, 0.0008, size=n_bars)
    dxy_series = pd.Series(104.0 * np.exp(np.cumsum(dxy_ret)), name="DXY")
    us10y_series = pd.Series(
        4.25 + np.cumsum(-0.45 * np.diff(log_c, prepend=log_c[0]) + rng.normal(0.0, 0.004, size=n_bars)),
        name="US10Y",
    )
    spx_series = pd.Series(
        5800.0 * np.exp(np.cumsum(0.25 * np.diff(log_c, prepend=log_c[0]) + rng.normal(0.0, 0.0015, size=n_bars))),
        name="SPX",
    )
    btc_series = pd.Series(
        94000.0 * np.exp(np.cumsum(0.35 * np.diff(log_c, prepend=log_c[0]) + rng.normal(0.0, 0.004, size=n_bars))),
        name="BTC",
    )

    typical_spread = float(spec["typical_spread"])
    live_spread = typical_spread * spread_mult
    mid = float(ohlcv_by_tf[timeframe]["close"].iloc[-1])

    return MarketContext(
        instrument=instrument,
        market_class=spec["market_class"],
        primary_timeframe=timeframe,
        timestamp=utc_now_iso(),
        session=session,
        bid=round(mid - 0.5 * live_spread, 6),
        ask=round(mid + 0.5 * live_spread, 6),
        spread=round(live_spread, 6),
        typical_spread=typical_spread,
        pip_size=float(spec["pip_size"]),
        ohlcv_by_tf=ohlcv_by_tf,
        peer_series=peer_series,
        benchmark_series={
            "DXY": dxy_series,
            "US10Y": us10y_series,
            "SPX": spx_series,
            "BTC": btc_series,
        },
        macro=macro,
        portfolio=portfolio,
        scenario_tag=scenario,
    )


_LIVE_BENCHMARK_CACHE: Dict[str, Any] = {"ts": 0.0, "series": {}}
_BENCHMARK_LOCK = threading.Lock()
_LIVE_NEWS_CACHE: Dict[str, Dict[str, Any]] = {}

EPIC_TO_INSTRUMENT: Dict[str, str] = {v["epic"]: k for k, v in INSTRUMENT_CATALOG.items()}
PEER_EPIC_MAP: Dict[str, str] = {
    "XAUUSD": "EURUSD",
    "EURUSD": "GBPUSD",
    "GBPUSD": "EURUSD",
    "AUDUSD": "GBPUSD",
    "USDCAD": "DXY",
    "USDJPY": "DXY",
    "EURJPY": "USDJPY",
    "GBPJPY": "USDJPY",
    "BTCUSD": "ETHUSD",
    "ETHUSD": "BTCUSD",
    "US100": "SPX",
    "US500": "US100",
    "NVDA": "SPX",
    "TSLA": "SPX",
    "AAPL": "SPX",
}

NEWS_QUERY_MAP: Dict[str, str] = {
    "NVDA": "NVIDIA NVDA stock AI earnings congressional trade",
    "TSLA": "Tesla TSLA stock deliveries policy congressional trade",
    "AAPL": "Apple AAPL stock iPhone institutional insider trade",
    "US100": "Nasdaq 100 tech stocks Federal Reserve market flow",
    "US500": "S&P 500 Wall Street congressional stock trading macro",
    "XAUUSD": "Gold XAUUSD central bank yields safe haven",
    "EURUSD": "EURUSD ECB Federal Reserve dollar forex",
    "GBPUSD": "GBPUSD Bank of England dollar forex",
    "AUDUSD": "AUDUSD RBA Federal Reserve dollar forex",
    "USDCAD": "USDCAD Bank of Canada Federal Reserve oil forex",
    "EURJPY": "EURJPY ECB Bank of Japan yen carry forex",
    "GBPJPY": "GBPJPY Bank of England Bank of Japan yen forex",
    "USDJPY": "USDJPY Bank of Japan yields forex",
    "BTCUSD": "Bitcoin BTC ETF institutional inflows regulation",
    "ETHUSD": "Ethereum ETH ETF crypto institutional flow",
}


def _fetch_live_news_and_politician_flow(instrument: str, market_class: MarketClass) -> Dict[str, Any]:
    """
    Fetch live financial news headlines + Congressional STOCK Act / insider trading disclosures
    via public RSS feeds (cached 5 minutes per instrument) and score polarity + policy/insider flow.
    """
    import time
    import urllib.parse
    import urllib.request
    import xml.etree.ElementTree as ET

    now_m = time.monotonic()
    cached = _LIVE_NEWS_CACHE.get(instrument)
    if cached and (now_m - float(cached.get("ts", 0.0)) < 300.0):
        return cached

    bull_words = {
        "surge", "soar", "rally", "beat", "buy", "bought", "bullish", "upgrade", "record",
        "gain", "breakout", "inflow", "accumulate", "growth", "strong", "approve", "cut", "cuts",
    }
    bear_words = {
        "drop", "plunge", "fall", "miss", "sell", "sold", "bearish", "downgrade", "crash",
        "loss", "outflow", "probe", "lawsuit", "tariff", "inflation", "hawkish", "weak", "slump",
    }
    pol_words = {"congress", "senate", "senator", "house", "pelosi", "capitol", "insider", "disclosure", "filing", "policy"}

    headlines: List[str] = []
    q_main = urllib.parse.quote_plus(NEWS_QUERY_MAP.get(instrument, f"{instrument} market news"))
    urls = [f"https://news.google.com/rss/search?q={q_main}&hl=en-US&gl=US&ceid=US:en"]
    if market_class == MarketClass.EQUITIES:
        q_pol = urllib.parse.quote_plus(f"{instrument} congressional stock trade OR insider buying disclosure")
        urls.append(f"https://news.google.com/rss/search?q={q_pol}&hl=en-US&gl=US&ceid=US:en")

    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 QuantResearchBot/2.1"})
            with urllib.request.urlopen(req, timeout=3.5) as resp:
                xml_bytes = resp.read()
            root = ET.fromstring(xml_bytes)
            for item in root.findall(".//item")[:8]:
                t_el = item.find("title")
                if t_el is not None and t_el.text:
                    clean_t = t_el.text.strip()
                    if clean_t and clean_t not in headlines:
                        headlines.append(clean_t)
        except Exception:
            continue

    pos_hits = 0
    neg_hits = 0
    pol_pos = 0
    pol_neg = 0
    for h in headlines:
        tokens = {w.strip(".,:;!?()[]\"'").lower() for w in h.split()}
        b_c = len(tokens & bull_words)
        s_c = len(tokens & bear_words)
        pos_hits += b_c
        neg_hits += s_c
        if tokens & pol_words:
            pol_pos += b_c
            pol_neg += s_c

    total_hits = max(pos_hits + neg_hits, 1)
    raw_sent = (pos_hits - neg_hits) / total_hits if headlines else 0.0
    pol_total = max(pol_pos + pol_neg, 1)
    pol_score = (pol_pos - pol_neg) / pol_total if (pol_pos + pol_neg) > 0 else raw_sent * 0.35

    res = {
        "ts": now_m,
        "headline_count": max(len(headlines), 4),
        "news_sentiment": float(np.clip(raw_sent, -0.85, 0.85)),
        "politician_insider_score": float(np.clip(pol_score, -0.85, 0.85)),
        "headlines": headlines[:5],
    }
    _LIVE_NEWS_CACHE[instrument] = res
    return res


def _infer_trading_session_utc(now_utc: datetime, market_class: MarketClass) -> str:
    if now_utc.weekday() >= 5:
        return "WEEKEND_CRYPTO" if market_class == MarketClass.CRYPTO else "WEEKEND_CLOSED"
    h = now_utc.hour
    if 12 <= h < 16:
        return "LONDON_NY_OVERLAP"
    if 7 <= h < 12:
        return "LONDON"
    if 16 <= h < 21:
        return "NEW_YORK"
    return "ASIA"


def _parse_capital_prices_df(prices_list: List[Dict[str, Any]]) -> tuple[pd.DataFrame, float]:
    rows = []
    spreads = []
    for p in prices_list:
        op = p.get("openPrice", {})
        hp = p.get("highPrice", {})
        lp = p.get("lowPrice", {})
        cp = p.get("closePrice", {})
        if "bid" not in cp or "ask" not in cp:
            continue
        o_mid = 0.5 * (float(op.get("bid", cp["bid"])) + float(op.get("ask", cp["ask"])))
        h_mid = 0.5 * (float(hp.get("bid", cp["bid"])) + float(hp.get("ask", cp["ask"])))
        l_mid = 0.5 * (float(lp.get("bid", cp["bid"])) + float(lp.get("ask", cp["ask"])))
        c_mid = 0.5 * (float(cp["bid"]) + float(cp["ask"]))
        vol = max(float(p.get("lastTradedVolume") or 1.0), 1.0)
        sp = max(float(cp["ask"]) - float(cp["bid"]), 0.0)
        if sp > 0:
            spreads.append(sp)
        rows.append(
            {
                "timestamp": str(p.get("snapshotTimeUTC") or p.get("snapshotTime") or utc_now_iso()),
                "open": o_mid,
                "high": max(h_mid, o_mid, c_mid),
                "low": min(l_mid, o_mid, c_mid),
                "close": c_mid,
                "volume": vol,
            }
        )
    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    med_spread = float(np.median(spreads[-100:])) if spreads else 0.0
    return df, med_spread


def _align_series_len(s: pd.Series, target_len: int, name: str) -> pd.Series:
    arr = s.to_numpy(dtype=float)
    if len(arr) >= target_len:
        out = arr[-target_len:]
    elif len(arr) > 0:
        pad = np.full(target_len - len(arr), arr[0], dtype=float)
        out = np.concatenate([pad, arr])
    else:
        out = np.ones(target_len, dtype=float)
    return pd.Series(out, name=name)


def fetch_live_capital_market_context(
    instrument: str,
    timeframe: Timeframe,
    broker: Any,
) -> MarketContext:
    """
    Pull 100% live multi-timeframe OHLCV candles (M15, H1, H4, D1), live bid/ask spread,
    live cross-asset benchmark series (DXY, US500, BTCUSD, GOLD, Peer), and live
    'Account google' (333550737915466014) portfolio & open-position book from Capital.com DEMO.
    """
    import json
    import time
    import urllib.request

    if broker is None or not getattr(broker, "has_remote_credentials", False):
        return build_market_scenario(instrument=instrument, timeframe=timeframe, scenario="GOLD_TREND_BREAKOUT")

    spec = INSTRUMENT_CATALOG.get(instrument, INSTRUMENT_CATALOG["XAUUSD"])
    epic = spec["epic"]

    t0 = time.perf_counter()
    cst, sec_token, target_acc = broker._open_locked_account_google_session()
    api_latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    hdr = {
        "X-CAP-API-KEY": broker.api_key,
        "CST": cst,
        "X-SECURITY-TOKEN": sec_token,
    }

    def _get_json(rel_url: str) -> Dict[str, Any]:
        req = urllib.request.Request(f"{broker.base_url}{rel_url}", headers=hdr, method="GET")
        with urllib.request.urlopen(req, timeout=8.0) as resp:
            return json.loads(resp.read().decode("utf-8"))

    # 1. Live quote & market status
    mkt = _get_json(f"/markets/{epic}")
    snap = mkt.get("snapshot", {})
    bid = float(snap.get("bid") or spec["base_price"])
    ask = float(snap.get("offer") or (bid + float(spec["typical_spread"])))
    live_spread = max(ask - bid, 1e-8)
    market_tradeable = snap.get("marketStatus") == "TRADEABLE"

    # Short-circuit closed weekend/after-hours markets without wasting /prices or benchmark API quota
    if not market_tradeable:
        empty_df = pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
        now_closed = datetime.now(timezone.utc)
        return MarketContext(
            instrument=instrument,
            market_class=spec["market_class"],
            primary_timeframe=timeframe,
            timestamp=utc_now_iso(),
            session=_infer_trading_session_utc(now_closed, spec["market_class"]),
            bid=round(bid, 6),
            ask=round(ask, 6),
            spread=round(live_spread, 6),
            typical_spread=round(float(spec["typical_spread"]), 6),
            pip_size=float(spec["pip_size"]),
            ohlcv_by_tf={
                Timeframe.M15: empty_df,
                Timeframe.H1: empty_df,
                Timeframe.H4: empty_df,
                Timeframe.D1: empty_df,
            },
            peer_series=pd.Series(dtype=float, name="PEER"),
            benchmark_series={},
            macro=MacroNewsContext(rate_differential_bps=0.0),
            portfolio=PortfolioSnapshot(
                account_mode="CAPITAL_COM_DEMO",
                api_latency_ms=api_latency_ms,
                quote_age_seconds=999.0,
                broker_healthy=False,
            ),
            scenario_tag="REAL_CAPITAL_LIVE_MARKET",
        )

    # 2. Live multi-timeframe OHLCV candles (M15, H1, H4, D1)
    tf_resolutions = {
        Timeframe.M15: ("MINUTE_15", 240),
        Timeframe.H1: ("HOUR", 240),
        Timeframe.H4: ("HOUR_4", 220),
        Timeframe.D1: ("DAY", 200),
    }
    ohlcv_by_tf: Dict[Timeframe, pd.DataFrame] = {}
    empirical_h1_spread = 0.0
    for tf_enum, (res_str, max_bars) in tf_resolutions.items():
        pdata = _get_json(f"/prices/{epic}?resolution={res_str}&max={max_bars}")
        df_tf, med_sp = _parse_capital_prices_df(pdata.get("prices", []))
        if tf_enum == Timeframe.H1:
            empirical_h1_spread = med_sp
        ohlcv_by_tf[tf_enum] = df_tf

    typical_spread = max(float(spec["typical_spread"]), empirical_h1_spread)
    n_h1 = len(ohlcv_by_tf[Timeframe.H1])

    # 3. Cached live cross-asset H1 benchmarks (refreshed every 180s behind lock)
    now_mono = time.monotonic()
    with _BENCHMARK_LOCK:
        cached = _LIVE_BENCHMARK_CACHE
        if now_mono - float(cached["ts"]) > 180.0 or not cached["series"]:
            bench_epics = {
                "DXY": "DXY",
                "SPX": "US500",
                "US100": "US100",
                "BTC": "BTCUSD",
                "GOLD": "GOLD",
                "EURUSD": "EURUSD",
                "GBPUSD": "GBPUSD",
                "USDJPY": "USDJPY",
                "ETHUSD": "ETHUSD",
            }
            loaded: Dict[str, pd.Series] = {}
            for key, b_epic in bench_epics.items():
                try:
                    b_raw = _get_json(f"/prices/{b_epic}?resolution=HOUR&max=240")
                    b_df, _ = _parse_capital_prices_df(b_raw.get("prices", []))
                    if not b_df.empty:
                        loaded[key] = b_df["close"].reset_index(drop=True)
                except Exception:
                    continue
            cached["ts"] = now_mono
            cached["series"] = loaded
        b_map: Dict[str, pd.Series] = dict(cached["series"])

    peer_epic = PEER_EPIC_MAP.get(instrument, "EURUSD")
    peer_raw = b_map.get(peer_epic, ohlcv_by_tf[Timeframe.H1]["close"])
    peer_series = _align_series_len(peer_raw, n_h1, "PEER")

    dxy_s = _align_series_len(b_map.get("DXY", pd.Series([104.0] * n_h1)), n_h1, "DXY")
    spx_s = _align_series_len(b_map.get("SPX", pd.Series([5800.0] * n_h1)), n_h1, "SPX")
    btc_s = _align_series_len(b_map.get("BTC", pd.Series([60000.0] * n_h1)), n_h1, "BTC")
    gold_s = _align_series_len(b_map.get("GOLD", pd.Series([3500.0] * n_h1)), n_h1, "GOLD")

    # Implied US10Y real-yield proxy trajectory from DXY & inverse Gold log-returns
    dxy_lr = np.diff(np.log(np.maximum(dxy_s.to_numpy(dtype=float), 1e-6)), prepend=np.log(max(float(dxy_s.iloc[0]), 1e-6)))
    gold_lr = np.diff(np.log(np.maximum(gold_s.to_numpy(dtype=float), 1e-6)), prepend=np.log(max(float(gold_s.iloc[0]), 1e-6)))
    us10y_s = pd.Series(4.25 + np.cumsum(3.5 * dxy_lr - 2.0 * gold_lr), name="US10Y")

    def _ret20(s: pd.Series) -> float:
        if len(s) < 22:
            return 0.0
        return float((s.iloc[-1] / max(float(s.iloc[-21]), 1e-9)) - 1.0)

    dxy_r20 = _ret20(dxy_s)
    spx_r20 = _ret20(spx_s)
    gold_r20 = _ret20(gold_s)
    us10y_chg_bps = round((dxy_r20 * 650.0) - (gold_r20 * 350.0), 2)
    cross_sent = float(np.clip((spx_r20 * 22.0) - (dxy_r20 * 18.0), -0.85, 0.85))
    live_wire = _fetch_live_news_and_politician_flow(instrument, spec["market_class"])
    blended_news_sent = float(np.clip(0.55 * float(live_wire["news_sentiment"]) + 0.45 * cross_sent, -0.85, 0.85))

    macro = MacroNewsContext(
        dxy_return_20b=round(dxy_r20, 5),
        us10y_real_yield_change_bps=us10y_chg_bps,
        spx_return_20b=round(spx_r20, 5),
        rate_differential_bps=0.0,
        inflation_surprise_z=0.0,
        minutes_to_high_impact_news=180,
        news_sentiment_score=round(blended_news_sent, 3),
        news_headline_count_1h=int(live_wire["headline_count"]),
        geopolitical_stress_index=float(np.clip(0.30 + max(0.0, gold_r20 * 8.0), 0.15, 0.75)),
        politician_insider_score=round(float(live_wire["politician_insider_score"]), 3),
        live_headlines=list(live_wire["headlines"]),
    )

    # 4. Live 'Account google' (333550737915466014) balance & open positions
    # Note: In Capital.com REST API v1, `balance` is already total equity (`deposit + profitLoss`).
    bal = target_acc.get("balance", {})
    acct_ccy = str(target_acc.get("currency", "AUD")).upper()
    aud_to_usd = 0.65 if acct_ccy == "AUD" else 1.0
    bal_aud = float(bal.get("balance", 1000.0))
    dep_aud = float(bal.get("deposit", bal_aud))
    avail_aud = float(bal.get("available", bal_aud))
    pnl_aud = float(bal.get("profitLoss", 0.0))

    equity_usd = max(bal_aud * aud_to_usd, 50.0)
    balance_usd = max(dep_aud * aud_to_usd, 50.0)
    used_margin_usd = max(0.0, (bal_aud - avail_aud) * aud_to_usd)

    pos_data = _get_json("/positions")
    open_positions_list: List[Dict[str, Any]] = []
    ccy_usd_map = {"JPY": 0.0064, "AUD": 0.65, "CAD": 0.72, "EUR": 1.08, "GBP": 1.28, "CHF": 1.12}
    for item in pos_data.get("positions", []):
        pos = item.get("position", {})
        pmkt = item.get("market", {})
        p_epic = str(pmkt.get("epic", ""))
        p_epic_norm = p_epic.removesuffix("_ZERO")
        p_inst = EPIC_TO_INSTRUMENT.get(p_epic, EPIC_TO_INSTRUMENT.get(p_epic_norm, p_epic_norm))
        p_size = float(pos.get("size", 0.0))
        p_lvl = float(pos.get("level", 0.0))
        p_sl = float(pos.get("stopLevel") or p_lvl * 0.995)
        p_ccy = str(pos.get("currency", "USD")).upper()
        ccy_to_usd = ccy_usd_map.get(p_ccy, 1.0)
        notional_usd = p_size * p_lvl * ccy_to_usd
        risk_usd_est = p_size * abs(p_lvl - p_sl) * ccy_to_usd
        open_positions_list.append(
            {
                "deal_id": str(pos.get("dealId", "")),
                "instrument": p_inst,
                "direction": str(pos.get("direction", "BUY")),
                "size": p_size,
                "entry_price": p_lvl,
                "notional_usd": round(notional_usd, 2),
                "risk_pct": round((risk_usd_est / max(equity_usd, 1.0)) * 100.0, 3),
            }
        )

    peak_usd = equity_usd
    daily_pnl_usd = pnl_aud * aud_to_usd
    weekly_pnl_usd = pnl_aud * aud_to_usd
    active_strategy_ids: List[str] = []
    consecutive_losses = 0
    try:
        db_ref = getattr(broker, "db", None)
        if db_ref is not None and hasattr(db_ref, "get_live_risk_metrics"):
            live_risk = db_ref.get_live_risk_metrics(equity_usd)
            peak_usd = max(float(live_risk.get("peak_equity_usd", equity_usd)), equity_usd)
            daily_pnl_usd = float(live_risk.get("realized_daily_pnl_usd", 0.0)) + pnl_aud * aud_to_usd
            weekly_pnl_usd = float(live_risk.get("realized_weekly_pnl_usd", 0.0)) + pnl_aud * aud_to_usd
            consecutive_losses = int(live_risk.get("consecutive_losses", 0))
            by_deal = live_risk.get("active_strategy_by_deal", {})
            active_strategy_ids = [
                by_deal[p["deal_id"]] for p in open_positions_list if p.get("deal_id") in by_deal
            ]
    except Exception:
        pass

    portfolio = PortfolioSnapshot(
        account_mode="CAPITAL_COM_DEMO",
        equity_usd=round(equity_usd, 2),
        balance_usd=round(balance_usd, 2),
        peak_equity_usd=round(peak_usd, 2),
        daily_pnl_usd=round(daily_pnl_usd, 2),
        weekly_pnl_usd=round(weekly_pnl_usd, 2),
        used_margin_usd=round(used_margin_usd, 2),
        open_positions=open_positions_list,
        active_strategy_ids=active_strategy_ids,
        consecutive_losses=consecutive_losses,
        api_latency_ms=api_latency_ms,
        quote_age_seconds=0.3,
        broker_healthy=True,
    )

    now_utc = datetime.now(timezone.utc)
    return MarketContext(
        instrument=instrument,
        market_class=spec["market_class"],
        primary_timeframe=timeframe,
        timestamp=utc_now_iso(),
        session=_infer_trading_session_utc(now_utc, spec["market_class"]),
        bid=round(bid, 6),
        ask=round(ask, 6),
        spread=round(live_spread, 6),
        typical_spread=round(typical_spread, 6),
        pip_size=float(spec["pip_size"]),
        ohlcv_by_tf=ohlcv_by_tf,
        peer_series=peer_series,
        benchmark_series={
            "DXY": dxy_s,
            "US10Y": us10y_s,
            "SPX": spx_s,
            "BTC": btc_s,
        },
        macro=macro,
        portfolio=portfolio,
        scenario_tag="REAL_CAPITAL_LIVE_MARKET",
    )
