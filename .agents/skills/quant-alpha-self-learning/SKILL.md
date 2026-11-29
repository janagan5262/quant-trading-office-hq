---
name: quant-alpha-self-learning
description: >-
  Open-source quantitative strategy research, vectorized out-of-sample (OOS) walk-forward testing,
  Lopez de Prado Triple-Barrier Meta-Labeling, Kalman state-space filtering, and post-loss
  mistake-prevention governance for the Multi-Agent Quant & Forex Trading Network.
---

# Quant Alpha Research & Self-Learning Runbook

Use this skill whenever researching external quantitative strategies (e.g., `microsoft/qlib`,
`polakowo/vectorbt`, López de Prado *Advances in Financial Machine Learning*), evaluating why a
trade lost money, or adding new alpha factors/strategies to `quant_trading_network`.

## 1. Open-Source Strategy Integration Protocol ("Test Before Trust")

Never assume an external indicator, GitHub strategy, or candlestick pattern works on live CFDs:

1. **Formulate Primary Signal + Noise Filter:**
   - Use a **1D State-Space Kalman Filter** (`Q = 1e-4`, `R = 2e-3`) to separate latent price trend
     and velocity from bid/ask bounce, combined with **Qlib-style IC-weighted momentum/volatility factors**.
2. **Apply López de Prado Triple-Barrier Labeling:**
   - Upper profit-taking barrier: `+2.2 * ATR(14)`
   - Lower stop-loss barrier: `-1.1 * ATR(14)`
   - Vertical time-expiration barrier: `12` bars (`H1` or `H4`)
3. **Meta-Labeling Filter:**
   - Secondary filter gates *whether* to take the primary signal based on regime alignment,
     volatility z-score, and spread-to-ATR ratio (`cost_r`).
4. **Mandatory Vectorized OOS Walk-Forward Gate (`VectorBT` style):**
   - Split recent live bars into In-Sample (first 60%) and Out-of-Sample (final 40%) with a 3-bar purge gap.
   - Deduct realistic Capital.com spread + slippage (`cost_r_est`) from every simulated trade.
   - **Promotion Gate:** Promote to `StrategyLifecycleStatus.APPROVED` ONLY if OOS Expectancy `>= +0.18R`,
     OOS Sharpe `>= 1.15`, and Walk-Forward Efficiency (`WFE`) `>= 0.55`. Otherwise keep `CANDIDATE` (dormant).

## 2. Four Mandatory Mistake-Prevention Gates (`database.py` & `orchestrator.py`)

Every closed live/demo trade in `quant_intelligence.db` (`demo_trades`) automatically updates all 51
Bayesian specialist weights AND enforces four hard pre-trade mistake-prevention rules:

1. **180-Minute Anti-Whipsaw Cooldown:** After any stop-out (`realized_r <= -0.40R`), block re-entry on
   that instrument for 180 minutes to prevent NY-open chop revenge flips.
2. **Correlated Cluster Guard:** Allow at most **1** position per correlated equity/crypto/index cluster
   (`{US100, US500}`, `{BTCUSD, ETHUSD}`, `{NVDA, TSLA, AAPL}`).
3. **Self-Trained Strategy Quarantine:** Automatically block any strategy with `>= 4` closed live trades
   whose realized `avg_r < -0.30R` outside high-conviction (`P >= 65%`) low-volatility trends.
4. **Rolling 6-Hour Intraday Loss Circuit Breaker (`-1.5%` Equity):** Automatically halt new entries if
   rolling 6h realized losses reach `1.5%` of account equity, while sizing per-trade risk conservatively
   at `0.25%–0.45%` on `A$10k+` balances.

## 3. Active AI Position Lifecycle Management (`server.py`)

Open positions on `Account google` are re-evaluated on every scan:
- **`>= +1.0R`:** Move `stopLevel` to `entry + 0.15R` (breakeven + spread buffer).
- **`>= +1.8R`:** Trail `stopLevel` to lock `+1.0R` realized profit.
- **`<= -0.55R` + Opposite 51-Agent Consensus (`P >= 62%`):** Exit early via `DELETE /positions/{dealId}`.
