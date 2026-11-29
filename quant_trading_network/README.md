# 51-Specialist Multi-Agent Quantitative Trading Intelligence Network

Hierarchical, resource-efficient, evidence-weighted, correlation-discounted, adversarial quantitative research and DEMO execution system covering **Forex**, **Gold**, and **Crypto** strictly on **Capital.com DEMO**.

## Architecture Highlights

- **51 Logical Specialists across 8 Teams** (`agents/team1_market_intel.py` through `agents/team8_challengers.py`), registered in `agents/registry.py`:
  1. **Team 1 — Market Intelligence (1–8)**: Global Market Scanner, Forex/Gold/Crypto Specialists, Macro, News, Geopolitical Risk, Cross-Asset Correlation.
  2. **Team 2 — Technical & Price Action (9–18)**: Candlestick Pattern, Candle Sequence, Market Structure (BOS/HH-HL), Liquidity (Sweep + Amihud), S/R Volume Nodes, Trend (ADX+$R^2$), Breakout (Donchian+Squeeze), Consolidated Momentum, VWAP/OBV Volume, Multi-Timeframe Alignment.
  3. **Team 3 — Quantitative Research (19–26)**: Lo-MacKinlay Variance Ratio & Moments, Ornstein-Uhlenbeck Mean Reversion, TSMOM Momentum, Yang-Zhang Volatility Cone, Welch Seasonality, Engle-Granger Pairs Cointegration, Spectral Feature Engineering, 4-Factor Market Regime Classifier.
  4. **Team 4 — AI & Prediction (27–32)**: Purged Walk-Forward LightGBM + HistGradientBoosting, Temporal Lag MLP, Platt-Calibrated Probability Forecaster, Variance-Penalized Meta-Ensemble, PSI/KS Model Drift Detector, Counterfactual Feature Ablation Auditor.
  5. **Team 5 — Strategy Development (33–37)**: Strategy Generator, Plateau Surface Optimizer, 12-Factor Strategy Selector (caps recent paper profit at 8% weight), Portfolio Strategy Diversifier, CUSUM Lifecycle Controller.
  6. **Team 6 — Risk & Portfolio (38–42)**: **Independent Risk Officer (Agent 38)** with mandatory 14-check veto authority, Quarter-Kelly Position Sizing (hard 0.75% cap), USD-Factor Exposure Decomposer, Drawdown/Daily/Weekly Circuit Breaker, Student-t(4) Gap Stress Tester.
  7. **Team 7 — Execution (43–46)**: Passive/Stop Execution Optimizer, Spread & Slippage Cost Modeler, MFE/MAE Trade Manager, Broker & DEMO-Lock API Monitor.
  8. **Team 8 — Independent Challengers (47–51)**: Bear Case Falsifier, Bailey-Lopez de Prado Deflated Sharpe Overfitting Auditor, Stressed-Cost Historical Strategy Challenger, Correlation-to-1 Risk Challenger, Final Provenance & $N_{\text{eff}}$ Evidence Auditor.

- **Tiered Resource Efficiency (Never Blind 51-Way Voting)**:
  - **Tier-0 Continuous Monitoring**: Only **7 lightweight watchers** run on market ticks; choppy/quiet markets exit immediately as `NO TRADE` leaving 44 specialists dormant.
  - **Selective Opportunity Routing**: Activates only the **12–20 relevant specialists** for the specific market class and regime.
  - **Dynamic Temporary Subagents** (`subagents.py`): Bounded by `asyncio.wait_for` time/compute budgets and logged to SQLite (`subagent_runs`).

- **Capital.com DEMO Hard Lock** (`broker_capital_demo.py`):
  - `REAL_MONEY_HARD_DISABLED = True`; live endpoints raise `RealMoneyExecutionBlockedError`.

## Quick Start

```powershell
# Run multi-scenario CLI demonstration (from parent workspace directory)
python -m quant_trading_network.cli demo

# Run full pytest validation suite
python -m pytest quant_trading_network/tests/test_network.py -v

# Launch interactive 51-Specialist Control Center Dashboard
python -m quant_trading_network.cli serve --port 8765
```
