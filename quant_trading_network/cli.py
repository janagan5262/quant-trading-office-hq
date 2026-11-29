"""
Command-Line Interface for the 51-Specialist Quantitative Trading Intelligence Network.

Usage examples:
  python -m quant_trading_network.cli demo
  python -m quant_trading_network.cli agents
  python -m quant_trading_network.cli serve --port 8765
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path

from .database import IntelligenceDatabase
from .market_data import build_market_scenario
from .orchestrator import ChiefIntelligenceOrchestrator
from .schemas import Timeframe
from .server import run_http_server


async def _run_demo_suite() -> None:
    db_file = Path(__file__).resolve().parent / "data" / "cli_demo.db"
    db = IntelligenceDatabase(db_file)
    orch = ChiefIntelligenceOrchestrator(db=db)

    scenarios = [
        ("XAUUSD", Timeframe.H1, "GOLD_TREND_BREAKOUT"),
        ("EURUSD", Timeframe.H1, "FX_CHOPPY_NO_TRADE"),
        ("GBPUSD", Timeframe.H1, "NEWS_EMBARGO_RISK_VETO"),
        ("BTCUSD", Timeframe.H1, "CRYPTO_VOL_SHOCK_SUBAGENT"),
    ]

    print("=" * 82)
    print(" 51-SPECIALIST MULTI-AGENT QUANTITATIVE TRADING INTELLIGENCE NETWORK")
    print(" Execution Lock: CAPITAL.COM DEMO ACCOUNT ONLY (Real-Money Hard Disabled)")
    print("=" * 82)

    for inst, tf, scen in scenarios:
        ctx = build_market_scenario(instrument=inst, timeframe=tf, scenario=scen, seed=42)
        dec = await orch.evaluate_opportunity(ctx)
        print(f"\n[{inst} | {tf.value} | Scenario={scen}]")
        print(f"  Outcome            : {dec.outcome.value}")
        print(f"  Regime             : {dec.market_regime.value}")
        print(f"  Activated Agents   : {len(dec.activated_agent_ids)}/51 active ({dec.skipped_agent_count} kept dormant)")
        print(f"  Spawned Subagents  : {len(dec.spawned_subagents)}")
        print(f"  Calibrated P(Edge) : {dec.expected_probability:.1%}  |  Expected Net: {dec.expected_outcome_r:+.2f}R")
        if dec.strategy_id:
            print(f"  Selected Strategy  : {dec.strategy_id} ({dec.entry_type} @ {dec.entry_price}, SL={dec.stop_loss}, TP={dec.take_profit})")
        print(f"  Risk Officer Veto  : {'VETOED' if dec.risk_approval.veto_exercised else ('APPROVED' if dec.risk_approval.approved else 'NOT INVOKED')}")
        for r in dec.reasons_for_decision[:3]:
            print(f"    - {r}")


def main() -> None:
    parser = argparse.ArgumentParser(description="51-Specialist Quant Trading Network CLI")
    sub = parser.add_subparsers(dest="cmd")

    sub.add_parser("demo", help="Run 4-scenario hierarchical decision demonstration")
    sub.add_parser("agents", help="Print all 51 logical specialists across 8 teams")
    sub.add_parser("forex-report", help="Run 14-step Multi-Agent Forex Daily Research & print A-J Report")

    serve_p = sub.add_parser("serve", help="Start live web dashboard, REST API & 24/7 Auto-Pilot")
    serve_p.add_argument("--host", default="0.0.0.0")
    serve_p.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8765")))
    serve_p.add_argument("--interval", type=int, default=300, help="Auto-Pilot scan interval in seconds (default: 300 = 5m)")
    serve_p.add_argument("--no-autopilot", action="store_true", help="Disable autonomous background trading loop")

    args = parser.parse_args()
    if args.cmd == "serve":
        run_http_server(
            host=args.host,
            port=args.port,
            auto_pilot=not args.no_autopilot,
            auto_interval_seconds=args.interval,
        )
    elif args.cmd == "agents":
        db = IntelligenceDatabase(":memory:")
        orch = ChiefIntelligenceOrchestrator(db=db)
        print(json.dumps(orch.db.get_agent_leaderboard(), indent=2))
    elif args.cmd == "forex-report":
        from .forex_desk import ForexDeskService

        fx_svc = ForexDeskService(db_path=":memory:")
        dash = fx_svc.run_daily_research_scan()
        print(dash["daily_report"]["markdown"])
    else:
        asyncio.run(_run_demo_suite())


if __name__ == "__main__":
    main()
