"""
Live Quantitative Intelligence API Server, Autonomous 24/7 Scheduler & Dashboard Host.

Works out-of-the-box using Python's built-in `ThreadingHTTPServer` (zero external
web dependencies required) AND exposes `create_fastapi_app()` when `fastapi` is
installed in the environment.

Autonomous Trading Loop:
  Runs in a background daemon thread every 15 minutes (`auto_interval_seconds=900`
  by default), researching all 6 live Capital.com markets (`XAUUSD`, `EURUSD`,
  `GBPUSD`, `USDJPY`, `BTCUSD`, `ETHUSD`) across `H1` and `H4` and automatically
  executing ONLY setups that pass all 51 specialists, 5 Challengers, and 14
  Independent Risk Officer gates strictly inside `Account google` (333550737915466014).

Endpoints:
  GET  /                       -> Interactive 51-Specialist Control Center UI
  GET  /api/status             -> System health, Auto-Pilot state, Account google lock
  GET  /api/agents             -> All 51 agents with shrunk reliability, Brier, & weights
  GET  /api/decisions          -> Recent hierarchical trade decisions & full provenance
  GET  /api/subagents          -> Logged dynamic temporary research subagent runs
  POST /api/evaluate           -> Run 8-step pipeline on {instrument, timeframe, scenario}
  POST /api/scan_24_7          -> Run immediate multi-market scan across Forex, Gold, Crypto
  POST /api/toggle_autopilot   -> Toggle or configure 24/7 autonomous trading scheduler
  POST /api/post_trade         -> Close a DEMO deal & run Bayesian post-trade calibration
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import shutil
import signal
import socket
import subprocess
import threading
import time
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from .database import IntelligenceDatabase
from .forex_desk import ForexDeskService
from .market_data import (
    INSTRUMENT_CATALOG,
    _LIVE_NEWS_CACHE,
    build_market_scenario,
    fetch_live_capital_market_context,
)
from .orchestrator import ChiefIntelligenceOrchestrator
from .schemas import FinalDecisionOutcome, Timeframe, utc_now_iso


STATIC_DIR = Path(__file__).resolve().parent / "static"


def _detect_network_access(port: int = 8765) -> Dict[str, Any]:
    """Detect localhost, LAN Wi-Fi/Ethernet IPv4, and Tailscale (100.64.0.0/10) URLs for mobile access."""
    lan_ip: Optional[str] = None
    tailscale_ip: Optional[str] = None

    ts_bin = shutil.which("tailscale") or (
        r"C:\Program Files\Tailscale\tailscale.exe"
        if Path(r"C:\Program Files\Tailscale\tailscale.exe").exists()
        else None
    )
    if ts_bin:
        try:
            proc = subprocess.run([ts_bin, "ip", "-4"], capture_output=True, text=True, timeout=2.5)
            cand = (proc.stdout or "").strip().splitlines()
            if cand and cand[0].strip().startswith("100."):
                tailscale_ip = cand[0].strip()
        except Exception:
            pass

    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = str(info[4][0])
            if ip.startswith("127.") or ip.startswith("169.254."):
                continue
            parts = [int(x) for x in ip.split(".")]
            if parts[0] == 100 and 64 <= parts[1] <= 127:
                tailscale_ip = tailscale_ip or ip
            elif parts[0] in (10, 192) or (parts[0] == 172 and 16 <= parts[1] <= 23):
                lan_ip = lan_ip or ip
    except Exception:
        pass

    return {
        "bound_all_interfaces": True,
        "port": port,
        "localhost_office_url": f"http://127.0.0.1:{port}/office",
        "lan_ip": lan_ip,
        "lan_office_url": f"http://{lan_ip}:{port}/office" if lan_ip else None,
        "lan_forex_url": f"http://{lan_ip}:{port}/forex" if lan_ip else None,
        "tailscale_installed": bool(ts_bin or tailscale_ip),
        "tailscale_ip": tailscale_ip,
        "tailscale_office_url": f"http://{tailscale_ip}:{port}/office" if tailscale_ip else None,
        "tailscale_forex_url": f"http://{tailscale_ip}:{port}/forex" if tailscale_ip else None,
    }


class QuantNetworkService:
    """Stateful application service + 24/7 autonomous multi-market trading loop."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        auto_pilot_enabled: bool = False,
        auto_interval_seconds: int = 300,
        port: int = 8765,
    ) -> None:
        self.db = IntelligenceDatabase(db_path)
        self.orchestrator = ChiefIntelligenceOrchestrator(db=self.db)
        fx_db_path = (
            ":memory:"
            if str(db_path) == ":memory:"
            else str(Path(db_path).resolve().parent / "forex_desk_ledger.db")
        )
        self.forex_desk = ForexDeskService(db_path=fx_db_path, broker=self.orchestrator.broker)
        self._seed_counter = 100
        self._eval_lock = threading.Lock()
        self._portfolio_lock = threading.Lock()

        self.auto_pilot_enabled: bool = auto_pilot_enabled
        self.auto_interval_seconds: int = max(60, int(auto_interval_seconds))
        self.auto_cycles_completed: int = 0
        self.auto_trades_executed: int = 0
        self.learned_closed_trades: int = 0
        self.auto_currently_scanning: bool = False
        self.last_auto_scan_at: Optional[str] = None
        self.next_auto_scan_at: Optional[str] = None
        self._stop_event = threading.Event()
        self._auto_thread: Optional[threading.Thread] = None
        self._portfolio_cache: Dict[str, Any] = {"ts": 0.0, "data": None}
        self._network_access: Dict[str, Any] = _detect_network_access(port=port)

    @staticmethod
    def _parse_iso_dt(ts_str: Optional[str]) -> Optional[datetime]:
        if not ts_str:
            return None
        try:
            dt = datetime.fromisoformat(str(ts_str).replace("Z", "+00:00"))
            return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            return None

    def sync_closed_trades_and_learn(self) -> int:
        """
        Compare SQLite OPEN demo trades against live Capital.com 'Account google' positions.
        Queries Capital.com /history/activity and /history/transactions to record exact broker
        exit price, realized PnL, R-multiple, and close timestamp before running Bayesian calibration.
        """
        broker = self.orchestrator.broker
        if not broker.has_remote_credentials:
            return 0
        summary = broker.get_locked_account_summary()
        if not summary:
            return 0

        live_ids = set()
        for p in summary.get("open_positions", []):
            pos = p.get("position", {})
            if pos.get("dealId"):
                live_ids.add(str(pos["dealId"]))
            if pos.get("workingOrderId"):
                live_ids.add(str(pos["workingOrderId"]))
            if pos.get("dealReference"):
                live_ids.add(str(pos["dealReference"]).removeprefix("p_"))

        open_rows = self.db.get_open_demo_trades()
        candidates = [
            row
            for row in open_rows
            if row.get("deal_id")
            and not str(row["deal_id"]).startswith("DEMO-")
            and str(row["deal_id"]) not in live_ids
        ]
        if not candidates:
            return 0

        activities = broker.get_recent_closed_activities(hours_back=36) if hasattr(broker, "get_recent_closed_activities") else []
        trade_txs = broker.get_recent_trade_transactions(hours_back=36) if hasattr(broker, "get_recent_trade_transactions") else []
        acct_ccy = str(summary.get("currency", "AUD")).upper()
        acct_to_usd = 0.65 if acct_ccy == "AUD" else 1.0

        learned_now = 0
        for row in candidates:
            did = str(row["deal_id"])
            inst = str(row.get("instrument", "EURUSD"))
            epic = str(INSTRUMENT_CATALOG.get(inst, {}).get("epic", inst))
            opened_dt = self._parse_iso_dt(row.get("opened_at"))
            entry_px = float(row.get("entry_price") or 0.0)
            sl_px = float(row.get("stop_loss") or entry_px * 0.995)
            tp_px = float(row.get("take_profit") or entry_px * 1.01)
            units = float(row.get("units") or 1.0)
            direction = str(row.get("direction", "BUY")).upper()
            sign = 1.0 if direction == "BUY" else -1.0

            try:
                exit_px: Optional[float] = None
                closed_ts: Optional[str] = None

                # Match exact closing POSITION activity by dealId first, then by epic+size after opened_at
                close_act = None
                for act in activities:
                    if act.get("type") != "POSITION":
                        continue
                    act_did = str(act.get("dealId") or "")
                    act_src = str(act.get("source") or "")
                    if act_did == did and act_src in ("SL", "TP", "SYSTEM", "CLOSE_OUT"):
                        close_act = act
                if close_act is None:
                    for act in activities:
                        if act.get("type") != "POSITION":
                            continue
                        det = act.get("details") or {}
                        act_epic = str(act.get("epic") or "").removesuffix("_ZERO")
                        act_dt = self._parse_iso_dt(act.get("dateUTC") or act.get("date"))
                        same_size = abs(float(det.get("size") or 0.0) - units) <= max(units * 0.02, 1e-5)
                        after_open = opened_dt is None or (act_dt is not None and act_dt >= opened_dt - timedelta(seconds=10))
                        opp_dir = str(det.get("direction") or "").upper() != direction
                        if act_epic == epic.removesuffix("_ZERO") and same_size and after_open and opp_dir:
                            close_act = act

                if close_act is not None:
                    det = close_act.get("details") or {}
                    if det.get("level") is not None:
                        exit_px = float(det["level"])
                    raw_ts = close_act.get("dateUTC") or close_act.get("date")
                    parsed_cl = self._parse_iso_dt(raw_ts)
                    if parsed_cl is not None:
                        closed_ts = parsed_cl.isoformat()

                # Fallback: lightweight single quote clamped inside [SL, TP] envelope
                if exit_px is None:
                    mid = broker.get_lightweight_mid_quote(epic) if hasattr(broker, "get_lightweight_mid_quote") else None
                    if mid is None:
                        continue
                    lo_b = min(sl_px, tp_px)
                    hi_b = max(sl_px, tp_px)
                    exit_px = float(max(lo_b, min(hi_b, mid)))

                # Match exact realized PnL from TRADE transactions when timestamp available
                pnl_usd: Optional[float] = None
                cl_dt = self._parse_iso_dt(closed_ts)
                if cl_dt is not None and trade_txs:
                    for tx in trade_txs:
                        tx_inst = str(tx.get("instrumentName") or "").removesuffix("_ZERO")
                        tx_dt = self._parse_iso_dt(tx.get("dateUtc"))
                        if tx_inst == epic.removesuffix("_ZERO") and tx_dt is not None and abs((tx_dt - cl_dt).total_seconds()) <= 25.0:
                            pnl_usd = float(tx.get("size") or 0.0) * acct_to_usd
                            break

                stop_dist = max(abs(entry_px - sl_px), 1e-9)
                realized_r = float(max(-2.5, min(5.0, (sign * (exit_px - entry_px)) / stop_dist)))
                if pnl_usd is None:
                    quote_to_usd = 0.0064 if inst.endswith("JPY") else (0.72 if inst.endswith("CAD") else 1.0)
                    pnl_usd = float(sign * (exit_px - entry_px) * units * quote_to_usd)

                with self._eval_lock:
                    self.orchestrator.evaluate_closed_demo_trade(
                        deal_id=did,
                        exit_price=exit_px,
                        realized_pnl_usd=round(pnl_usd, 2),
                        realized_r=round(realized_r, 3),
                        closed_at=closed_ts,
                        trade_direction=direction,
                    )
                learned_now += 1
                self.learned_closed_trades += 1
                print(
                    f"[AutoLearn] Closed trade {did} ({inst} {direction}) calibrated across 51 specialists: "
                    f"exit={exit_px}, realized_R={realized_r:+.2f}R, pnl_usd={pnl_usd:+.2f}"
                )
            except Exception as exc:
                print(f"[AutoLearn] Failed syncing {did} ({inst}): {type(exc).__name__}: {exc}")
                continue
        return learned_now

    def manage_open_positions_with_ai(self) -> int:
        """
        AI Active Profit-Take & Loss-Guard Lifecycle Manager on 'Account google':
        Uses immutable initial entry/SL from `demo_trades` to compute true 1R without shrinking/exploding:
        - Stage 0.5 (>= +0.55R, STRAT_OU_MEAN_REV_V2 only): BE+0.05R after closed-bar rollover past SMA20
        - Stage 1 (>= +1.00R): trail stopLevel to entry + 0.10R
        - Stage 2 (>= +1.55R): trail stopLevel to lock +0.80R
        - Stage 3 (>= +2.05R): trail stopLevel to lock +1.35R (and extend TP once up to 3.20R)
        - Early Exit (<= -0.65R): close only on strong full-pipeline reversal (P >= 64%, not NO_TRADE), then sync immediately
        """
        broker = self.orchestrator.broker
        if not broker.has_remote_credentials:
            return 0
        summary = broker.get_locked_account_summary()
        if not summary:
            return 0

        epic_to_inst = {v["epic"]: k for k, v in INSTRUMENT_CATALOG.items() if isinstance(v, dict) and "epic" in v}
        managed_actions = 0
        closed_any = False

        for p in summary.get("open_positions", []):
            mk = p.get("market", {})
            po = p.get("position", {})
            if mk.get("marketStatus") != "TRADEABLE":
                continue
            deal_id = str(po.get("dealId") or "")
            epic = str(mk.get("epic") or "")
            epic_norm = epic.removesuffix("_ZERO")
            inst = epic_to_inst.get(epic, epic_to_inst.get(epic_norm, epic_norm))
            direction = str(po.get("direction") or "BUY").upper()
            entry = float(po.get("level") or 0.0)
            sl = po.get("stopLevel")
            tp = po.get("profitLevel")
            bid = float(mk.get("bid") or entry)
            ask = float(mk.get("offer") or mk.get("ask") or entry)
            if not deal_id or entry <= 0 or sl is None:
                continue

            sl_f = float(sl)
            tp_f = float(tp) if tp is not None else None
            cur_px = bid if direction == "BUY" else ask
            sign = 1.0 if direction == "BUY" else -1.0

            db_row = self.db.get_demo_trade_by_deal_id(deal_id)
            if db_row is not None and float(db_row.get("entry_price") or 0.0) > 0 and float(db_row.get("stop_loss") or 0.0) > 0:
                orig_entry = float(db_row["entry_price"])
                orig_sl = float(db_row["stop_loss"])
                one_r_dist = max(abs(orig_entry - orig_sl), orig_entry * 0.0005)
                strat_id = str(db_row.get("strategy_id") or "")
            else:
                raw_sl_dist = abs(entry - sl_f)
                tp_dist = abs(tp_f - entry) if tp_f is not None else raw_sl_dist * 2.0
                one_r_dist = max(raw_sl_dist, tp_dist / 2.0, entry * 0.0008)
                strat_id = ""

            cur_r = (sign * (cur_px - entry)) / max(one_r_dist, 1e-9)

            dec_raw = mk.get("decimalPlacesFactor")
            if dec_raw is not None:
                decimals = int(dec_raw)
            elif "JPY" in inst:
                decimals = 3
            elif inst in ("EURUSD", "GBPUSD", "AUDUSD", "USDCAD"):
                decimals = 5
            else:
                decimals = 2

            step_eps = max(10.0 ** (-decimals), 1e-7)
            min_buf = max(abs(ask - bid) * 1.5, one_r_dist * 0.08)

            def _safe_sl(target_sl: float) -> Optional[float]:
                lvl = round(target_sl, decimals)
                if direction == "BUY":
                    if lvl >= cur_px - min_buf or lvl <= sl_f + step_eps:
                        return None
                else:
                    if lvl <= cur_px + min_buf or lvl >= sl_f - step_eps:
                        return None
                return lvl

            if cur_r >= 2.05:
                cand_sl = _safe_sl(entry + sign * (1.35 * one_r_dist))
                ext_tp = None
                if tp_f is None or abs(tp_f - entry) < 2.85 * one_r_dist:
                    t_cand = round(entry + sign * (3.20 * one_r_dist), decimals)
                    if tp_f is None or (direction == "BUY" and t_cand > tp_f + step_eps) or (direction == "SELL" and t_cand < tp_f - step_eps):
                        ext_tp = t_cand
                if cand_sl is not None and broker.update_open_position_sl_tp(deal_id, cand_sl, ext_tp):
                    managed_actions += 1
                    print(f"[AI-TradeManager] Stage-3 Runner on {inst} ({deal_id}): SL -> {cand_sl} (+1.35R locked), TP -> {ext_tp or tp_f} (live={cur_r:+.2f}R)")
            elif cur_r >= 1.55:
                cand_sl = _safe_sl(entry + sign * (0.80 * one_r_dist))
                if cand_sl is not None and broker.update_open_position_sl_tp(deal_id, cand_sl, None):
                    managed_actions += 1
                    print(f"[AI-TradeManager] Stage-2 Trail on {inst} ({deal_id}): SL -> {cand_sl} (+0.80R locked, live={cur_r:+.2f}R)")
            elif cur_r >= 1.00:
                cand_sl = _safe_sl(entry + sign * (0.10 * one_r_dist))
                if cand_sl is not None and broker.update_open_position_sl_tp(deal_id, cand_sl, None):
                    managed_actions += 1
                    print(f"[AI-TradeManager] Stage-1 Protection on {inst} ({deal_id}): SL -> {cand_sl} (+0.10R BE, live={cur_r:+.2f}R)")
            elif cur_r >= 0.55 and strat_id == "STRAT_OU_MEAN_REV_V2":
                try:
                    closes_m = broker.get_recent_hourly_closes(epic, count=30) if hasattr(broker, "get_recent_hourly_closes") else []
                    if len(closes_m) >= 23:
                        sma20_closed = sum(closes_m[-21:-1]) / 20.0
                        crossed_mean = (direction == "BUY" and cur_px >= sma20_closed) or (direction == "SELL" and cur_px <= sma20_closed)
                        rolling_over = (direction == "BUY" and closes_m[-2] < closes_m[-3]) or (direction == "SELL" and closes_m[-2] > closes_m[-3])
                        cand_sl = _safe_sl(entry + sign * (0.05 * one_r_dist)) if (crossed_mean and rolling_over) else None
                        if cand_sl is not None and broker.update_open_position_sl_tp(deal_id, cand_sl, None):
                            managed_actions += 1
                            print(f"[AI-TradeManager] Mean-Reversion Equilibrium Guard on {inst} ({deal_id}): SL -> {cand_sl} at {cur_r:+.2f}R")
                except Exception:
                    pass
            elif cur_r <= -0.65 and inst in INSTRUMENT_CATALOG:
                try:
                    ctx_chk = fetch_live_capital_market_context(inst, Timeframe.H1, broker)
                    with self._eval_lock:
                        dec_chk = asyncio.run(self.orchestrator.evaluate_opportunity(ctx_chk, force_full_pipeline=True))
                    opp = (direction == "BUY" and dec_chk.direction == "BEARISH") or (
                        direction == "SELL" and dec_chk.direction == "BULLISH"
                    )
                    if (
                        opp
                        and dec_chk.outcome != FinalDecisionOutcome.NO_TRADE
                        and dec_chk.expected_probability >= 0.64
                    ):
                        if broker.close_open_position(deal_id):
                            managed_actions += 1
                            closed_any = True
                            print(
                                f"[AI-TradeManager] Early thesis-invalidation exit on {inst} ({deal_id}) at {cur_r:+.2f}R "
                                f"(opposite 51-agent consensus P={dec_chk.expected_probability:.1%})"
                            )
                except Exception as exc:
                    print(f"[AI-TradeManager] Early exit check failed for {inst} ({deal_id}): {exc}")
                    continue

        if closed_any:
            try:
                self.sync_closed_trades_and_learn()
            except Exception:
                pass
        return managed_actions

    def start_auto_pilot_thread(self) -> None:
        if self._auto_thread is not None and self._auto_thread.is_alive():
            return
        self._stop_event.clear()
        self._auto_thread = threading.Thread(
            target=self._auto_pilot_worker,
            name="QuantAutoPilotWorker",
            daemon=True,
        )
        self._auto_thread.start()

    def _auto_pilot_worker(self) -> None:
        while not self._stop_event.is_set():
            if self.auto_pilot_enabled:
                try:
                    self.run_autonomous_cycle()
                except Exception as exc:
                    print(f"[AutoPilot] Warning during cycle: {type(exc).__name__}: {exc}")
                next_dt = datetime.now(timezone.utc) + timedelta(seconds=self.auto_interval_seconds)
                self.next_auto_scan_at = next_dt.isoformat()
            else:
                self.next_auto_scan_at = None

            # Sleep in 1s increments; every 60s manage open positions & sync closed trades
            waited = 0
            while waited < self.auto_interval_seconds and not self._stop_event.is_set():
                if not self.auto_pilot_enabled:
                    time.sleep(1.0)
                    break
                time.sleep(1.0)
                waited += 1
                if waited % 60 == 0 and waited < self.auto_interval_seconds and self.orchestrator.broker.has_remote_credentials:
                    try:
                        self.sync_closed_trades_and_learn()
                        self.manage_open_positions_with_ai()
                    except Exception:
                        pass

    def run_autonomous_cycle(self) -> Dict[str, Any]:
        """
        Full autonomous multi-market research & execution sweep across all 15 instruments
        on H1 (and H4 when H1 has no signal), reusing H1 data for H4, enforcing noise gates,
        pruning SQLite bloat, and executing ONLY risk-approved setups into 'Account google'.
        """
        self.auto_currently_scanning = True
        cycle_results: List[Dict[str, Any]] = []
        skipped_closed: List[str] = []
        executed_now = 0
        try:
            has_creds = self.orchestrator.broker.has_remote_credentials
            if has_creds:
                try:
                    self.sync_closed_trades_and_learn()
                except Exception as exc:
                    print(f"[AutoPilot] sync_closed_trades_and_learn warning: {type(exc).__name__}: {exc}")
                try:
                    self.manage_open_positions_with_ai()
                except Exception as exc:
                    print(f"[AutoPilot] manage_open_positions_with_ai warning: {type(exc).__name__}: {exc}")

            for inst in INSTRUMENT_CATALOG.keys():
                if self._stop_event.is_set():
                    break
                try:
                    if has_creds:
                        ctx_h1 = fetch_live_capital_market_context(
                            instrument=inst,
                            timeframe=Timeframe.H1,
                            broker=self.orchestrator.broker,
                        )
                        if not ctx_h1.portfolio.broker_healthy:
                            skipped_closed.append(inst)
                            continue

                        with self._eval_lock:
                            dec_h1 = asyncio.run(
                                self.orchestrator.evaluate_opportunity(ctx_h1, force_full_pipeline=False)
                            )
                        cycle_results.append(dec_h1.to_dict())
                        if dec_h1.outcome == FinalDecisionOutcome.APPROVED_DEMO_TRADE and dec_h1.demo_execution_receipt:
                            executed_now += 1
                            continue

                        already_open = any(
                            str(p.get("instrument", "")) == inst for p in ctx_h1.portfolio.open_positions
                        )
                        if not already_open and dec_h1.outcome in (
                            FinalDecisionOutcome.NO_TRADE,
                            FinalDecisionOutcome.WAIT_FOR_CONFIRMATION,
                        ):
                            ctx_alt = dataclasses.replace(ctx_h1, primary_timeframe=Timeframe.H4)
                            with self._eval_lock:
                                dec_alt = asyncio.run(
                                    self.orchestrator.evaluate_opportunity(ctx_alt, force_full_pipeline=False)
                                )
                            cycle_results.append(dec_alt.to_dict())
                            if dec_alt.outcome == FinalDecisionOutcome.APPROVED_DEMO_TRADE and dec_alt.demo_execution_receipt:
                                executed_now += 1
                    else:
                        ctx_sim = build_market_scenario(instrument=inst, timeframe=Timeframe.H1, scenario="LIVE_SCAN", seed=100 + self.auto_cycles_completed)
                        with self._eval_lock:
                            dec_sim = asyncio.run(self.orchestrator.evaluate_opportunity(ctx_sim))
                        cycle_results.append(dec_sim.to_dict())
                except Exception as inst_exc:
                    print(f"[AutoPilot] Instrument {inst} warning: {type(inst_exc).__name__}: {inst_exc}")
                    continue

            self.auto_cycles_completed += 1
            self.auto_trades_executed += executed_now
            self.last_auto_scan_at = utc_now_iso()
            if self.auto_cycles_completed == 1 or self.auto_cycles_completed % 10 == 0:
                try:
                    self.db.prune_and_maintain()
                except Exception as exc:
                    print(f"[DBMaintenance] Cycle prune warning: {type(exc).__name__}: {exc}")
            print(
                f"[AutoPilot] Cycle #{self.auto_cycles_completed} complete at {self.last_auto_scan_at} | "
                f"Evaluations={len(cycle_results)} | SkippedClosed={skipped_closed} | NewTradesExecuted={executed_now}"
            )
            return {
                "cycle": self.auto_cycles_completed,
                "evaluated_count": len(cycle_results),
                "skipped_closed": skipped_closed,
                "new_trades_executed": executed_now,
                "timestamp": self.last_auto_scan_at,
            }
        finally:
            self.auto_currently_scanning = False

    def toggle_autopilot(self, enabled: Optional[bool] = None, interval_seconds: Optional[int] = None) -> Dict[str, Any]:
        if enabled is None:
            self.auto_pilot_enabled = not self.auto_pilot_enabled
        else:
            self.auto_pilot_enabled = bool(enabled)
        if interval_seconds is not None:
            self.auto_interval_seconds = max(60, int(interval_seconds))
        if self.auto_pilot_enabled:
            self.next_auto_scan_at = (
                datetime.now(timezone.utc) + timedelta(seconds=self.auto_interval_seconds)
            ).isoformat()
            self.start_auto_pilot_thread()
        else:
            self.next_auto_scan_at = None
        return self.get_status()

    def get_cached_portfolio(self) -> Dict[str, Any]:
        """Return Capital.com 'Account google' summary cached for 12s with flattened open_positions."""
        now = time.time()
        with self._portfolio_lock:
            cached_data = self._portfolio_cache.get("data")
            if cached_data is not None and (now - float(self._portfolio_cache.get("ts", 0.0))) < 12.0:
                return cached_data

        summary: Optional[Dict[str, Any]] = None
        if self.orchestrator.broker.has_remote_credentials:
            try:
                summary = self.orchestrator.broker.get_locked_account_summary()
            except Exception:
                summary = None

        flattened_positions: List[Dict[str, Any]] = []
        if summary and isinstance(summary, dict):
            for p in summary.get("open_positions", []) or []:
                if not isinstance(p, dict):
                    continue
                pos = p.get("position", p) if isinstance(p.get("position"), dict) else p
                mkt = p.get("market", {}) if isinstance(p.get("market"), dict) else {}
                epic = str(mkt.get("epic") or pos.get("epic") or p.get("epic") or p.get("instrument") or "")
                inst_name = str(
                    mkt.get("instrumentName")
                    or pos.get("instrumentName")
                    or p.get("instrumentName")
                    or p.get("instrument")
                    or epic
                )
                stop_raw = pos.get("stopLevel", p.get("stopLevel", p.get("stop_loss")))
                tp_raw = pos.get("profitLevel", p.get("profitLevel", p.get("take_profit")))
                size_raw = pos.get("size", p.get("size", p.get("units", 0.0)))
                lev_raw = pos.get("leverage", p.get("leverage", 1.0))
                entry_raw = pos.get("level", pos.get("entry", p.get("entry", p.get("entry_price", 0.0))))
                upl_raw = pos.get("upl", pos.get("profit", p.get("upl", 0.0)))
                flattened_positions.append(
                    {
                        "deal_id": str(pos.get("dealId") or pos.get("deal_id") or p.get("deal_id") or ""),
                        "epic": epic,
                        "instrumentName": inst_name,
                        "direction": str(pos.get("direction") or p.get("direction") or "BUY"),
                        "size": float(size_raw or 0.0),
                        "leverage": float(lev_raw or 1.0),
                        "entry": float(entry_raw or 0.0),
                        "stopLevel": float(stop_raw) if stop_raw is not None else None,
                        "profitLevel": float(tp_raw) if tp_raw is not None else None,
                        "upl": float(upl_raw or 0.0),
                    }
                )
            pos_upl_sum = sum(item["upl"] for item in flattened_positions)
            raw_bal = summary.get("balance", {})
            if isinstance(raw_bal, dict):
                # In Capital.com REST v1, `balance` is already Equity (`deposit + profitLoss`)
                bal_num = float(raw_bal.get("balance", 20_000.0) or 20_000.0)
                dep_num = float(raw_bal.get("deposit", bal_num) or bal_num)
                upl_total = float(raw_bal.get("profitLoss", pos_upl_sum) or 0.0)
                available = float(raw_bal.get("available", bal_num) or bal_num)
            else:
                bal_num = float(raw_bal or 20_000.0)
                dep_num = bal_num
                upl_total = float(
                    summary.get("profitLoss", summary.get("upl", pos_upl_sum)) or 0.0
                )
                available = float(summary.get("available", bal_num) or bal_num)

            if flattened_positions and abs(upl_total) < 1e-6 and abs(pos_upl_sum) > 1e-6:
                upl_total = pos_upl_sum

            equity = float(summary.get("equity", 0.0) or 0.0)
            if equity <= 0.0:
                equity = bal_num
            if flattened_positions and abs(bal_num - dep_num) < 1e-6 and abs(upl_total) > 1e-6:
                equity = dep_num + upl_total
            bal_obj = {
                "balance": round(bal_num, 2),
                "deposit": round(dep_num, 2),
                "profitLoss": round(upl_total, 2),
                "available": round(available, 2),
            }
            acct_name_str = str(
                summary.get("account_name")
                or summary.get("accountName")
                or self.orchestrator.broker.target_account_name
            )
            acct_id_str = str(
                summary.get("account_id")
                or summary.get("accountId")
                or self.orchestrator.broker.target_account_id
            )
            portfolio_payload: Dict[str, Any] = {
                "accountId": acct_id_str,
                "accountName": acct_name_str,
                "account_name": acct_name_str,
                "account_id": acct_id_str,
                "currency": str(summary.get("currency", "AUD") or "AUD"),
                "balance": bal_obj,
                "equity": round(equity, 2),
                "available": round(available, 2),
                "profitLoss": round(upl_total, 2),
                "upl": round(upl_total, 2),
                "open_positions": flattened_positions,
                "open_positions_count": len(flattened_positions),
                "open_count": len(flattened_positions),
                "connected": True,
                "mode": "LIVE_CAPITAL_DEMO",
            }
        else:
            for row in self.db.get_open_demo_trades():
                inst = str(row.get("instrument", ""))
                meta = INSTRUMENT_CATALOG.get(inst, {})
                epic = str(meta.get("epic", inst) if isinstance(meta, dict) else inst)
                stop_raw = row.get("stop_loss")
                tp_raw = row.get("take_profit")
                flattened_positions.append(
                    {
                        "deal_id": str(row.get("deal_id", "")),
                        "epic": epic,
                        "instrumentName": inst,
                        "direction": str(row.get("direction", "BUY")),
                        "size": float(row.get("units") or 0.0),
                        "leverage": 1.0,
                        "entry": float(row.get("entry_price") or 0.0),
                        "stopLevel": float(stop_raw) if stop_raw is not None else None,
                        "profitLevel": float(tp_raw) if tp_raw is not None else None,
                        "upl": 0.0,
                    }
                )
            portfolio_payload = {
                "account_name": self.orchestrator.broker.target_account_name,
                "account_id": self.orchestrator.broker.target_account_id,
                "currency": "USD",
                "balance": {
                    "balance": 100_000.0,
                    "deposit": 100_000.0,
                    "profitLoss": 0.0,
                    "available": 100_000.0,
                },
                "equity": 100_000.0,
                "available": 100_000.0,
                "profitLoss": 0.0,
                "upl": 0.0,
                "open_positions": flattened_positions,
                "open_positions_count": len(flattened_positions),
                "open_count": len(flattened_positions),
                "connected": False,
                "mode": "SIMULATED_DEMO_LEDGER",
            }

        with self._portfolio_lock:
            self._portfolio_cache = {"ts": now, "data": portfolio_payload}
        return portfolio_payload

    def get_office_state(self) -> Dict[str, Any]:
        """Unified single-request telemetry snapshot for the 3D Quant Company HQ."""
        recent_decisions = self.db.get_recent_decisions(limit=12)
        latest_decision = recent_decisions[0] if recent_decisions else None
        active_ids = (
            set(latest_decision.get("activated_agent_ids", []))
            if isinstance(latest_decision, dict)
            else set()
        )
        latest_signals = self.db.get_latest_agent_signals()

        enriched_agents: List[Dict[str, Any]] = []
        for agent_row in self.db.get_agent_leaderboard():
            aid = str(agent_row.get("agent_id", ""))
            sig_meta = latest_signals.get(aid, {})
            enriched_agents.append(
                {
                    **agent_row,
                    "active_in_latest": aid in active_ids,
                    "last_direction": str(sig_meta.get("last_direction", "NO_SIGNAL")),
                    "last_confidence": float(sig_meta.get("last_confidence", 0.0)),
                    "last_signal_strength": float(sig_meta.get("last_signal_strength", 0.0)),
                    "last_timestamp": sig_meta.get("last_timestamp"),
                }
            )

        live_news_wire = {
            str(k): {
                "news_sentiment": float(v.get("news_sentiment", 0.0)),
                "politician_insider_score": float(v.get("politician_insider_score", 0.0)),
                "headlines": list(v.get("headlines", []))[:2],
            }
            for k, v in list(_LIVE_NEWS_CACHE.items())
            if isinstance(v, dict)
        }

        return {
            "timestamp": utc_now_iso(),
            "status": self.get_status(),
            "portfolio": self.get_cached_portfolio(),
            "agents": enriched_agents,
            "latest_decision": latest_decision,
            "recent_decisions": recent_decisions[:12],
            "recent_subagents": self.db.get_recent_subagents(limit=12),
            "live_news_wire": live_news_wire,
        }

    def get_status(self) -> Dict[str, Any]:
        agents = self.db.get_agent_leaderboard()
        return {
            "system": "51-Specialist Multi-Agent Quantitative Trading Intelligence Network",
            "version": "2.1.0",
            "total_logical_agents": len(agents),
            "specialist_teams": 8,
            "tier0_continuous_watchers": len(self.orchestrator.registry.get_tier0_watchers()),
            "markets": ["FOREX", "GOLD", "EQUITIES", "CRYPTO"],
            "instruments": list(INSTRUMENT_CATALOG.keys()),
            "execution_environment": "CAPITAL_COM_DEMO_ONLY",
            "locked_demo_subaccount_name": self.orchestrator.broker.target_account_name,
            "locked_demo_subaccount_id": self.orchestrator.broker.target_account_id,
            "real_money_hard_disabled": self.orchestrator.broker.REAL_MONEY_HARD_DISABLED,
            "has_remote_credentials": self.orchestrator.broker.has_remote_credentials,
            "demo_endpoint": self.orchestrator.broker.base_url,
            "decisions_logged": self.db.count_decisions(),
            "auto_pilot_enabled": self.auto_pilot_enabled,
            "auto_interval_seconds": self.auto_interval_seconds,
            "auto_cycles_completed": self.auto_cycles_completed,
            "auto_trades_executed": self.auto_trades_executed,
            "learned_closed_trades": self.learned_closed_trades,
            "auto_currently_scanning": self.auto_currently_scanning,
            "last_auto_scan_at": self.last_auto_scan_at,
            "next_auto_scan_at": self.next_auto_scan_at,
            "mistake_prevention": self.db.get_mistake_prevention_state(cooldown_minutes=180),
            "network_access": self._network_access,
        }

    def evaluate(
        self,
        instrument: str = "XAUUSD",
        timeframe: str = "H1",
        scenario: str = "REAL_CAPITAL_LIVE_MARKET",
        force_full: bool = False,
    ) -> Dict[str, Any]:
        self._seed_counter += 1
        tf = Timeframe(timeframe) if timeframe in Timeframe._value2member_map_ else Timeframe.H1
        if scenario == "REAL_CAPITAL_LIVE_MARKET" and self.orchestrator.broker.has_remote_credentials:
            ctx = fetch_live_capital_market_context(
                instrument=instrument,
                timeframe=tf,
                broker=self.orchestrator.broker,
            )
            with self._eval_lock:
                decision = asyncio.run(
                    self.orchestrator.evaluate_opportunity(ctx, force_full_pipeline=True)
                )
            return decision.to_dict()

        ctx = build_market_scenario(
            instrument=instrument,
            timeframe=tf,
            scenario=scenario,
            seed=42 if scenario != "LIVE_SCAN" else self._seed_counter,
        )
        with self._eval_lock:
            decision = asyncio.run(
                self.orchestrator.evaluate_opportunity(ctx, force_full_pipeline=force_full)
            )
        return decision.to_dict()

    def run_multi_market_scan(self) -> Dict[str, Any]:
        if self.orchestrator.broker.has_remote_credentials:
            results = []
            for inst in INSTRUMENT_CATALOG.keys():
                ctx = fetch_live_capital_market_context(
                    instrument=inst,
                    timeframe=Timeframe.H1,
                    broker=self.orchestrator.broker,
                )
                if not ctx.portfolio.broker_healthy:
                    continue
                with self._eval_lock:
                    dec = asyncio.run(
                        self.orchestrator.evaluate_opportunity(ctx, force_full_pipeline=True)
                    )
                results.append(dec.to_dict())
            return {"scanned_count": len(results), "mode": "REAL_CAPITAL_LIVE_MARKET", "results": results}

        scan_plan = [
            ("XAUUSD", Timeframe.H1, "GOLD_TREND_BREAKOUT"),
            ("EURUSD", Timeframe.H1, "FX_CHOPPY_NO_TRADE"),
            ("BTCUSD", Timeframe.H1, "CRYPTO_VOL_SHOCK_SUBAGENT"),
            ("GBPUSD", Timeframe.H1, "NEWS_EMBARGO_RISK_VETO"),
        ]
        results = []
        for idx, (inst, tf, scen) in enumerate(scan_plan):
            ctx = build_market_scenario(instrument=inst, timeframe=tf, scenario=scen, seed=42 + idx)
            with self._eval_lock:
                dec = asyncio.run(self.orchestrator.evaluate_opportunity(ctx))
            results.append(dec.to_dict())
        return {"scanned_count": len(results), "mode": "SIMULATED_SCENARIOS", "results": results}

    def post_trade_update(
        self, deal_id: str, exit_price: float, realized_pnl_usd: float, realized_r: float
    ) -> Dict[str, Any]:
        with self._eval_lock:
            return self.orchestrator.evaluate_closed_demo_trade(
                deal_id=deal_id,
                exit_price=exit_price,
                realized_pnl_usd=realized_pnl_usd,
                realized_r=realized_r,
            )


def make_http_handler(service: QuantNetworkService):
    class QuantRequestHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_bytes(
            self,
            body: bytes,
            content_type: str,
            status: int = 200,
            cache_control: Optional[str] = None,
        ) -> None:
            try:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                if cache_control:
                    self.send_header("Cache-Control", cache_control)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError, OSError):
                pass

        def _send_json(self, payload: Any, status: int = 200) -> None:
            body = json.dumps(payload, indent=2).encode("utf-8")
            self._send_bytes(body, "application/json; charset=utf-8", status=status, cache_control="no-store")

        def do_OPTIONS(self) -> None:
            try:
                self.send_response(204)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")
                self.end_headers()
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError, OSError):
                pass

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                if path in ("/", "/index.html"):
                    self._send_bytes((STATIC_DIR / "index.html").read_bytes(), "text/html; charset=utf-8")
                    return
                if path in ("/forex", "/forex_desk", "/forex_desk.html"):
                    fx_file = STATIC_DIR / "forex_desk.html"
                    if not fx_file.exists():
                        self._send_json({"error": "forex_desk.html not found"}, status=404)
                        return
                    self._send_bytes(fx_file.read_bytes(), "text/html; charset=utf-8", cache_control="no-store")
                    return
                if path == "/api/forex/dashboard":
                    self._send_json(service.forex_desk.get_dashboard())
                    return
                if path in ("/office", "/office3d", "/office3d.html"):
                    office_file = STATIC_DIR / "office3d.html"
                    if not office_file.exists():
                        self._send_json({"error": "office3d.html not found"}, status=404)
                        return
                    self._send_bytes(office_file.read_bytes(), "text/html; charset=utf-8", cache_control="no-store")
                    return
                if path == "/static/three.min.js":
                    js_file = STATIC_DIR / "three.min.js"
                    if not js_file.exists():
                        self._send_json({"error": "three.min.js not found"}, status=404)
                        return
                    self._send_bytes(js_file.read_bytes(), "application/javascript; charset=utf-8")
                    return
                if path.startswith("/static/"):
                    rel_name = path[len("/static/"):]
                    candidate = (STATIC_DIR / rel_name).resolve()
                    if candidate.parent == STATIC_DIR.resolve() and candidate.is_file():
                        mime_map = {
                            ".js": "application/javascript; charset=utf-8",
                            ".html": "text/html; charset=utf-8",
                            ".css": "text/css; charset=utf-8",
                            ".json": "application/json; charset=utf-8",
                            ".svg": "image/svg+xml",
                            ".png": "image/png",
                        }
                        self._send_bytes(
                            candidate.read_bytes(),
                            mime_map.get(candidate.suffix.lower(), "application/octet-stream"),
                        )
                        return
                if path == "/api/office_state":
                    self._send_json(service.get_office_state())
                    return
                if path == "/api/status":
                    self._send_json(service.get_status())
                    return
                if path == "/api/agents":
                    self._send_json({"agents": service.db.get_agent_leaderboard()})
                    return
                if path == "/api/decisions":
                    self._send_json({"decisions": service.db.get_recent_decisions(limit=25)})
                    return
                if path == "/api/subagents":
                    self._send_json({"subagents": service.db.get_recent_subagents(limit=25)})
                    return
                self._send_json({"error": "Not found"}, status=404)
            except Exception as exc:
                self._send_json({"error": f"{type(exc).__name__}: {exc}"}, status=500)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json({"error": "Invalid Content-Length"}, status=400)
                return
            if length < 0 or length > 1_048_576:
                self._send_json({"error": "Payload too large"}, status=413)
                return
            raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
            try:
                body = json.loads(raw) if raw.strip() else {}
            except json.JSONDecodeError:
                self._send_json({"error": "Invalid JSON body"}, status=400)
                return

            try:
                if parsed.path == "/api/forex/scan":
                    self._send_json(service.forex_desk.run_daily_research_scan())
                    return
                if parsed.path == "/api/forex/paper_close":
                    self._send_json(
                        service.forex_desk.close_paper_trade(
                            trade_id=str(body.get("trade_id", "")),
                            exit_price=float(body.get("exit_price", 0.0)),
                        )
                    )
                    return
                if parsed.path == "/api/forex/risk_config":
                    self._send_json(service.forex_desk.update_risk_config(body))
                    return
                if parsed.path == "/api/evaluate":
                    res = service.evaluate(
                        instrument=str(body.get("instrument", "XAUUSD")),
                        timeframe=str(body.get("timeframe", "H1")),
                        scenario=str(body.get("scenario", "REAL_CAPITAL_LIVE_MARKET")),
                        force_full=bool(body.get("force_full", False)),
                    )
                    self._send_json(res)
                    return
                if parsed.path == "/api/scan_24_7":
                    self._send_json(service.run_multi_market_scan())
                    return
                if parsed.path == "/api/toggle_autopilot":
                    enabled = body.get("enabled") if "enabled" in body else None
                    interval = body.get("interval_seconds") if "interval_seconds" in body else None
                    self._send_json(service.toggle_autopilot(enabled=enabled, interval_seconds=interval))
                    return
                if parsed.path == "/api/post_trade":
                    res = service.post_trade_update(
                        deal_id=str(body.get("deal_id", "")),
                        exit_price=float(body.get("exit_price", 0.0)),
                        realized_pnl_usd=float(body.get("realized_pnl_usd", 0.0)),
                        realized_r=float(body.get("realized_r", 1.5)),
                    )
                    self._send_json(res)
                    return
                self._send_json({"error": "Not found"}, status=404)
            except Exception as exc:
                self._send_json({"error": f"{type(exc).__name__}: {exc}"}, status=500)

    return QuantRequestHandler


def create_fastapi_app(db_path: str | Path = "quant_intelligence.db") -> Any:
    """Optional FastAPI ASGI factory when `fastapi` is installed."""
    from fastapi import FastAPI, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import HTMLResponse, Response

    svc = QuantNetworkService(db_path=db_path)
    app = FastAPI(title="51-Specialist Quantitative Trading Intelligence Network", version="2.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (STATIC_DIR / "index.html").read_text(encoding="utf-8")

    @app.get("/forex", response_class=HTMLResponse)
    @app.get("/forex_desk", response_class=HTMLResponse)
    @app.get("/forex_desk.html", response_class=HTMLResponse)
    def forex_desk_ui() -> str:
        fx_file = STATIC_DIR / "forex_desk.html"
        if not fx_file.exists():
            raise HTTPException(status_code=404, detail="forex_desk.html not found")
        return fx_file.read_text(encoding="utf-8")

    @app.get("/api/forex/dashboard")
    def forex_dashboard() -> Dict[str, Any]:
        return svc.forex_desk.get_dashboard()

    @app.post("/api/forex/scan")
    def forex_scan() -> Dict[str, Any]:
        return svc.forex_desk.run_daily_research_scan()

    @app.post("/api/forex/paper_close")
    def forex_paper_close(payload: Dict[str, Any]) -> Dict[str, Any]:
        return svc.forex_desk.close_paper_trade(
            trade_id=str(payload.get("trade_id", "")),
            exit_price=float(payload.get("exit_price", 0.0)),
        )

    @app.post("/api/forex/risk_config")
    def forex_risk_config(payload: Dict[str, Any]) -> Dict[str, Any]:
        return svc.forex_desk.update_risk_config(payload)

    @app.get("/office", response_class=HTMLResponse)
    @app.get("/office3d", response_class=HTMLResponse)
    @app.get("/office3d.html", response_class=HTMLResponse)
    def office_3d() -> str:
        office_file = STATIC_DIR / "office3d.html"
        if not office_file.exists():
            raise HTTPException(status_code=404, detail="office3d.html not found")
        return office_file.read_text(encoding="utf-8")

    @app.get("/static/three.min.js")
    def static_three_js() -> Response:
        js_file = STATIC_DIR / "three.min.js"
        if not js_file.exists():
            raise HTTPException(status_code=404, detail="three.min.js not found")
        return Response(
            content=js_file.read_bytes(),
            media_type="application/javascript; charset=utf-8",
        )

    @app.get("/api/office_state")
    def office_state() -> Dict[str, Any]:
        return svc.get_office_state()

    @app.get("/api/status")
    def status() -> Dict[str, Any]:
        return svc.get_status()

    @app.get("/api/agents")
    def agents() -> Dict[str, Any]:
        return {"agents": svc.db.get_agent_leaderboard()}

    @app.get("/api/decisions")
    def decisions() -> Dict[str, Any]:
        return {"decisions": svc.db.get_recent_decisions(limit=25)}

    @app.get("/api/subagents")
    def subagents() -> Dict[str, Any]:
        return {"subagents": svc.db.get_recent_subagents(limit=25)}

    @app.post("/api/evaluate")
    def evaluate(payload: Dict[str, Any]) -> Dict[str, Any]:
        return svc.evaluate(
            instrument=str(payload.get("instrument", "XAUUSD")),
            timeframe=str(payload.get("timeframe", "H1")),
            scenario=str(payload.get("scenario", "REAL_CAPITAL_LIVE_MARKET")),
            force_full=bool(payload.get("force_full", False)),
        )

    @app.post("/api/scan_24_7")
    def scan_24_7() -> Dict[str, Any]:
        return svc.run_multi_market_scan()

    @app.post("/api/toggle_autopilot")
    def toggle_autopilot(payload: Dict[str, Any]) -> Dict[str, Any]:
        return svc.toggle_autopilot(
            enabled=payload.get("enabled"),
            interval_seconds=payload.get("interval_seconds"),
        )

    @app.post("/api/post_trade")
    def post_trade(payload: Dict[str, Any]) -> Dict[str, Any]:
        return svc.post_trade_update(
            deal_id=str(payload.get("deal_id", "")),
            exit_price=float(payload.get("exit_price", 0.0)),
            realized_pnl_usd=float(payload.get("realized_pnl_usd", 0.0)),
            realized_r=float(payload.get("realized_r", 1.5)),
        )

    return app


def run_http_server(
    host: str = "0.0.0.0",
    port: int = 8765,
    db_path: Optional[str | Path] = None,
    auto_pilot: bool = True,
    auto_interval_seconds: int = 300,
) -> None:
    if os.environ.get("QUANT_DATA_DIR"):
        data_dir = Path(os.environ["QUANT_DATA_DIR"])
    elif Path("/data").is_dir() and os.access("/data", os.W_OK):
        data_dir = Path("/data")
    else:
        data_dir = Path(__file__).resolve().parent / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    resolved_db = db_path or (data_dir / "quant_intelligence.db")
    service = QuantNetworkService(
        db_path=resolved_db,
        auto_pilot_enabled=auto_pilot,
        auto_interval_seconds=auto_interval_seconds,
        port=port,
    )
    if not service.db.get_recent_decisions(limit=1) and not auto_pilot:
        service.run_multi_market_scan()

    server = ThreadingHTTPServer((host, port), make_http_handler(service))
    server.daemon_threads = True

    def _graceful_shutdown(*_args: Any) -> None:
        service._stop_event.set()
        threading.Thread(target=server.shutdown, daemon=True).start()

    try:
        signal.signal(signal.SIGTERM, _graceful_shutdown)
    except Exception:
        pass

    net_info = service._network_access
    print(f"[QuantNetwork] 51-Specialist Control Center bound on {host}:{port} (Local: http://127.0.0.1:{port})")
    if net_info.get("lan_office_url"):
        print(f"[QuantNetwork] Mobile LAN 3D Office URL : {net_info['lan_office_url']}")
    if net_info.get("tailscale_office_url"):
        print(f"[QuantNetwork] Tailscale 3D Office URL  : {net_info['tailscale_office_url']}")
    print(
        f"[QuantNetwork] Execution Lock: CAPITAL.COM DEMO ONLY -> "
        f"{service.orchestrator.broker.target_account_name} ({service.orchestrator.broker.target_account_id})"
    )
    if auto_pilot:
        print(
            f"[AutoPilot] ENABLED — Autonomous 15-market (H1+H4) research & 60s trade protection every "
            f"{service.auto_interval_seconds // 60} min ({service.auto_interval_seconds}s)"
        )
        service.start_auto_pilot_thread()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        service._stop_event.set()
    finally:
        server.server_close()


if __name__ == "__main__":
    run_http_server()
