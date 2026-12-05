"""
Capital.com DEMO-Only Execution Adapter — Hard-Locked to Sub-Account "Account google".

CRITICAL SAFETY LOCKS:
1. Real-money execution is HARD-DISABLED (`REAL_MONEY_HARD_DISABLED = True`).
   Any attempt to pass a live Capital.com endpoint (`api-capital.backend-capital.com`
   without `demo-`) or `allow_live=True` immediately raises `RealMoneyExecutionBlockedError`.
2. Sub-account isolation is HARD-LOCKED strictly to the demo sub-account named
   `Account google` (`333550737915466014`). Other demo sub-accounts (`Account 1`,
   `Account 2`, `Account 3`, etc.) are strictly off-limits: every remote session
   verifies `Account google` exists, switches active context via `PUT /session`,
   and confirms `GET /session` `currentAccountId == "333550737915466014"` before
   any order is transmitted.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timedelta, timezone
from decimal import Decimal, ROUND_DOWN
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .database import IntelligenceDatabase
from .market_data import INSTRUMENT_CATALOG
from .schemas import RiskVetoDecision, StrategyCandidate, utc_now_iso


class RealMoneyExecutionBlockedError(PermissionError):
    """Raised immediately if any code path attempts non-DEMO / real-money execution."""


class UnauthorizedSubAccountError(PermissionError):
    """Raised immediately if any code path targets a sub-account other than 'Account google'."""


class CapitalComDemoAdapter:
    """Strictly DEMO-locked Capital.com execution client isolated to 'Account google'."""

    OFFICIAL_DEMO_BASE_URL = "https://demo-api-capital.backend-capital.com/api/v1"
    REAL_MONEY_HARD_DISABLED: bool = True
    LOCKED_DEMO_ACCOUNT_NAME: str = "Account google"
    LOCKED_DEMO_ACCOUNT_ID: str = "333550737915466014"

    def __init__(
        self,
        db: IntelligenceDatabase,
        base_url: str = OFFICIAL_DEMO_BASE_URL,
        allow_live: bool = False,
        target_account_name: str = LOCKED_DEMO_ACCOUNT_NAME,
        target_account_id: str = LOCKED_DEMO_ACCOUNT_ID,
    ) -> None:
        if allow_live or self.REAL_MONEY_HARD_DISABLED is not True:
            raise RealMoneyExecutionBlockedError(
                "Real-money execution is strictly disabled by system constitution. "
                "Only Capital.com DEMO execution is permitted."
            )
        normalized = base_url.strip().lower()
        if "demo-api-capital.backend-capital.com" not in normalized:
            raise RealMoneyExecutionBlockedError(
                f"Blocked unsafe endpoint '{base_url}'. Only '{self.OFFICIAL_DEMO_BASE_URL}' is permitted."
            )
        if (
            target_account_name.strip().lower() != self.LOCKED_DEMO_ACCOUNT_NAME.lower()
            or target_account_id.strip() != self.LOCKED_DEMO_ACCOUNT_ID
        ):
            raise UnauthorizedSubAccountError(
                f"Sub-account lock violation: only '{self.LOCKED_DEMO_ACCOUNT_NAME}' "
                f"({self.LOCKED_DEMO_ACCOUNT_ID}) is permitted."
            )

        self.base_url = base_url.rstrip("/")
        self.db = db
        self.api_key = ""
        self.identifier = ""
        self.password = ""
        self.target_account_name = self.LOCKED_DEMO_ACCOUNT_NAME
        self.target_account_id = self.LOCKED_DEMO_ACCOUNT_ID
        self._sess_lock = threading.RLock()
        self._cached_session: Optional[Tuple[float, str, str, Dict[str, Any]]] = None
        self._refresh_credentials()

    def _read_dotenv_values(self) -> Dict[str, str]:
        if "PYTEST_CURRENT_TEST" in os.environ:
            return {}
        pkg_dir = Path(__file__).resolve().parent
        candidates = [
            Path.home() / ".env",
            pkg_dir.parent / ".env",
            pkg_dir / ".env",
        ]
        values: Dict[str, str] = {}
        for env_path in candidates:
            if not env_path.is_file():
                continue
            try:
                for raw_line in env_path.read_text(encoding="utf-8").splitlines():
                    line = raw_line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    key, val = line.split("=", 1)
                    values[key.strip()] = val.strip().strip('"').strip("'")
            except OSError:
                continue
        return values

    def _refresh_credentials(self) -> None:
        dotenv_vals = self._read_dotenv_values()
        self.api_key = (
            os.environ.get("CAPITAL_DEMO_API_KEY") or dotenv_vals.get("CAPITAL_DEMO_API_KEY", "")
        ).strip()
        self.identifier = (
            os.environ.get("CAPITAL_DEMO_IDENTIFIER") or dotenv_vals.get("CAPITAL_DEMO_IDENTIFIER", "")
        ).strip()
        self.password = (
            os.environ.get("CAPITAL_DEMO_PASSWORD") or dotenv_vals.get("CAPITAL_DEMO_PASSWORD", "")
        ).strip()

        cfg_name = (
            os.environ.get("CAPITAL_DEMO_ACCOUNT_NAME")
            or dotenv_vals.get("CAPITAL_DEMO_ACCOUNT_NAME", self.LOCKED_DEMO_ACCOUNT_NAME)
        ).strip()
        cfg_id = (
            os.environ.get("CAPITAL_DEMO_ACCOUNT_ID")
            or dotenv_vals.get("CAPITAL_DEMO_ACCOUNT_ID", self.LOCKED_DEMO_ACCOUNT_ID)
        ).strip()
        if (
            cfg_name.lower() != self.LOCKED_DEMO_ACCOUNT_NAME.lower()
            or cfg_id != self.LOCKED_DEMO_ACCOUNT_ID
        ):
            raise UnauthorizedSubAccountError(
                f"Blocked attempt to configure non-isolated sub-account '{cfg_name}' ({cfg_id}). "
                f"Trading is restricted exclusively to '{self.LOCKED_DEMO_ACCOUNT_NAME}' ({self.LOCKED_DEMO_ACCOUNT_ID})."
            )
        self.target_account_name = self.LOCKED_DEMO_ACCOUNT_NAME
        self.target_account_id = self.LOCKED_DEMO_ACCOUNT_ID

    @property
    def has_remote_credentials(self) -> bool:
        self._refresh_credentials()
        return bool(self.api_key and self.identifier and self.password)

    def submit_demo_order(
        self,
        decision_id: str,
        instrument: str,
        strategy: StrategyCandidate,
        risk_approval: RiskVetoDecision,
    ) -> Optional[Dict[str, Any]]:
        """
        Submit order ONLY if:
        1. Real-money lock is intact and endpoint is DEMO.
        2. Sub-account lock is verified on 'Account google' (333550737915466014).
        3. Independent Risk Officer explicitly approved (`risk_approval.approved == True` and `not veto_exercised`).
        When remote credentials are configured and broker rejects/fails, returns None without logging a phantom DEMO- row.
        """
        if not risk_approval.approved or risk_approval.veto_exercised:
            raise PermissionError(
                "Execution blocked: Independent Risk Officer approval is mandatory and was NOT granted."
            )
        if risk_approval.approved_position_units <= 0:
            raise ValueError("Execution blocked: approved_position_units must be > 0.")

        epic = INSTRUMENT_CATALOG.get(instrument, {"epic": instrument})["epic"]
        direction = "BUY" if strategy.direction.value == "BULLISH" else "SELL"

        remote_resp: Optional[Dict[str, Any]] = None
        execution_mode = "LOCAL_CAPITAL_DEMO_SIMULATOR"
        executed_units = risk_approval.approved_position_units
        executed_entry = strategy.entry_price
        executed_sl = strategy.stop_loss
        executed_tp = strategy.take_profit
        executed_order_type = strategy.entry_type
        actual_risk_usd = risk_approval.max_loss_usd

        if self.has_remote_credentials:
            remote_resp = self._submit_isolated_account_google_order(
                epic=epic,
                direction=direction,
                strategy=strategy,
                risk_approval=risk_approval,
            )
            if remote_resp is None or not remote_resp.get("deal_id"):
                print(
                    f"[BrokerAdapter] Order NOT executed on Capital.com DEMO for {instrument} ({direction}); "
                    f"skipping phantom DB logging."
                )
                return None
            execution_mode = "CAPITAL_COM_DEMO_REST_API_ACCOUNT_GOOGLE"
            executed_units = float(remote_resp["size"])
            executed_entry = float(remote_resp["entry_price"])
            executed_sl = float(remote_resp["stop_loss"])
            executed_tp = float(remote_resp["take_profit"])
            executed_order_type = str(remote_resp["order_type"])
            if remote_resp.get("actual_risk_usd") is not None:
                actual_risk_usd = float(remote_resp["actual_risk_usd"])

        deal_id = (
            str(remote_resp["deal_id"])
            if (remote_resp and remote_resp.get("deal_id"))
            else f"DEMO-{instrument}-{uuid.uuid4().hex[:10].upper()}"
        )

        self.db.log_demo_trade_open(
            deal_id=deal_id,
            decision_id=decision_id,
            instrument=instrument,
            direction=direction,
            strategy_id=strategy.strategy_id,
            entry_price=executed_entry,
            stop_loss=executed_sl,
            take_profit=executed_tp,
            units=executed_units,
            risk_usd=actual_risk_usd,
        )

        receipt: Dict[str, Any] = {
            "deal_id": deal_id,
            "account_environment": "CAPITAL_COM_DEMO_ONLY",
            "locked_subaccount_name": self.target_account_name,
            "locked_subaccount_id": self.target_account_id,
            "live_money_disabled": True,
            "execution_mode": execution_mode,
            "endpoint": self.base_url,
            "epic": epic,
            "direction": direction,
            "order_type": executed_order_type,
            "units": executed_units,
            "entry_price": executed_entry,
            "stop_loss": executed_sl,
            "take_profit": executed_tp,
            "max_risk_usd": actual_risk_usd,
            "submitted_at": utc_now_iso(),
        }
        if remote_resp:
            receipt["deal_reference"] = remote_resp.get("deal_reference")
            receipt["deal_status"] = remote_resp.get("deal_status")
            receipt["subaccount_currency"] = remote_resp.get("account_currency")
            receipt["subaccount_available_before"] = remote_resp.get("available_before")
        return receipt

    def _request_json_with_retry(
        self,
        method: str,
        rel_url: str,
        payload: Optional[Dict[str, Any]] = None,
        timeout: float = 8.0,
    ) -> Dict[str, Any]:
        """Execute authenticated Capital.com JSON request with 429/5xx backoff and 401 token refresh."""
        data_bytes = json.dumps(payload).encode("utf-8") if payload is not None else None
        for attempt in range(3):
            cst, sec_token, _ = self._open_locked_account_google_session(force_refresh=(attempt > 0 and getattr(self, "_last_401", False)))
            self._last_401 = False  # type: ignore[attr-defined]
            hdrs: Dict[str, str] = {
                "X-CAP-API-KEY": self.api_key,
                "CST": cst,
                "X-SECURITY-TOKEN": sec_token,
            }
            if data_bytes is not None:
                hdrs["Content-Type"] = "application/json"
            req = urllib.request.Request(
                f"{self.base_url}{rel_url}",
                data=data_bytes,
                headers=hdrs,
                method=method,
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    raw = resp.read().decode("utf-8")
                    return json.loads(raw) if raw.strip() else {}
            except urllib.error.HTTPError as err:
                err_body = ""
                try:
                    err_body = err.read().decode("utf-8", errors="ignore")[:240]
                except Exception:
                    pass
                if err.code == 401 and attempt == 0:
                    self._last_401 = True  # type: ignore[attr-defined]
                    with self._sess_lock:
                        self._cached_session = None
                    continue
                if err.code in (429, 502, 503, 504) and attempt < 2:
                    time.sleep(0.8 * (attempt + 1))
                    continue
                raise RuntimeError(f"HTTP {err.code} on {method} {rel_url}: {err_body}") from err
            except (TimeoutError, urllib.error.URLError) as err:
                if method.upper() == "GET" and attempt < 2:
                    time.sleep(0.8 * (attempt + 1))
                    continue
                raise RuntimeError(f"Network/timeout error on {method} {rel_url}: {err}") from err
        return {}

    def _open_locked_account_google_session(self, force_refresh: bool = False) -> Tuple[str, str, Dict[str, Any]]:
        """
        Authenticate and strictly switch/verify session to 'Account google' (333550737915466014).
        Caches active CST/X-SECURITY-TOKEN for 7 minutes (trusting <60s cache to cut /session spam)
        with 429 retry backoff.
        """
        with self._sess_lock:
            now_mono = time.monotonic()
            if not force_refresh and self._cached_session is not None:
                ts_cached, c_cst, c_sec, c_acc = self._cached_session
                age = now_mono - ts_cached
                if age < 60.0 and str(c_acc.get("accountId", "")).strip() == self.LOCKED_DEMO_ACCOUNT_ID:
                    return c_cst, c_sec, c_acc
                if age < 420.0:
                    try:
                        v_req = urllib.request.Request(
                            f"{self.base_url}/session",
                            headers={
                                "X-CAP-API-KEY": self.api_key,
                                "CST": c_cst,
                                "X-SECURITY-TOKEN": c_sec,
                            },
                            method="GET",
                        )
                        with urllib.request.urlopen(v_req, timeout=6.0) as v_r:
                            v_d = json.loads(v_r.read().decode("utf-8"))
                        act_id = str(v_d.get("accountId") or v_d.get("currentAccountId") or "").strip()
                        if act_id == self.LOCKED_DEMO_ACCOUNT_ID:
                            if isinstance(v_d.get("accountInfo"), dict):
                                c_acc = {**c_acc, "balance": v_d["accountInfo"]}
                            self._cached_session = (now_mono, c_cst, c_sec, c_acc)
                            return c_cst, c_sec, c_acc
                    except urllib.error.HTTPError as err:
                        if err.code == 429 and str(c_acc.get("accountId", "")).strip() == self.LOCKED_DEMO_ACCOUNT_ID:
                            return c_cst, c_sec, c_acc
                        self._cached_session = None
                    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
                        self._cached_session = None

            self._refresh_credentials()
            sess_resp_data: Optional[Dict[str, Any]] = None
            cst: Optional[str] = None
            sec_token: Optional[str] = None
            for attempt in range(3):
                sess_req = urllib.request.Request(
                    f"{self.base_url}/session",
                    data=json.dumps({"identifier": self.identifier, "password": self.password}).encode("utf-8"),
                    headers={
                        "X-CAP-API-KEY": self.api_key,
                        "Content-Type": "application/json",
                    },
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(sess_req, timeout=8.0) as resp:
                        cst = resp.headers.get("CST")
                        sec_token = resp.headers.get("X-SECURITY-TOKEN")
                        sess_resp_data = json.loads(resp.read().decode("utf-8"))
                    break
                except urllib.error.HTTPError as err:
                    if err.code in (429, 502, 503, 504) and attempt < 2:
                        time.sleep(1.0 * (attempt + 1))
                        continue
                    raise
            sess_data = sess_resp_data or {}

            if not cst or not sec_token:
                raise PermissionError("Capital.com DEMO session tokens missing.")

            accounts = sess_data.get("accounts", [])
            matched = [
                acc
                for acc in accounts
                if str(acc.get("accountId", "")).strip() == self.LOCKED_DEMO_ACCOUNT_ID
                and str(acc.get("accountName", "")).strip().lower() == self.LOCKED_DEMO_ACCOUNT_NAME.lower()
            ]
            if len(matched) != 1:
                raise UnauthorizedSubAccountError(
                    f"Execution aborted: required demo sub-account '{self.LOCKED_DEMO_ACCOUNT_NAME}' "
                    f"({self.LOCKED_DEMO_ACCOUNT_ID}) not uniquely found on session."
                )
            target_acc = matched[0]

            if str(sess_data.get("currentAccountId", "")).strip() != self.LOCKED_DEMO_ACCOUNT_ID:
                switch_req = urllib.request.Request(
                    f"{self.base_url}/session",
                    data=json.dumps({"accountId": self.LOCKED_DEMO_ACCOUNT_ID}).encode("utf-8"),
                    headers={
                        "X-CAP-API-KEY": self.api_key,
                        "CST": cst,
                        "X-SECURITY-TOKEN": sec_token,
                        "Content-Type": "application/json",
                    },
                    method="PUT",
                )
                with urllib.request.urlopen(switch_req, timeout=8.0) as sw_resp:
                    _ = json.loads(sw_resp.read().decode("utf-8"))

            verify_req = urllib.request.Request(
                f"{self.base_url}/session",
                headers={
                    "X-CAP-API-KEY": self.api_key,
                    "CST": cst,
                    "X-SECURITY-TOKEN": sec_token,
                },
                method="GET",
            )
            with urllib.request.urlopen(verify_req, timeout=8.0) as v_resp:
                v_data = json.loads(v_resp.read().decode("utf-8"))

            active_id = str(v_data.get("accountId") or v_data.get("currentAccountId") or "").strip()
            if active_id != self.LOCKED_DEMO_ACCOUNT_ID:
                raise UnauthorizedSubAccountError(
                    f"Execution aborted: active session accountId '{active_id}' != locked "
                    f"'{self.LOCKED_DEMO_ACCOUNT_ID}' ({self.LOCKED_DEMO_ACCOUNT_NAME})."
                )
            if isinstance(v_data.get("accountInfo"), dict):
                target_acc = {**target_acc, "balance": v_data["accountInfo"]}

            self._cached_session = (now_mono, cst, sec_token, target_acc)
            return cst, sec_token, target_acc

    def get_locked_account_summary(self) -> Optional[Dict[str, Any]]:
        """Read-only helper returning live status of the locked 'Account google' demo sub-account."""
        if not self.has_remote_credentials:
            return None
        try:
            cst, sec_token, target_acc = self._open_locked_account_google_session()
            pos_req = urllib.request.Request(
                f"{self.base_url}/positions",
                headers={
                    "X-CAP-API-KEY": self.api_key,
                    "CST": cst,
                    "X-SECURITY-TOKEN": sec_token,
                },
                method="GET",
            )
            with urllib.request.urlopen(pos_req, timeout=8.0) as p_resp:
                p_data = json.loads(p_resp.read().decode("utf-8"))
            return {
                "accountId": target_acc.get("accountId"),
                "accountName": target_acc.get("accountName"),
                "currency": target_acc.get("currency"),
                "balance": target_acc.get("balance", {}),
                "open_positions_count": len(p_data.get("positions", [])),
                "open_positions": p_data.get("positions", []),
            }
        except (urllib.error.URLError, TimeoutError, OSError, ValueError, PermissionError):
            return None

    def _submit_isolated_account_google_order(
        self,
        epic: str,
        direction: str,
        strategy: StrategyCandidate,
        risk_approval: RiskVetoDecision,
    ) -> Optional[Dict[str, Any]]:
        """
        Submit live DEMO order strictly inside 'Account google' (333550737915466014),
        anchoring stop/profit levels to live Capital.com quote and sizing conservatively
        to 'Account google' available balance.
        """
        try:
            cst, sec_token, target_acc = self._open_locked_account_google_session()
            auth_headers = {
                "X-CAP-API-KEY": self.api_key,
                "CST": cst,
                "X-SECURITY-TOKEN": sec_token,
                "Content-Type": "application/json",
            }

            mkt_req = urllib.request.Request(
                f"{self.base_url}/markets/{epic}",
                headers=auth_headers,
                method="GET",
            )
            with urllib.request.urlopen(mkt_req, timeout=8.0) as m_resp:
                mkt = json.loads(m_resp.read().decode("utf-8"))

            snap = mkt.get("snapshot", {})
            rules = mkt.get("dealingRules", {})
            inst_info = mkt.get("instrument", {})
            if snap.get("marketStatus") != "TRADEABLE":
                return None

            bid = float(snap["bid"])
            offer = float(snap["offer"])
            decimals = int(snap.get("decimalPlacesFactor", 5))
            min_size = float(rules.get("minDealSize", {}).get("value", 1.0))
            size_step = float(rules.get("minSizeIncrement", {}).get("value", min_size))
            min_stop_rule = rules.get("minStopOrProfitDistance", {})
            min_stop_val = float(min_stop_rule.get("value", 0.05))
            live_ref = offer if direction == "BUY" else bid
            if str(min_stop_rule.get("unit", "PERCENTAGE")).upper() == "POINTS":
                min_stop_pct = min_stop_val / max(live_ref, 1e-9)
            else:
                min_stop_pct = min_stop_val / 100.0
            margin_factor_pct = float(inst_info.get("marginFactor", 5.0)) / 100.0

            strat_ref = max(float(strategy.entry_price), 1e-9)
            rel_stop_pct = max(
                abs(float(strategy.entry_price) - float(strategy.stop_loss)) / strat_ref,
                min_stop_pct * 2.5,
                0.0012,
            )
            rel_tp_pct = max(
                abs(float(strategy.take_profit) - float(strategy.entry_price)) / strat_ref,
                rel_stop_pct * max(float(strategy.risk_reward), 1.5),
            )

            if direction == "BUY":
                stop_level = round(bid * (1.0 - rel_stop_pct), decimals)
                profit_level = round(offer * (1.0 + rel_tp_pct), decimals)
            else:
                stop_level = round(offer * (1.0 + rel_stop_pct), decimals)
                profit_level = round(bid * (1.0 - rel_tp_pct), decimals)

            # Scale position size strictly to 'Account google' live equity (`balance` already includes `profitLoss`)
            bal_info = target_acc.get("balance", {})
            total_eq_acc = float(bal_info.get("balance", 1000.0))
            avail_acc = float(bal_info.get("available", total_eq_acc))
            if avail_acc < total_eq_acc * 0.22:
                return None  # Preserve >=22% free-margin safety buffer on Account google

            acct_ccy = str(target_acc.get("currency", "AUD")).upper()
            inst_ccy = str(inst_info.get("currency", "USD")).upper()
            ccy_to_usd = {"USD": 1.0, "AUD": 0.65, "JPY": 0.0064, "CAD": 0.72, "EUR": 1.08, "GBP": 1.28, "CHF": 1.12}
            fx_to_usd = ccy_to_usd.get(inst_ccy, 1.0)
            acct_to_usd = ccy_to_usd.get(acct_ccy, 1.0)
            fx_to_acct = fx_to_usd / max(acct_to_usd, 1e-9)

            risk_floor = 0.25 if total_eq_acc >= 10_000.0 else 0.75
            risk_ceil = 0.45 if total_eq_acc >= 10_000.0 else 1.25
            risk_pct = min(max(float(risk_approval.approved_risk_pct), risk_floor), risk_ceil) / 100.0
            risk_budget_acct = total_eq_acc * risk_pct
            stop_dist_quote = max(abs(live_ref - stop_level), 1e-9)
            loss_per_unit_acct = stop_dist_quote * fx_to_acct
            raw_units_by_risk = risk_budget_acct / max(loss_per_unit_acct, 1e-9)

            margin_share = 0.10 if total_eq_acc >= 10_000.0 else 0.20
            margin_per_unit_acct = live_ref * margin_factor_pct * fx_to_acct
            max_units_by_margin = (avail_acc * margin_share) / max(margin_per_unit_acct, 1e-9)
            target_units = min(raw_units_by_risk, max_units_by_margin)

            if target_units < min_size and (min_size * loss_per_unit_acct) > risk_budget_acct * 1.45:
                return None  # Refuse min-lot execution if it violates risk budget by >45%

            if size_step > 0:
                step_dec = Decimal(str(size_step))
                snapped_dec = (Decimal(str(max(target_units, min_size))) / step_dec).to_integral_value(rounding=ROUND_DOWN) * step_dec
                live_size = float(max(snapped_dec, Decimal(str(min_size))))
            else:
                live_size = max(round(target_units, 4), min_size)

            # Final margin sanity check against 'Account google' available funds
            if live_size * margin_per_unit_acct > avail_acc * 0.50:
                return None

            actual_risk_usd = round(stop_dist_quote * live_size * fx_to_usd, 2)

            pos_payload = {
                "epic": epic,
                "direction": direction,
                "size": live_size,
                "guaranteedStop": False,
                "stopLevel": stop_level,
                "profitLevel": profit_level,
            }
            ord_req = urllib.request.Request(
                f"{self.base_url}/positions",
                data=json.dumps(pos_payload).encode("utf-8"),
                headers=auth_headers,
                method="POST",
            )
            with urllib.request.urlopen(ord_req, timeout=8.0) as ord_resp:
                ord_body = json.loads(ord_resp.read().decode("utf-8"))

            deal_ref = ord_body.get("dealReference")
            if not deal_ref:
                return None

            # Confirm deal acceptance & resolve opened position dealId on 'Account google'
            deal_id = str(deal_ref)
            deal_status = "SUBMITTED"
            fill_price = live_ref
            conf_req = urllib.request.Request(
                f"{self.base_url}/confirms/{deal_ref}",
                headers=auth_headers,
                method="GET",
            )
            with urllib.request.urlopen(conf_req, timeout=8.0) as c_resp:
                conf = json.loads(c_resp.read().decode("utf-8"))
                deal_status = str(conf.get("dealStatus", "ACCEPTED"))
                if deal_status == "REJECTED":
                    return None
                affected = conf.get("affectedDeals") or []
                if affected and isinstance(affected, list) and affected[0].get("dealId"):
                    deal_id = str(affected[0]["dealId"])
                elif conf.get("dealId"):
                    deal_id = str(conf["dealId"])
                if conf.get("level"):
                    fill_price = float(conf["level"])

            return {
                "deal_id": deal_id,
                "deal_reference": str(deal_ref),
                "deal_status": deal_status,
                "order_type": "MARKET",
                "size": live_size,
                "entry_price": fill_price,
                "stop_loss": stop_level,
                "take_profit": profit_level,
                "actual_risk_usd": actual_risk_usd,
                "account_currency": acct_ccy,
                "available_before": avail_acc,
            }
        except (UnauthorizedSubAccountError, RealMoneyExecutionBlockedError):
            raise
        except urllib.error.HTTPError as herr:
            try:
                body_txt = herr.read().decode("utf-8", errors="ignore")[:240]
            except Exception:
                body_txt = ""
            print(f"[BrokerAdapter] Order rejected HTTP {herr.code} on {epic} ({direction}): {body_txt}")
            return None
        except (urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError) as exc:
            print(f"[BrokerAdapter] Order failed on {epic} ({direction}): {type(exc).__name__}: {exc}")
            return None

    def get_recent_closed_activities(self, hours_back: int = 36) -> List[Dict[str, Any]]:
        """Query Capital.com /history/activity in <=23h chunks to resolve exact closed levels & timestamps."""
        if not self.has_remote_credentials:
            return []
        now_utc = datetime.now(timezone.utc)
        start_utc = now_utc - timedelta(hours=max(1, hours_back))
        activities: List[Dict[str, Any]] = []
        cur = start_utc
        while cur < now_utc:
            nxt = min(cur + timedelta(hours=23), now_utc)
            f_s = cur.strftime("%Y-%m-%dT%H:%M:%S")
            t_s = nxt.strftime("%Y-%m-%dT%H:%M:%S")
            try:
                res = self._request_json_with_retry("GET", f"/history/activity?from={f_s}&to={t_s}&detailed=true")
                activities.extend(res.get("activities", []) or [])
            except Exception:
                pass
            cur = nxt + timedelta(seconds=1)
        return activities

    def get_recent_trade_transactions(self, hours_back: int = 36) -> List[Dict[str, Any]]:
        """Query Capital.com /history/transactions in <=23h chunks for exact realized account-currency PnL."""
        if not self.has_remote_credentials:
            return []
        now_utc = datetime.now(timezone.utc)
        start_utc = now_utc - timedelta(hours=max(1, hours_back))
        txs: List[Dict[str, Any]] = []
        cur = start_utc
        while cur < now_utc:
            nxt = min(cur + timedelta(hours=23), now_utc)
            f_s = cur.strftime("%Y-%m-%dT%H:%M:%S")
            t_s = nxt.strftime("%Y-%m-%dT%H:%M:%S")
            try:
                res = self._request_json_with_retry("GET", f"/history/transactions?from={f_s}&to={t_s}")
                for item in res.get("transactions", []) or []:
                    if item.get("transactionType") == "TRADE":
                        txs.append(item)
            except Exception:
                pass
            cur = nxt + timedelta(seconds=1)
        return txs

    def get_recent_hourly_closes(self, epic: str, count: int = 30) -> List[float]:
        """Lightweight single-endpoint hourly close fetch for active trade management."""
        if not self.has_remote_credentials:
            return []
        try:
            res = self._request_json_with_retry("GET", f"/prices/{epic}?resolution=HOUR&max={int(count)}")
            closes = []
            for bar in res.get("prices", []) or []:
                cp = bar.get("closePrice", {})
                if "bid" in cp and "ask" in cp:
                    closes.append(0.5 * (float(cp["bid"]) + float(cp["ask"])))
            return closes
        except Exception:
            return []

    def get_lightweight_mid_quote(self, epic: str) -> Optional[float]:
        """Fetch current mid quote with a single /markets/{epic} call."""
        if not self.has_remote_credentials:
            return None
        try:
            mkt = self._request_json_with_retry("GET", f"/markets/{epic}")
            snap = mkt.get("snapshot", {})
            bid = snap.get("bid")
            offer = snap.get("offer")
            if bid is not None and offer is not None:
                return 0.5 * (float(bid) + float(offer))
            return None
        except Exception:
            return None

    def update_open_position_sl_tp(
        self,
        deal_id: str,
        stop_level: float,
        profit_level: Optional[float] = None,
    ) -> bool:
        """AI Trade Lifecycle Manager: actively trail stopLevel (and optional profitLevel) inside Account google."""
        if not self.has_remote_credentials or not deal_id or deal_id.startswith("DEMO-"):
            return False
        payload: Dict[str, Any] = {
            "guaranteedStop": False,
            "stopLevel": stop_level,
        }
        if profit_level is not None:
            payload["profitLevel"] = profit_level
        try:
            self._request_json_with_retry("PUT", f"/positions/{deal_id}", payload=payload, timeout=8.0)
            return True
        except Exception as exc:
            print(f"[BrokerAdapter] update_open_position_sl_tp failed for {deal_id}: {exc}")
            return False

    def close_open_position(self, deal_id: str) -> bool:
        """AI Trade Lifecycle Manager: proactively exit invalidated position inside Account google."""
        if not self.has_remote_credentials or not deal_id or deal_id.startswith("DEMO-"):
            return False
        try:
            self._request_json_with_retry("DELETE", f"/positions/{deal_id}", timeout=8.0)
            return True
        except Exception as exc:
            print(f"[BrokerAdapter] close_open_position failed for {deal_id}: {exc}")
            return False
