"""
SQLite Persistence & Calibration Database for the 51-Specialist Network.

Tracks:
- Agent registry, versions, clusters, and Bayesian-shrunk reliability weights
- Individual agent predictions, confidences, false positives / false negatives
- Sliced performance by asset, timeframe, market regime, and trading session
- Empirical pairwise agent signal correlation matrix
- Research history, experiment history, strategy lifecycle history, subagent runs
- Full trade decision history and Capital.com DEMO execution / post-trade ledger
"""

from __future__ import annotations

import json
import math
import os
import shutil
import sqlite3
import tempfile
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .schemas import (
    DirectionalAssessment,
    EvidenceReport,
    FinalDecision,
    MarketRegime,
    StrategyCandidate,
    SubagentFinding,
    SubagentSpec,
    utc_now_iso,
)


class IntelligenceDatabase:
    """Thread-safe SQLite store for agent calibration, audit logs, and history."""

    # Prior sample weight prevents recent winning streaks from inflating authority
    BAYESIAN_PRIOR_TRIALS: float = 35.0
    BAYESIAN_PRIOR_ACCURACY: float = 0.52
    BAYESIAN_PRIOR_BRIER: float = 0.24

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        self._db_lock = threading.RLock()
        self._persistent_conn: Optional[sqlite3.Connection] = None
        if self.db_path == ":memory:":
            self._persistent_conn = sqlite3.connect(":memory:", check_same_thread=False)
            self._persistent_conn.row_factory = sqlite3.Row
        else:
            parent = Path(self.db_path).parent
            try:
                if not parent.exists():
                    parent.mkdir(parents=True, exist_ok=True)
                # Self-heal bloated / near-full volumes (e.g., Railway /data volume at 500MB limit) BEFORE any writes/WAL
                try:
                    file_bytes = os.path.getsize(self.db_path) if os.path.exists(self.db_path) else 0
                    free_bytes = shutil.disk_usage(parent).free
                    if file_bytes > 35 * 1024 * 1024 or (file_bytes > 0 and free_bytes < 60 * 1024 * 1024):
                        self.prune_and_maintain(force_compact=True)
                except OSError as exc:
                    print(f"[DBInit] Pre-init disk check warning: {exc}")
                test_conn = sqlite3.connect(self.db_path, timeout=15.0, check_same_thread=False)
                test_conn.execute("PRAGMA temp_store=MEMORY;")
                test_conn.execute("SELECT 1;").fetchone()
                test_conn.close()
                wal_conn = sqlite3.connect(self.db_path, timeout=15.0, check_same_thread=False)
                wal_conn.execute("PRAGMA journal_mode=WAL;")
                wal_conn.execute("PRAGMA synchronous=NORMAL;")
                wal_conn.execute("PRAGMA auto_vacuum=INCREMENTAL;")
                wal_conn.execute("PRAGMA temp_store=MEMORY;")
                wal_conn.execute("PRAGMA busy_timeout=15000;")
                wal_conn.close()
            except (OSError, sqlite3.OperationalError) as exc:
                if "full" in str(exc).lower():
                    print(f"[DBInit] Disk-full recovery triggered: {exc}")
                    try:
                        self.prune_and_maintain(force_compact=True)
                        wal_conn = sqlite3.connect(self.db_path, timeout=15.0, check_same_thread=False)
                        wal_conn.execute("PRAGMA journal_mode=WAL;")
                        wal_conn.execute("PRAGMA synchronous=NORMAL;")
                        wal_conn.execute("PRAGMA auto_vacuum=INCREMENTAL;")
                        wal_conn.execute("PRAGMA temp_store=MEMORY;")
                        wal_conn.execute("PRAGMA busy_timeout=15000;")
                        wal_conn.close()
                    except Exception as rec_exc:
                        print(f"[DBInit] Recovery failed: {type(rec_exc).__name__}: {rec_exc}")
                else:
                    # Graceful fallback only on unwritable / OneDrive-restricted mounts
                    self.db_path = ":memory:"
                    self._persistent_conn = sqlite3.connect(":memory:", check_same_thread=False)
                    self._persistent_conn.row_factory = sqlite3.Row
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        if self._persistent_conn is not None:
            return self._persistent_conn
        conn = sqlite3.connect(self.db_path, timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA temp_store=MEMORY;")
        conn.execute("PRAGMA busy_timeout=15000;")
        return conn

    def _close_if_transient(self, conn: sqlite3.Connection) -> None:
        if self._persistent_conn is None:
            conn.close()

    def _init_schema(self) -> None:
        conn = self._connect()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS agent_metrics (
                    agent_id TEXT PRIMARY KEY,
                    agent_number INTEGER NOT NULL,
                    agent_name TEXT NOT NULL,
                    agent_version TEXT NOT NULL,
                    team TEXT NOT NULL,
                    cluster TEXT NOT NULL,
                    total_predictions INTEGER DEFAULT 0,
                    directional_predictions INTEGER DEFAULT 0,
                    correct_predictions INTEGER DEFAULT 0,
                    false_positives INTEGER DEFAULT 0,
                    false_negatives INTEGER DEFAULT 0,
                    sum_confidence REAL DEFAULT 0.0,
                    sum_brier_error REAL DEFAULT 0.0,
                    decision_quality_contribution REAL DEFAULT 0.0,
                    data_quality_avg REAL DEFAULT 0.95,
                    reproducibility_score REAL DEFAULT 0.98,
                    calibrated_reliability REAL DEFAULT 0.52,
                    evidence_weight REAL DEFAULT 1.0,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS agent_slice_performance (
                    agent_id TEXT NOT NULL,
                    slice_type TEXT NOT NULL, -- ASSET, TIMEFRAME, REGIME, SESSION
                    slice_key TEXT NOT NULL,
                    predictions INTEGER DEFAULT 0,
                    correct INTEGER DEFAULT 0,
                    sum_brier REAL DEFAULT 0.0,
                    slice_reliability REAL DEFAULT 0.52,
                    PRIMARY KEY (agent_id, slice_type, slice_key)
                );

                CREATE TABLE IF NOT EXISTS agent_predictions_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    decision_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    agent_id TEXT NOT NULL,
                    agent_version TEXT NOT NULL,
                    instrument TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    regime TEXT NOT NULL,
                    session TEXT NOT NULL,
                    assessment TEXT NOT NULL,
                    signal_strength REAL NOT NULL,
                    confidence REAL NOT NULL,
                    realized_direction INTEGER, -- +1 up, -1 down, NULL pending
                    brier_error REAL
                );

                CREATE INDEX IF NOT EXISTS idx_agent_predictions_latest
                ON agent_predictions_log (agent_id, id DESC);

                CREATE INDEX IF NOT EXISTS idx_pred_dec_agent
                ON agent_predictions_log (decision_id, agent_id);

                CREATE TABLE IF NOT EXISTS kv_state (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS research_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    decision_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    instrument TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    agent_id TEXT NOT NULL,
                    report_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS experiment_history (
                    experiment_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    experiment_type TEXT NOT NULL,
                    instrument TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    hypothesis TEXT NOT NULL,
                    in_sample_metric REAL NOT NULL,
                    out_of_sample_metric REAL NOT NULL,
                    p_value REAL NOT NULL,
                    passed INTEGER NOT NULL,
                    notes TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS strategy_history (
                    strategy_id TEXT NOT NULL,
                    version_ts TEXT NOT NULL,
                    name TEXT NOT NULL,
                    family TEXT NOT NULL,
                    lifecycle_status TEXT NOT NULL,
                    historical_expectancy_r REAL NOT NULL,
                    oos_sharpe REAL NOT NULL,
                    walk_forward_efficiency REAL NOT NULL,
                    paper_expectancy_r REAL NOT NULL,
                    max_drawdown_pct REAL NOT NULL,
                    profit_factor REAL NOT NULL,
                    sortino REAL NOT NULL,
                    robustness_score REAL NOT NULL,
                    sample_trades INTEGER NOT NULL,
                    PRIMARY KEY (strategy_id, version_ts)
                );

                CREATE TABLE IF NOT EXISTS subagent_runs (
                    subagent_id TEXT PRIMARY KEY,
                    decision_id TEXT NOT NULL,
                    task_type TEXT NOT NULL,
                    title TEXT NOT NULL,
                    scope TEXT NOT NULL,
                    instrument TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    timeout_seconds REAL NOT NULL,
                    max_compute_steps INTEGER NOT NULL,
                    started_at TEXT NOT NULL,
                    completed_at TEXT NOT NULL,
                    elapsed_ms REAL NOT NULL,
                    within_budget INTEGER NOT NULL,
                    completion_met INTEGER NOT NULL,
                    conclusion TEXT NOT NULL,
                    confidence_adjustment REAL NOT NULL,
                    risk_flag INTEGER NOT NULL,
                    summary TEXT NOT NULL,
                    metrics_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS decision_history (
                    decision_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    instrument TEXT NOT NULL,
                    market_class TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    regime TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    strategy_id TEXT,
                    expected_probability REAL NOT NULL,
                    expected_outcome_r REAL NOT NULL,
                    confidence REAL NOT NULL,
                    risk_approved INTEGER NOT NULL,
                    veto_exercised INTEGER NOT NULL,
                    activated_count INTEGER NOT NULL,
                    decision_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS demo_trades (
                    deal_id TEXT PRIMARY KEY,
                    decision_id TEXT NOT NULL,
                    opened_at TEXT NOT NULL,
                    closed_at TEXT,
                    instrument TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    strategy_id TEXT NOT NULL,
                    entry_price REAL NOT NULL,
                    stop_loss REAL NOT NULL,
                    take_profit REAL NOT NULL,
                    units REAL NOT NULL,
                    risk_usd REAL NOT NULL,
                    status TEXT NOT NULL, -- OPEN, CLOSED
                    exit_price REAL,
                    realized_pnl_usd REAL,
                    realized_r REAL
                );
                """
            )
            conn.commit()
        finally:
            self._close_if_transient(conn)

    def register_agent(
        self,
        agent_id: str,
        agent_number: int,
        agent_name: str,
        agent_version: str,
        team: str,
        cluster: str,
        seed_trials: int = 40,
        seed_accuracy: float = 0.55,
        seed_brier: float = 0.22,
    ) -> None:
        """Idempotently register an agent with Shrinkage-calibrated initial baseline."""
        with self._db_lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT agent_id FROM agent_metrics WHERE agent_id = ?", (agent_id,)
                ).fetchone()
                if row is not None:
                    return
                correct = int(round(seed_trials * seed_accuracy))
                fp = max(0, int(round((seed_trials - correct) * 0.55)))
                fn = max(0, seed_trials - correct - fp)
                reliability, weight = self._compute_shrunk_weight(
                    directional_n=seed_trials,
                    correct_n=correct,
                    sum_brier=seed_trials * seed_brier,
                    data_quality=0.96,
                    reproducibility=0.98,
                )
                conn.execute(
                    """
                    INSERT INTO agent_metrics (
                        agent_id, agent_number, agent_name, agent_version, team, cluster,
                        total_predictions, directional_predictions, correct_predictions,
                        false_positives, false_negatives, sum_confidence, sum_brier_error,
                        decision_quality_contribution, data_quality_avg, reproducibility_score,
                        calibrated_reliability, evidence_weight, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        agent_id,
                        agent_number,
                        agent_name,
                        agent_version,
                        team,
                        cluster,
                        seed_trials,
                        seed_trials,
                        correct,
                        fp,
                        fn,
                        seed_trials * seed_accuracy,
                        seed_trials * seed_brier,
                        round((seed_accuracy - 0.5) * 2.0, 4),
                        0.96,
                        0.98,
                        reliability,
                        weight,
                        utc_now_iso(),
                    ),
                )
                conn.commit()
            finally:
                self._close_if_transient(conn)

    @classmethod
    def _compute_shrunk_weight(
        cls,
        directional_n: int,
        correct_n: int,
        sum_brier: float,
        data_quality: float,
        reproducibility: float,
    ) -> Tuple[float, float]:
        """
        Compute Empirical-Bayes shrunk reliability & bounded evidence weight.

        Prevents short winning streaks (e.g. 5/5 wins) from dominating weights:
        with BAYESIAN_PRIOR_TRIALS = 35, 5 wins barely nudges reliability until
        validated across dozens of out-of-sample predictions across regimes.
        """
        n = float(max(0, directional_n))
        shrunk_acc = (correct_n + cls.BAYESIAN_PRIOR_TRIALS * cls.BAYESIAN_PRIOR_ACCURACY) / (
            n + cls.BAYESIAN_PRIOR_TRIALS
        )
        shrunk_brier = (sum_brier + cls.BAYESIAN_PRIOR_TRIALS * cls.BAYESIAN_PRIOR_BRIER) / (
            n + cls.BAYESIAN_PRIOR_TRIALS
        )
        # Brier skill relative to uninformed 0.25 coin-flip baseline
        brier_skill = max(0.0, min(1.0, 1.0 - (shrunk_brier / 0.25)))
        calibrated_reliability = float(
            np.clip(0.65 * shrunk_acc + 0.35 * (0.5 + 0.5 * brier_skill), 0.30, 0.85)
        )
        # Weight bounded strictly in [0.25, 1.65]
        quality_mult = float(np.clip(0.5 * data_quality + 0.5 * reproducibility, 0.5, 1.0))
        weight = float(np.clip((calibrated_reliability / 0.52) * quality_mult, 0.25, 1.65))
        return round(calibrated_reliability, 4), round(weight, 4)

    def get_agent_weight_profile(
        self,
        agent_id: str,
        instrument: str,
        timeframe: str,
        regime: str,
        session: str,
    ) -> Dict[str, float]:
        """Return overall + slice-specific reliability for an agent."""
        conn = self._connect()
        try:
            row = conn.execute(
                """
                SELECT calibrated_reliability, evidence_weight, directional_predictions,
                       correct_predictions, sum_brier_error, data_quality_avg,
                       reproducibility_score
                FROM agent_metrics WHERE agent_id = ?
                """,
                (agent_id,),
            ).fetchone()
            if row is None:
                return {
                    "calibrated_reliability": 0.52,
                    "evidence_weight": 0.90,
                    "slice_multiplier": 1.0,
                }
            slice_Mults: List[float] = []
            for s_type, s_key in (
                ("ASSET", instrument),
                ("TIMEFRAME", timeframe),
                ("REGIME", regime),
                ("SESSION", session),
            ):
                s_row = conn.execute(
                    """
                    SELECT slice_reliability, predictions
                    FROM agent_slice_performance
                    WHERE agent_id = ? AND slice_type = ? AND slice_key = ?
                    """,
                    (agent_id, s_type, s_key),
                ).fetchone()
                if s_row is not None and s_row["predictions"] >= 5:
                    slice_Mults.append(float(s_row["slice_reliability"]) / 0.52)
            slice_mult = float(np.clip(np.mean(slice_Mults), 0.75, 1.25)) if slice_Mults else 1.0
            return {
                "calibrated_reliability": float(row["calibrated_reliability"]),
                "evidence_weight": round(float(row["evidence_weight"]) * slice_mult, 4),
                "slice_multiplier": round(slice_mult, 4),
                "sample_size": int(row["directional_predictions"]),
            }
        finally:
            self._close_if_transient(conn)

    def log_reports_and_predictions(
        self,
        decision_id: str,
        reports: List[EvidenceReport],
        regime: MarketRegime,
        session: str,
    ) -> None:
        # Note: skip high-volume write-only `research_history` JSON blobs to prevent 500MB Railway volume exhaustion;
        # lightweight `agent_predictions_log` preserves full Brier calibration, correlation, and telemetry.
        with self._db_lock:
            conn = self._connect()
            try:
                for r in reports:
                    conn.execute(
                        """
                        INSERT INTO agent_predictions_log (
                            decision_id, timestamp, agent_id, agent_version, instrument,
                            timeframe, regime, session, assessment, signal_strength, confidence
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            decision_id,
                            r.analysis_timestamp,
                            r.agent_id,
                            r.agent_version,
                            r.instrument,
                            r.timeframe.value,
                            regime.value,
                            session,
                            r.directional_assessment.value,
                            r.signal_strength,
                            r.confidence,
                        ),
                    )
                conn.commit()
            finally:
                self._close_if_transient(conn)

    def record_post_trade_evaluation(
        self,
        decision_id: str,
        realized_return_r: float,
        trade_direction: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Post-trade learning loop: evaluate every agent's prediction on `decision_id`
        against the actual realized MARKET move direction (accounting for BUY vs SELL!),
        updating Brier calibration, FP/FN counts, and slice-level reliability with Bayesian shrinkage.
        """
        if realized_return_r == 0:
            return {"updated_agents": 0, "note": "Flat realized return; calibration unchanged."}

        with self._db_lock:
            conn = self._connect()
            updated = 0
            try:
                dir_str = (trade_direction or "").strip().upper()
                if not dir_str:
                    t_row = conn.execute(
                        "SELECT direction FROM demo_trades WHERE decision_id = ? LIMIT 1",
                        (decision_id,),
                    ).fetchone()
                    if t_row is not None:
                        dir_str = str(t_row["direction"] or "").strip().upper()
                    else:
                        d_row = conn.execute(
                            "SELECT direction FROM decision_history WHERE decision_id = ? LIMIT 1",
                            (decision_id,),
                        ).fetchone()
                        if d_row is not None:
                            dir_str = str(d_row["direction"] or "").strip().upper()

                trade_sign = -1 if dir_str in ("SELL", "BEARISH", "SHORT") else 1
                realized_dir = trade_sign * (1 if realized_return_r > 0 else -1)

                rows = conn.execute(
                    """
                    SELECT id, agent_id, instrument, timeframe, regime, session,
                           assessment, confidence
                    FROM agent_predictions_log
                    WHERE decision_id = ? AND realized_direction IS NULL
                    """,
                    (decision_id,),
                ).fetchall()

                for r in rows:
                    assessment = r["assessment"]
                    conf = float(np.clip(r["confidence"], 0.05, 0.95))
                    agent_id = r["agent_id"]

                    if assessment == DirectionalAssessment.BULLISH.value:
                        pred_dir = 1
                    elif assessment == DirectionalAssessment.BEARISH.value:
                        pred_dir = -1
                    else:
                        # Non-directional report: record realized move without penalizing as false signal
                        conn.execute(
                            "UPDATE agent_predictions_log SET realized_direction = ?, brier_error = NULL WHERE id = ?",
                            (realized_dir, r["id"]),
                        )
                        conn.execute(
                            "UPDATE agent_metrics SET total_predictions = total_predictions + 1, updated_at = ? WHERE agent_id = ?",
                            (utc_now_iso(), agent_id),
                        )
                        continue

                    is_correct = 1 if pred_dir == realized_dir else 0
                    prob_assigned = 0.5 + 0.5 * conf
                    brier = (prob_assigned - float(is_correct)) ** 2
                    fp_inc = 1 if (pred_dir == 1 and realized_dir == -1) else 0
                    fn_inc = 1 if (pred_dir == -1 and realized_dir == 1) else 0
                    contrib_delta = (1.0 if is_correct else -1.0) * abs(realized_return_r) * conf

                    conn.execute(
                        "UPDATE agent_predictions_log SET realized_direction = ?, brier_error = ? WHERE id = ?",
                        (realized_dir, brier, r["id"]),
                    )

                    curr = conn.execute(
                        """
                        SELECT directional_predictions, correct_predictions, sum_brier_error,
                               data_quality_avg, reproducibility_score, decision_quality_contribution
                        FROM agent_metrics WHERE agent_id = ?
                        """,
                        (agent_id,),
                    ).fetchone()
                    if curr is not None:
                        new_dir_n = int(curr["directional_predictions"]) + 1
                        new_corr = int(curr["correct_predictions"]) + is_correct
                        new_brier = float(curr["sum_brier_error"]) + brier
                        rel, weight = self._compute_shrunk_weight(
                            directional_n=new_dir_n,
                            correct_n=new_corr,
                            sum_brier=new_brier,
                            data_quality=float(curr["data_quality_avg"]),
                            reproducibility=float(curr["reproducibility_score"]),
                        )
                        new_contrib = round(
                            0.92 * float(curr["decision_quality_contribution"]) + 0.08 * contrib_delta,
                            4,
                        )
                        conn.execute(
                            """
                            UPDATE agent_metrics
                            SET total_predictions = total_predictions + 1,
                                directional_predictions = ?,
                                correct_predictions = ?,
                                false_positives = false_positives + ?,
                                false_negatives = false_negatives + ?,
                                sum_confidence = sum_confidence + ?,
                                sum_brier_error = ?,
                                decision_quality_contribution = ?,
                                calibrated_reliability = ?,
                                evidence_weight = ?,
                                updated_at = ?
                            WHERE agent_id = ?
                            """,
                            (
                                new_dir_n,
                                new_corr,
                                fp_inc,
                                fn_inc,
                                conf,
                                new_brier,
                                new_contrib,
                                rel,
                                weight,
                                utc_now_iso(),
                                agent_id,
                            ),
                        )
                        for s_type, s_key in (
                            ("ASSET", r["instrument"]),
                            ("TIMEFRAME", r["timeframe"]),
                            ("REGIME", r["regime"]),
                            ("SESSION", r["session"]),
                        ):
                            s_curr = conn.execute(
                                """
                                SELECT predictions, correct, sum_brier
                                FROM agent_slice_performance
                                WHERE agent_id = ? AND slice_type = ? AND slice_key = ?
                                """,
                                (agent_id, s_type, s_key),
                            ).fetchone()
                            if s_curr is None:
                                s_n, s_c, s_b = 1, is_correct, brier
                                s_rel, _ = self._compute_shrunk_weight(s_n, s_c, s_b, 0.95, 0.98)
                                conn.execute(
                                    """
                                    INSERT INTO agent_slice_performance
                                    (agent_id, slice_type, slice_key, predictions, correct, sum_brier, slice_reliability)
                                    VALUES (?, ?, ?, ?, ?, ?, ?)
                                    """,
                                    (agent_id, s_type, s_key, s_n, s_c, s_b, s_rel),
                                )
                            else:
                                s_n = int(s_curr["predictions"]) + 1
                                s_c = int(s_curr["correct"]) + is_correct
                                s_b = float(s_curr["sum_brier"]) + brier
                                s_rel, _ = self._compute_shrunk_weight(s_n, s_c, s_b, 0.95, 0.98)
                                conn.execute(
                                    """
                                    UPDATE agent_slice_performance
                                    SET predictions = ?, correct = ?, sum_brier = ?, slice_reliability = ?
                                    WHERE agent_id = ? AND slice_type = ? AND slice_key = ?
                                    """,
                                    (s_n, s_c, s_b, s_rel, agent_id, s_type, s_key),
                                )
                        updated += 1
                conn.commit()
                return {"updated_agents": updated, "realized_direction": realized_dir}
            finally:
                self._close_if_transient(conn)

    def get_empirical_signal_correlation(self, agent_a: str, agent_b: str) -> Optional[float]:
        """Compute empirical correlation of two agents' historical signal_strength where >= 8 co-occurrences exist."""
        if agent_a == agent_b:
            return 1.0
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT a.signal_strength AS sa, b.signal_strength AS sb
                FROM agent_predictions_log a
                JOIN agent_predictions_log b
                  ON a.decision_id = b.decision_id
                WHERE a.agent_id = ? AND b.agent_id = ?
                ORDER BY a.id DESC LIMIT 100
                """,
                (agent_a, agent_b),
            ).fetchall()
            if len(rows) < 8:
                return None
            va = np.array([float(x["sa"]) for x in rows], dtype=float)
            vb = np.array([float(x["sb"]) for x in rows], dtype=float)
            if np.std(va) < 1e-6 or np.std(vb) < 1e-6:
                return 0.0
            corr = float(np.corrcoef(va, vb)[0, 1])
            return max(0.0, corr) if not math.isnan(corr) else 0.0
        finally:
            self._close_if_transient(conn)

    def log_experiment(
        self,
        experiment_id: str,
        experiment_type: str,
        instrument: str,
        timeframe: str,
        hypothesis: str,
        in_sample_metric: float,
        out_of_sample_metric: float,
        p_value: float,
        passed: bool,
        notes: str,
    ) -> None:
        with self._db_lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO experiment_history (
                        experiment_id, timestamp, experiment_type, instrument, timeframe,
                        hypothesis, in_sample_metric, out_of_sample_metric, p_value, passed, notes
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        experiment_id,
                        utc_now_iso(),
                        experiment_type,
                        instrument,
                        timeframe,
                        hypothesis,
                        in_sample_metric,
                        out_of_sample_metric,
                        p_value,
                        1 if passed else 0,
                        notes,
                    ),
                )
                conn.commit()
            finally:
                self._close_if_transient(conn)

    def log_strategy_snapshot(self, strat: StrategyCandidate) -> None:
        with self._db_lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO strategy_history (
                        strategy_id, version_ts, name, family, lifecycle_status,
                        historical_expectancy_r, oos_sharpe, walk_forward_efficiency,
                        paper_expectancy_r, max_drawdown_pct, profit_factor, sortino,
                        robustness_score, sample_trades
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        strat.strategy_id,
                        utc_now_iso(),
                        strat.name,
                        strat.family,
                        strat.lifecycle_status.value,
                        strat.historical_expectancy_r,
                        strat.oos_sharpe,
                        strat.walk_forward_efficiency,
                        strat.paper_trading_expectancy_r,
                        strat.max_drawdown_pct,
                        strat.profit_factor,
                        strat.sortino,
                        strat.robustness_score,
                        strat.sample_trades,
                    ),
                )
                conn.commit()
            finally:
                self._close_if_transient(conn)

    def log_subagent_run(
        self, decision_id: str, spec: SubagentSpec, finding: SubagentFinding
    ) -> None:
        with self._db_lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO subagent_runs (
                        subagent_id, decision_id, task_type, title, scope, instrument,
                        timeframe, timeout_seconds, max_compute_steps, started_at,
                        completed_at, elapsed_ms, within_budget, completion_met,
                        conclusion, confidence_adjustment, risk_flag, summary, metrics_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        finding.subagent_id,
                        decision_id,
                        spec.task_type,
                        spec.title,
                        spec.scope,
                        spec.instrument,
                        spec.timeframe.value,
                        spec.timeout_seconds,
                        spec.max_compute_steps,
                        finding.started_at,
                        finding.completed_at,
                        finding.elapsed_ms,
                        1 if finding.within_budget else 0,
                        1 if finding.completion_met else 0,
                        finding.conclusion.value,
                        finding.confidence_adjustment,
                        1 if finding.risk_flag else 0,
                        finding.summary,
                        json.dumps(finding.metrics),
                    ),
                )
                conn.commit()
            finally:
                self._close_if_transient(conn)

    def log_final_decision(self, decision: FinalDecision) -> None:
        with self._db_lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO decision_history (
                        decision_id, timestamp, instrument, market_class, timeframe,
                        regime, outcome, direction, strategy_id, expected_probability,
                        expected_outcome_r, confidence, risk_approved, veto_exercised,
                        activated_count, decision_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        decision.decision_id,
                        decision.timestamp,
                        decision.instrument,
                        decision.market_class.value,
                        decision.timeframe.value,
                        decision.market_regime.value,
                        decision.outcome.value,
                        decision.direction,
                        decision.strategy_id,
                        decision.expected_probability,
                        decision.expected_outcome_r,
                        decision.confidence,
                        1 if decision.risk_approval.approved else 0,
                        1 if decision.risk_approval.veto_exercised else 0,
                        len(decision.activated_agent_ids),
                        json.dumps(decision.to_dict()),
                    ),
                )
                conn.commit()
            finally:
                self._close_if_transient(conn)

    def log_demo_trade_open(
        self,
        deal_id: str,
        decision_id: str,
        instrument: str,
        direction: str,
        strategy_id: str,
        entry_price: float,
        stop_loss: float,
        take_profit: float,
        units: float,
        risk_usd: float,
    ) -> None:
        with self._db_lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO demo_trades (
                        deal_id, decision_id, opened_at, instrument, direction,
                        strategy_id, entry_price, stop_loss, take_profit, units,
                        risk_usd, status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN')
                    """,
                    (
                        deal_id,
                        decision_id,
                        utc_now_iso(),
                        instrument,
                        direction,
                        strategy_id,
                        entry_price,
                        stop_loss,
                        take_profit,
                        units,
                        risk_usd,
                    ),
                )
                conn.commit()
            finally:
                self._close_if_transient(conn)

    def get_open_demo_trades(self) -> List[Dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM demo_trades WHERE status = 'OPEN' ORDER BY opened_at DESC"
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            self._close_if_transient(conn)

    def get_demo_trade_by_deal_id(self, deal_id: str) -> Optional[Dict[str, Any]]:
        """Look up immutable original trade blueprint (entry, SL, strategy_id, direction) by deal_id."""
        if not deal_id:
            return None
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM demo_trades WHERE deal_id = ? LIMIT 1", (deal_id,)
            ).fetchone()
            if row is None:
                clean = deal_id.removeprefix("p_").removeprefix("o_")
                row = conn.execute(
                    "SELECT * FROM demo_trades WHERE deal_id LIKE ? ORDER BY opened_at DESC LIMIT 1",
                    (f"%{clean}%",),
                ).fetchone()
            return dict(row) if row is not None else None
        except sqlite3.Error:
            return None
        finally:
            self._close_if_transient(conn)

    def close_demo_trade(
        self,
        deal_id: str,
        exit_price: float,
        realized_pnl_usd: float,
        realized_r: float,
        closed_at: Optional[str] = None,
    ) -> Optional[str]:
        with self._db_lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT decision_id FROM demo_trades WHERE deal_id = ?", (deal_id,)
                ).fetchone()
                if row is None:
                    return None
                conn.execute(
                    """
                    UPDATE demo_trades
                    SET closed_at = ?, status = 'CLOSED', exit_price = ?,
                        realized_pnl_usd = ?, realized_r = ?
                    WHERE deal_id = ?
                    """,
                    (closed_at or utc_now_iso(), exit_price, realized_pnl_usd, realized_r, deal_id),
                )
                conn.commit()
                return str(row["decision_id"])
            finally:
                self._close_if_transient(conn)

    def get_agent_leaderboard(self) -> List[Dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT agent_id, agent_number, agent_name, agent_version, team, cluster,
                       total_predictions, directional_predictions, correct_predictions,
                       false_positives, false_negatives, sum_brier_error,
                       decision_quality_contribution, calibrated_reliability, evidence_weight,
                       data_quality_avg, reproducibility_score
                FROM agent_metrics
                ORDER BY agent_number ASC
                """
            ).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                dir_n = max(1, int(d["directional_predictions"]))
                d["accuracy"] = round(int(d["correct_predictions"]) / dir_n, 4)
                d["avg_brier"] = round(float(d["sum_brier_error"]) / dir_n, 4)
                out.append(d)
            return out
        finally:
            self._close_if_transient(conn)

    def get_latest_agent_signals(self) -> Dict[str, Dict[str, Any]]:
        """Return the most recent prediction telemetry row per agent_id."""
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT p.agent_id, p.assessment, p.confidence, p.signal_strength, p.timestamp
                FROM agent_predictions_log p
                INNER JOIN (
                    SELECT agent_id, MAX(id) AS max_id
                    FROM agent_predictions_log
                    GROUP BY agent_id
                ) latest ON p.id = latest.max_id
                """
            ).fetchall()
            return {
                str(r["agent_id"]): {
                    "last_direction": str(r["assessment"]),
                    "last_confidence": round(float(r["confidence"]), 4),
                    "last_signal_strength": round(float(r["signal_strength"]), 4),
                    "last_timestamp": str(r["timestamp"]),
                }
                for r in rows
            }
        except sqlite3.Error:
            return {}
        finally:
            self._close_if_transient(conn)

    def get_recent_decisions(self, limit: int = 25) -> List[Dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT decision_json FROM decision_history ORDER BY timestamp DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [json.loads(r["decision_json"]) for r in rows]
        finally:
            self._close_if_transient(conn)

    def get_recent_subagents(self, limit: int = 25) -> List[Dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM subagent_runs ORDER BY started_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            self._close_if_transient(conn)

    def count_decisions(self) -> int:
        conn = self._connect()
        try:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM decision_history").fetchone()
            return int(row["cnt"]) if row is not None else 0
        except sqlite3.Error:
            return 0
        finally:
            self._close_if_transient(conn)

    def get_kv(self, key: str, default: Optional[str] = None) -> Optional[str]:
        conn = self._connect()
        try:
            row = conn.execute("SELECT value FROM kv_state WHERE key = ?", (key,)).fetchone()
            return str(row["value"]) if row is not None else default
        except sqlite3.Error:
            return default
        finally:
            self._close_if_transient(conn)

    def set_kv(self, key: str, value: str) -> None:
        with self._db_lock:
            conn = self._connect()
            try:
                conn.execute(
                    "INSERT OR REPLACE INTO kv_state (key, value, updated_at) VALUES (?, ?, ?)",
                    (key, str(value), utc_now_iso()),
                )
                conn.commit()
            except sqlite3.Error:
                pass
            finally:
                self._close_if_transient(conn)

    def get_live_risk_metrics(self, current_equity_usd: float) -> Dict[str, Any]:
        """Compute persisted high-water mark, realized 24h/7d PnL, consecutive losses, and open strategies."""
        now_utc = datetime.now(timezone.utc)
        eq_val = max(float(current_equity_usd), 50.0)
        peak_val = eq_val
        realized_24h = 0.0
        realized_7d = 0.0
        consecutive_losses = 0
        active_by_deal: Dict[str, str] = {}

        with self._db_lock:
            conn = self._connect()
            try:
                kv_row = conn.execute(
                    "SELECT value FROM kv_state WHERE key = 'peak_equity_usd'"
                ).fetchone()
                stored_peak = float(kv_row["value"]) if kv_row is not None else eq_val
                peak_val = max(stored_peak, eq_val)
                if kv_row is None or peak_val > stored_peak + 1e-6:
                    conn.execute(
                        "INSERT OR REPLACE INTO kv_state (key, value, updated_at) VALUES (?, ?, ?)",
                        ("peak_equity_usd", f"{peak_val:.4f}", utc_now_iso()),
                    )
                    conn.commit()

                closed_rows = conn.execute(
                    """
                    SELECT realized_pnl_usd, realized_r, closed_at
                    FROM demo_trades
                    WHERE status = 'CLOSED' AND closed_at IS NOT NULL
                    ORDER BY closed_at DESC
                    """
                ).fetchall()

                streak_open = True
                for r in closed_rows:
                    pnl_usd = float(r["realized_pnl_usd"] or 0.0)
                    real_r = float(r["realized_r"] or 0.0)
                    if streak_open:
                        if real_r > 0.05:
                            streak_open = False
                        elif real_r <= -0.25:
                            consecutive_losses += 1
                    try:
                        dt_c = datetime.fromisoformat(str(r["closed_at"]).replace("Z", "+00:00"))
                        if dt_c.tzinfo is None:
                            dt_c = dt_c.replace(tzinfo=timezone.utc)
                        age_h = (now_utc - dt_c).total_seconds() / 3600.0
                        if 0.0 <= age_h <= 24.0:
                            realized_24h += pnl_usd
                        if 0.0 <= age_h <= 168.0:
                            realized_7d += pnl_usd
                    except ValueError:
                        continue

                open_rows = conn.execute(
                    "SELECT deal_id, strategy_id FROM demo_trades WHERE status = 'OPEN'"
                ).fetchall()
                for r in open_rows:
                    did = str(r["deal_id"] or "")
                    sid = str(r["strategy_id"] or "")
                    if did and sid:
                        active_by_deal[did] = sid
            except sqlite3.Error:
                pass
            finally:
                self._close_if_transient(conn)

        return {
            "peak_equity_usd": round(peak_val, 2),
            "realized_daily_pnl_usd": round(realized_24h, 2),
            "realized_weekly_pnl_usd": round(realized_7d, 2),
            "consecutive_losses": int(consecutive_losses),
            "active_strategy_by_deal": active_by_deal,
            "active_strategy_ids": list(active_by_deal.values()),
        }

    @staticmethod
    def _prune_tables_on_conn(
        conn: sqlite3.Connection,
        max_decisions: int,
        max_predictions: int,
        max_subagents: int,
        max_strategies: int,
        max_experiments: int,
    ) -> Tuple[Dict[str, int], set, int, int]:
        """Apply strict retention caps on an open SQLite connection and return counts."""
        deleted: Dict[str, int] = {}
        t_rows = conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        existing_tables = {str(r[0]) for r in t_rows}

        n_trades_src = int(conn.execute("SELECT COUNT(*) FROM demo_trades").fetchone()[0]) if "demo_trades" in existing_tables else 0
        n_agents_src = int(conn.execute("SELECT COUNT(*) FROM agent_metrics").fetchone()[0]) if "agent_metrics" in existing_tables else 0

        if "research_history" in existing_tables:
            cur = conn.execute(
                """
                DELETE FROM research_history
                WHERE id NOT IN (
                    SELECT id FROM research_history ORDER BY id DESC LIMIT 40
                )
                """
            )
            deleted["research_history"] = cur.rowcount

        if "decision_history" in existing_tables:
            if "demo_trades" in existing_tables:
                cur = conn.execute(
                    """
                    DELETE FROM decision_history
                    WHERE decision_id NOT IN (
                        SELECT decision_id FROM decision_history ORDER BY timestamp DESC LIMIT ?
                    )
                    AND decision_id NOT IN (
                        SELECT DISTINCT decision_id FROM demo_trades WHERE status = 'OPEN'
                    )
                    """,
                    (max_decisions,),
                )
            else:
                cur = conn.execute(
                    """
                    DELETE FROM decision_history
                    WHERE decision_id NOT IN (
                        SELECT decision_id FROM decision_history ORDER BY timestamp DESC LIMIT ?
                    )
                    """,
                    (max_decisions,),
                )
            deleted["decision_history"] = cur.rowcount

        if "agent_predictions_log" in existing_tables:
            if "demo_trades" in existing_tables:
                cur = conn.execute(
                    """
                    DELETE FROM agent_predictions_log
                    WHERE id NOT IN (
                        SELECT id FROM agent_predictions_log ORDER BY id DESC LIMIT ?
                    )
                    AND decision_id NOT IN (
                        SELECT DISTINCT decision_id FROM demo_trades WHERE status = 'OPEN'
                    )
                    """,
                    (max_predictions,),
                )
            else:
                cur = conn.execute(
                    """
                    DELETE FROM agent_predictions_log
                    WHERE id NOT IN (
                        SELECT id FROM agent_predictions_log ORDER BY id DESC LIMIT ?
                    )
                    """,
                    (max_predictions,),
                )
            deleted["agent_predictions_log"] = cur.rowcount

        if "subagent_runs" in existing_tables:
            cur = conn.execute(
                """
                DELETE FROM subagent_runs
                WHERE subagent_id NOT IN (
                    SELECT subagent_id FROM subagent_runs ORDER BY started_at DESC LIMIT ?
                )
                """,
                (max_subagents,),
            )
            deleted["subagent_runs"] = cur.rowcount

        if "strategy_history" in existing_tables:
            cur = conn.execute(
                """
                DELETE FROM strategy_history
                WHERE rowid NOT IN (
                    SELECT rowid FROM strategy_history ORDER BY version_ts DESC LIMIT ?
                )
                """,
                (max_strategies,),
            )
            deleted["strategy_history"] = cur.rowcount

        if "experiment_history" in existing_tables:
            cur = conn.execute(
                """
                DELETE FROM experiment_history
                WHERE experiment_id NOT IN (
                    SELECT experiment_id FROM experiment_history ORDER BY timestamp DESC LIMIT ?
                )
                """,
                (max_experiments,),
            )
            deleted["experiment_history"] = cur.rowcount

        conn.commit()
        return deleted, existing_tables, n_trades_src, n_agents_src

    @staticmethod
    def _build_pruned_copy_in_tmp(
        db_file: Path,
        tmp_compact: Path,
        max_decisions: int,
        max_predictions: int,
        max_subagents: int,
        max_strategies: int,
        max_experiments: int,
    ) -> Tuple[Dict[str, int], int, int]:
        """
        Zero-write recovery on source volume: either copy source+WAL into /tmp and
        prune+VACUUM there, or stream-copy retained rows directly into a fresh compacted DB.
        """
        tmp_dir = tmp_compact.parent
        src_size = os.path.getsize(db_file)
        tmp_free = shutil.disk_usage(tmp_dir).free
        src_tmp = tmp_dir / f"quant_src_{os.getpid()}.db"
        for p in (src_tmp, Path(str(src_tmp) + "-wal"), Path(str(src_tmp) + "-shm"), tmp_compact):
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass

        # Strategy A: copy DB (+WAL if present) to /tmp so ZERO writes touch the full volume
        if tmp_free > src_size + 80 * 1024 * 1024:
            try:
                shutil.copy2(db_file, src_tmp)
                wal_src = Path(str(db_file) + "-wal")
                if wal_src.exists() and os.path.getsize(wal_src) > 0:
                    shutil.copy2(wal_src, Path(str(src_tmp) + "-wal"))
                c_src = sqlite3.connect(str(src_tmp), timeout=15.0, check_same_thread=False)
                c_src.execute("PRAGMA temp_store=MEMORY;")
                try:
                    c_src.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                    c_src.execute("PRAGMA journal_mode=DELETE;")
                except sqlite3.Error:
                    pass
                deleted, existing_tables, n_trades_src, n_agents_src = IntelligenceDatabase._prune_tables_on_conn(
                    c_src,
                    max_decisions,
                    max_predictions,
                    max_subagents,
                    max_strategies,
                    max_experiments,
                )
                c_src.close()

                c_vac = sqlite3.connect(str(src_tmp), timeout=15.0, check_same_thread=False)
                c_vac.execute("PRAGMA temp_store=MEMORY;")
                c_vac.execute("VACUUM INTO ?", (str(tmp_compact),))
                c_vac.close()

                for p in (src_tmp, Path(str(src_tmp) + "-wal"), Path(str(src_tmp) + "-shm")):
                    if p.exists():
                        try:
                            p.unlink()
                        except OSError:
                            pass
                return deleted, n_trades_src, n_agents_src
            except Exception as exc:
                print(f"[DBMaintenance] /tmp copy-vacuum fallback triggered: {type(exc).__name__}: {exc}")
                for p in (src_tmp, Path(str(src_tmp) + "-wal"), Path(str(src_tmp) + "-shm"), tmp_compact):
                    if p.exists():
                        try:
                            p.unlink()
                        except OSError:
                            pass

        # Strategy B: ultra-low-/tmp fallback — read-only stream of kept rows directly into tmp_compact
        c_ro = sqlite3.connect(f"file:{db_file.as_posix()}?mode=ro", uri=True, timeout=15.0, check_same_thread=False)
        try:
            c_ro.execute("PRAGMA temp_store=MEMORY;")
            c_ro.execute("PRAGMA query_only=ON;")
            c_ro.execute("SELECT 1 FROM sqlite_master LIMIT 1;").fetchone()
        except sqlite3.Error:
            c_ro.close()
            c_ro = sqlite3.connect(f"file:{db_file.as_posix()}?immutable=1", uri=True, timeout=15.0, check_same_thread=False)
            c_ro.execute("PRAGMA temp_store=MEMORY;")
            c_ro.execute("PRAGMA query_only=ON;")
        c_dst = sqlite3.connect(str(tmp_compact), timeout=15.0, check_same_thread=False)
        c_dst.execute("PRAGMA temp_store=MEMORY;")
        try:
            ddl_rows = c_ro.execute(
                """
                SELECT type, name, sql FROM sqlite_master
                WHERE sql IS NOT NULL AND name NOT LIKE 'sqlite_%'
                ORDER BY CASE WHEN type='table' THEN 0 ELSE 1 END, name
                """
            ).fetchall()
            table_names = [str(r[1]) for r in ddl_rows if str(r[0]) == "table"]
            for _, _, sql_stmt in ddl_rows:
                c_dst.execute(str(sql_stmt))

            n_trades_src = int(c_ro.execute("SELECT COUNT(*) FROM demo_trades").fetchone()[0]) if "demo_trades" in table_names else 0
            n_agents_src = int(c_ro.execute("SELECT COUNT(*) FROM agent_metrics").fetchone()[0]) if "agent_metrics" in table_names else 0

            deleted: Dict[str, int] = {}
            limit_queries = {
                "research_history": "SELECT * FROM research_history ORDER BY id DESC LIMIT 40",
                "decision_history": (
                    "SELECT * FROM decision_history WHERE decision_id IN ("
                    "SELECT decision_id FROM decision_history ORDER BY timestamp DESC LIMIT ? "
                    "UNION SELECT DISTINCT decision_id FROM demo_trades WHERE status='OPEN')"
                    if "demo_trades" in table_names
                    else "SELECT * FROM decision_history ORDER BY timestamp DESC LIMIT ?"
                ),
                "agent_predictions_log": (
                    "SELECT * FROM agent_predictions_log WHERE id IN ("
                    "SELECT id FROM agent_predictions_log ORDER BY id DESC LIMIT ?) "
                    "OR decision_id IN (SELECT DISTINCT decision_id FROM demo_trades WHERE status='OPEN')"
                    if "demo_trades" in table_names
                    else "SELECT * FROM agent_predictions_log ORDER BY id DESC LIMIT ?"
                ),
                "subagent_runs": "SELECT * FROM subagent_runs ORDER BY started_at DESC LIMIT ?",
                "strategy_history": "SELECT * FROM strategy_history ORDER BY version_ts DESC LIMIT ?",
                "experiment_history": "SELECT * FROM experiment_history ORDER BY timestamp DESC LIMIT ?",
            }
            limit_params = {
                "decision_history": (max_decisions,),
                "agent_predictions_log": (max_predictions,),
                "subagent_runs": (max_subagents,),
                "strategy_history": (max_strategies,),
                "experiment_history": (max_experiments,),
            }
            for tbl in table_names:
                total_src = int(c_ro.execute(f'SELECT COUNT(*) FROM "{tbl}"').fetchone()[0])
                if tbl in limit_queries:
                    params = limit_params.get(tbl, ())
                    rows = c_ro.execute(limit_queries[tbl], params).fetchall()
                    deleted[tbl] = max(0, total_src - len(rows))
                else:
                    rows = c_ro.execute(f'SELECT * FROM "{tbl}"').fetchall()
                if rows:
                    placeholders = ",".join(["?"] * len(rows[0]))
                    c_dst.executemany(f'INSERT INTO "{tbl}" VALUES ({placeholders})', rows)
            c_dst.commit()
            return deleted, n_trades_src, n_agents_src
        finally:
            c_ro.close()
            c_dst.close()

    def prune_and_maintain(
        self,
        max_decisions: int = 250,
        max_predictions: int = 8000,
        max_subagents: int = 200,
        max_strategies: int = 300,
        max_experiments: int = 200,
        force_compact: bool = False,
    ) -> Dict[str, Any]:
        """
        Enforce strict SQLite retention caps while preserving 100% of `demo_trades`,
        `agent_metrics`, `agent_slice_performance`, and `kv_state`.
        Zero-write recovery when disk is bloated/full: prunes & compacts completely in `/tmp`,
        verifies integrity and core table counts, then swaps the shrunken file back cleanly.
        """
        with self._db_lock:
            before_bytes = (
                os.path.getsize(self.db_path)
                if self.db_path != ":memory:" and os.path.exists(self.db_path)
                else 0
            )
            deleted: Dict[str, int] = {}
            compacted = False
            after_bytes = before_bytes

            if self.db_path == ":memory:":
                conn = self._connect()
                try:
                    deleted, _, _, _ = self._prune_tables_on_conn(
                        conn, max_decisions, max_predictions, max_subagents, max_strategies, max_experiments
                    )
                finally:
                    self._close_if_transient(conn)
                return {
                    "before_bytes": before_bytes,
                    "after_bytes": after_bytes,
                    "deleted_rows": deleted,
                    "compacted": False,
                }

            db_file = Path(self.db_path)
            free_space = shutil.disk_usage(db_file.parent).free
            need_tmp_offload = (
                force_compact
                or before_bytes > 20 * 1024 * 1024
                or free_space < 80 * 1024 * 1024
            )

            if need_tmp_offload and db_file.exists():
                tmp_compact = Path(tempfile.gettempdir()) / f"quant_compact_{os.getpid()}.db"
                try:
                    deleted, n_trades_src, n_agents_src = self._build_pruned_copy_in_tmp(
                        db_file,
                        tmp_compact,
                        max_decisions,
                        max_predictions,
                        max_subagents,
                        max_strategies,
                        max_experiments,
                    )

                    c_chk = sqlite3.connect(str(tmp_compact), timeout=15.0, check_same_thread=False)
                    try:
                        ok_row = c_chk.execute("PRAGMA integrity_check;").fetchone()
                        if not ok_row or str(ok_row[0]).lower() != "ok":
                            raise RuntimeError(f"integrity_check failed: {ok_row}")
                        chk_tables = {
                            str(r[0])
                            for r in c_chk.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                        }
                        if "demo_trades" in chk_tables:
                            nt = int(c_chk.execute("SELECT COUNT(*) FROM demo_trades").fetchone()[0])
                            if nt != n_trades_src:
                                raise RuntimeError(f"demo_trades count mismatch {nt} != {n_trades_src}")
                        if "agent_metrics" in chk_tables:
                            na = int(c_chk.execute("SELECT COUNT(*) FROM agent_metrics").fetchone()[0])
                            if na != n_agents_src:
                                raise RuntimeError(f"agent_metrics count mismatch {na} != {n_agents_src}")
                        c_chk.execute("PRAGMA auto_vacuum=INCREMENTAL;")
                        c_chk.execute("VACUUM;")
                        c_chk.execute("PRAGMA journal_mode=DELETE;")
                        c_chk.close()
                    except Exception:
                        c_chk.close()
                        raise

                    tmp_size = os.path.getsize(tmp_compact)
                    free_after_check = shutil.disk_usage(db_file.parent).free
                    if free_after_check > tmp_size * 2:
                        stage_path = db_file.with_suffix(".compact")
                        shutil.copy2(tmp_compact, stage_path)
                        for ext in ("-wal", "-shm", "-journal"):
                            side = Path(self.db_path + ext)
                            if side.exists():
                                try:
                                    side.unlink()
                                except OSError:
                                    pass
                        os.replace(stage_path, db_file)
                    else:
                        # Critically low disk (<2x compacted DB): delete bloated DB + sidecars ONLY after tmp passes checks
                        for ext in ("-wal", "-shm", "-journal"):
                            side = Path(self.db_path + ext)
                            if side.exists():
                                try:
                                    side.unlink()
                                except OSError:
                                    pass
                        if db_file.exists():
                            db_file.unlink()
                        shutil.copy2(tmp_compact, db_file)

                    # Restore WAL mode cleanly now that volume has recovered space
                    try:
                        c_wal = sqlite3.connect(self.db_path, timeout=15.0, check_same_thread=False)
                        c_wal.execute("PRAGMA journal_mode=WAL;")
                        c_wal.execute("PRAGMA auto_vacuum=INCREMENTAL;")
                        c_wal.close()
                    except sqlite3.Error:
                        pass

                    compacted = True
                    after_bytes = os.path.getsize(self.db_path)
                    print(
                        f"[DBMaintenance] Compacted {db_file.name}: "
                        f"{before_bytes / (1024 * 1024):.2f} MB -> {after_bytes / (1024 * 1024):.2f} MB "
                        f"(demo_trades={n_trades_src}, agents={n_agents_src})"
                    )
                except Exception as exc:
                    print(f"[DBMaintenance] Compaction warning: {type(exc).__name__}: {exc}")
                finally:
                    if tmp_compact.exists():
                        try:
                            tmp_compact.unlink()
                        except OSError:
                            pass
                    if compacted:
                        return {
                            "before_bytes": before_bytes,
                            "after_bytes": after_bytes,
                            "deleted_rows": deleted,
                            "compacted": True,
                        }

            # In-place lightweight prune when not offloading to /tmp
            conn = self._connect()
            try:
                deleted, _, _, _ = self._prune_tables_on_conn(
                    conn, max_decisions, max_predictions, max_subagents, max_strategies, max_experiments
                )
                try:
                    conn.execute("PRAGMA incremental_vacuum(2000);")
                    conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                except sqlite3.Error:
                    pass
                after_bytes = os.path.getsize(self.db_path) if os.path.exists(self.db_path) else 0
            finally:
                self._close_if_transient(conn)

            return {
                "before_bytes": before_bytes,
                "after_bytes": after_bytes,
                "deleted_rows": deleted,
                "compacted": compacted,
            }

    def get_mistake_prevention_state(
        self,
        cooldown_minutes: int = 180,
        post_close_cooldown_minutes: int = 60,
    ) -> Dict[str, Any]:
        """
        Inspect closed live/demo trade outcomes so the orchestrator learns from mistakes
        immediately and avoids repeating whipsaw stop-outs, premature same-bar re-entries,
        failing strategies, or cascading losses.
        """
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT instrument, direction, strategy_id, realized_pnl_usd, realized_r, closed_at
                FROM demo_trades
                WHERE status = 'CLOSED' AND closed_at IS NOT NULL
                ORDER BY closed_at DESC
                """
            ).fetchall()
            now_utc = datetime.now(timezone.utc)
            cooldowns: Dict[str, Dict[str, Any]] = {}
            post_exit_cooldowns: Dict[str, Dict[str, Any]] = {}
            strat_buckets: Dict[str, List[float]] = {}
            rolling_6h_pnl_usd = 0.0

            for r in rows:
                inst = str(r["instrument"] or "")
                strat = str(r["strategy_id"] or "")
                pnl_usd = float(r["realized_pnl_usd"] or 0.0)
                real_r = float(r["realized_r"] or 0.0)
                closed_str = str(r["closed_at"] or "")
                if strat:
                    strat_buckets.setdefault(strat, []).append(real_r)

                try:
                    dt_closed = datetime.fromisoformat(closed_str.replace("Z", "+00:00"))
                    if dt_closed.tzinfo is None:
                        dt_closed = dt_closed.replace(tzinfo=timezone.utc)
                    mins_ago = (now_utc - dt_closed).total_seconds() / 60.0
                except ValueError:
                    continue

                if 0.0 <= mins_ago <= 360.0:
                    rolling_6h_pnl_usd += pnl_usd
                if 0.0 <= mins_ago <= float(post_close_cooldown_minutes) and inst not in post_exit_cooldowns:
                    post_exit_cooldowns[inst] = {
                        "strategy_id": strat,
                        "direction": str(r["direction"] or ""),
                        "realized_r": round(real_r, 3),
                        "minutes_ago": round(mins_ago, 1),
                    }
                if 0.0 <= mins_ago <= float(cooldown_minutes) and real_r <= -0.40 and inst not in cooldowns:
                    cooldowns[inst] = {
                        "strategy_id": strat,
                        "direction": str(r["direction"] or ""),
                        "realized_r": round(real_r, 3),
                        "minutes_ago": round(mins_ago, 1),
                    }

            strategy_stats = {
                s_id: {
                    "count": len(vals),
                    "avg_r": round(sum(vals) / len(vals), 3),
                    "win_rate": round(sum(1 for v in vals if v > 0) / len(vals), 3),
                }
                for s_id, vals in strat_buckets.items()
                if vals
            }
            return {
                "cooldowns": cooldowns,
                "post_exit_cooldowns": post_exit_cooldowns,
                "strategy_stats": strategy_stats,
                "rolling_6h_pnl_usd": round(rolling_6h_pnl_usd, 2),
                "total_closed_trades": len(rows),
            }
        except sqlite3.Error:
            return {
                "cooldowns": {},
                "post_exit_cooldowns": {},
                "strategy_stats": {},
                "rolling_6h_pnl_usd": 0.0,
                "total_closed_trades": 0,
            }
        finally:
            self._close_if_transient(conn)
