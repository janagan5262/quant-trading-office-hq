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
import sqlite3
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
        self._persistent_conn: Optional[sqlite3.Connection] = None
        if self.db_path == ":memory:":
            self._persistent_conn = sqlite3.connect(":memory:", check_same_thread=False)
            self._persistent_conn.row_factory = sqlite3.Row
        else:
            parent = Path(self.db_path).parent
            try:
                if not parent.exists():
                    parent.mkdir(parents=True, exist_ok=True)
                test_conn = sqlite3.connect(self.db_path, timeout=5.0, check_same_thread=False)
                test_conn.execute("PRAGMA journal_mode=MEMORY;")
                test_conn.execute("CREATE TABLE IF NOT EXISTS _probe (x INT);")
                test_conn.close()
            except (OSError, sqlite3.OperationalError):
                # Graceful fallback when running on OneDrive/AppContainer restricted lock mounts
                self.db_path = ":memory:"
                self._persistent_conn = sqlite3.connect(":memory:", check_same_thread=False)
                self._persistent_conn.row_factory = sqlite3.Row
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        if self._persistent_conn is not None:
            return self._persistent_conn
        conn = sqlite3.connect(self.db_path, timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=MEMORY;")
        conn.execute("PRAGMA synchronous=NORMAL;")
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
        conn = self._connect()
        try:
            for r in reports:
                conn.execute(
                    """
                    INSERT INTO research_history (
                        decision_id, timestamp, instrument, timeframe, agent_id, report_json
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        decision_id,
                        r.analysis_timestamp,
                        r.instrument,
                        r.timeframe.value,
                        r.agent_id,
                        json.dumps(r.to_dict()),
                    ),
                )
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
    ) -> Dict[str, Any]:
        """
        Post-trade learning loop: evaluate every agent's prediction on `decision_id`
        against the realized move, updating Brier calibration, FP/FN counts, and
        slice-level reliability with Bayesian shrinkage (never raw streak chasing).
        """
        realized_dir = 1 if realized_return_r > 0 else (-1 if realized_return_r < 0 else 0)
        if realized_dir == 0:
            return {"updated_agents": 0, "note": "Flat realized return; calibration unchanged."}

        conn = self._connect()
        updated = 0
        try:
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

    def close_demo_trade(
        self, deal_id: str, exit_price: float, realized_pnl_usd: float, realized_r: float
    ) -> Optional[str]:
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
                (utc_now_iso(), exit_price, realized_pnl_usd, realized_r, deal_id),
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

    def get_mistake_prevention_state(self, cooldown_minutes: int = 180) -> Dict[str, Any]:
        """
        Inspect closed live/demo trade outcomes so the orchestrator learns from mistakes
        immediately and avoids repeating whipsaw stop-outs, failing strategies, or cascading losses.
        """
        from datetime import datetime, timezone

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
                "strategy_stats": strategy_stats,
                "rolling_6h_pnl_usd": round(rolling_6h_pnl_usd, 2),
                "total_closed_trades": len(rows),
            }
        except sqlite3.Error:
            return {"cooldowns": {}, "strategy_stats": {}, "rolling_6h_pnl_usd": 0.0, "total_closed_trades": 0}
        finally:
            self._close_if_transient(conn)
