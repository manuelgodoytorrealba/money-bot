from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any


SCHEMA = """
CREATE TABLE IF NOT EXISTS market_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    market_id TEXT NOT NULL,
    question TEXT NOT NULL,
    market_type TEXT NOT NULL,
    implied_probability REAL NOT NULL,
    liquidity REAL NOT NULL,
    snapshot_ts TEXT NOT NULL,
    payload_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS signals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    market_id TEXT NOT NULL,
    prior_probability REAL NOT NULL,
    model_probability REAL NOT NULL,
    confidence_score REAL NOT NULL,
    evidence_trace_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    market_id TEXT NOT NULL,
    action TEXT NOT NULL,
    rationale TEXT NOT NULL,
    model_probability REAL NOT NULL,
    market_probability REAL NOT NULL,
    expected_value REAL NOT NULL,
    edge REAL NOT NULL,
    suggested_size_fraction REAL NOT NULL,
    allowed_size_fraction REAL NOT NULL,
    related_kl_divergence REAL NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS orders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    market_id TEXT NOT NULL,
    status TEXT NOT NULL,
    mode TEXT NOT NULL,
    size_fraction REAL NOT NULL,
    notional REAL NOT NULL,
    price_probability REAL NOT NULL,
    notes TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS fills (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    market_id TEXT NOT NULL,
    pnl REAL NOT NULL,
    resolved_probability REAL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS positions (
    market_id TEXT PRIMARY KEY,
    size_fraction REAL NOT NULL,
    entry_probability REAL NOT NULL,
    notional REAL NOT NULL,
    opened_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS daily_metrics (
    metric_day TEXT PRIMARY KEY,
    trades_count INTEGER NOT NULL,
    realized_pnl REAL NOT NULL,
    expected_value_sum REAL NOT NULL,
    drawdown_fraction REAL NOT NULL,
    win_rate REAL NOT NULL,
    profit_factor REAL NOT NULL,
    brier_score REAL NOT NULL,
    calibration_error REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS recalibration_suggestions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    suggestion_type TEXT NOT NULL,
    current_value REAL,
    suggested_value REAL,
    reason TEXT NOT NULL,
    safe_to_auto_apply INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    applied_at TEXT
);
CREATE TABLE IF NOT EXISTS system_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type TEXT NOT NULL,
    message TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS historical_candles (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL,
    asset TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    open_ts TEXT NOT NULL,
    close_ts TEXT NOT NULL,
    open_price REAL NOT NULL,
    high_price REAL NOT NULL,
    low_price REAL NOT NULL,
    close_price REAL NOT NULL,
    volume REAL NOT NULL,
    quote_volume REAL NOT NULL DEFAULT 0.0,
    trade_count INTEGER NOT NULL DEFAULT 0,
    taker_buy_volume REAL NOT NULL DEFAULT 0.0,
    is_synthetic INTEGER NOT NULL DEFAULT 0,
    dataset_path TEXT NOT NULL DEFAULT '',
    UNIQUE(source, asset, timeframe, open_ts)
);
CREATE TABLE IF NOT EXISTS backtest_runs (
    run_id TEXT PRIMARY KEY,
    run_label TEXT NOT NULL,
    source TEXT NOT NULL,
    assets_json TEXT NOT NULL,
    timeframes_json TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    started_at TEXT NOT NULL,
    completed_at TEXT,
    notes TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS backtest_metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    metric_scope TEXT NOT NULL,
    asset TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    strategy_key TEXT NOT NULL,
    trades_count INTEGER NOT NULL,
    opportunities_count INTEGER NOT NULL,
    realized_pnl REAL NOT NULL,
    expected_value_sum REAL NOT NULL,
    win_rate REAL NOT NULL,
    profit_factor REAL NOT NULL,
    max_drawdown_fraction REAL NOT NULL,
    brier_score REAL NOT NULL,
    calibration_error REAL NOT NULL,
    average_edge REAL NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS backtest_trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    market_id TEXT NOT NULL,
    source TEXT NOT NULL,
    asset TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    opened_at TEXT NOT NULL,
    resolved_at TEXT NOT NULL,
    entry_probability REAL NOT NULL,
    model_probability REAL NOT NULL,
    size_fraction REAL NOT NULL,
    notional REAL NOT NULL,
    outcome INTEGER NOT NULL,
    pnl REAL NOT NULL,
    expected_value REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS error_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    component TEXT NOT NULL,
    severity TEXT NOT NULL,
    message TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS paper_market_state (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    market_id TEXT NOT NULL,
    question TEXT NOT NULL,
    market_type TEXT NOT NULL,
    venue TEXT NOT NULL,
    status TEXT NOT NULL,
    end_date TEXT,
    yes_token_id TEXT,
    no_token_id TEXT,
    implied_probability REAL NOT NULL,
    last_trade_probability REAL,
    liquidity REAL NOT NULL,
    volume REAL NOT NULL,
    snapshot_ts TEXT NOT NULL,
    payload_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS paper_position_marks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    market_id TEXT NOT NULL,
    mark_probability REAL NOT NULL,
    unrealized_pnl REAL NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS runtime_cycles (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    cycle_started_at TEXT NOT NULL,
    cycle_completed_at TEXT,
    status TEXT NOT NULL,
    markets_fetched INTEGER NOT NULL DEFAULT 0,
    markets_reviewed INTEGER NOT NULL DEFAULT 0,
    entered_count INTEGER NOT NULL DEFAULT 0,
    rejected_count INTEGER NOT NULL DEFAULT 0,
    provider_errors_json TEXT NOT NULL DEFAULT '[]',
    summary_json TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS alert_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    alert_key TEXT NOT NULL,
    market_id TEXT NOT NULL DEFAULT '',
    alert_type TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    sent_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_alert_history_key_sent_at
    ON alert_history(alert_key, sent_at DESC);
CREATE TABLE IF NOT EXISTS market_memory (
    market_id TEXT PRIMARY KEY,
    question TEXT NOT NULL DEFAULT '',
    market_type TEXT NOT NULL DEFAULT '',
    first_seen_at TEXT NOT NULL,
    last_seen_at TEXT NOT NULL,
    seen_count INTEGER NOT NULL DEFAULT 0,
    last_decision TEXT NOT NULL DEFAULT '',
    last_rationale TEXT NOT NULL DEFAULT '',
    last_model_probability REAL NOT NULL DEFAULT 0.0,
    last_market_probability REAL NOT NULL DEFAULT 0.0,
    last_edge REAL NOT NULL DEFAULT 0.0,
    last_final_score REAL NOT NULL DEFAULT 0.0,
    last_alert_at TEXT,
    enter_count INTEGER NOT NULL DEFAULT 0,
    reject_count INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS learned_metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    metric_scope TEXT NOT NULL,
    metric_key TEXT NOT NULL,
    sample_count INTEGER NOT NULL DEFAULT 0,
    metric_json TEXT NOT NULL,
    refreshed_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_learned_metrics_scope_key
    ON learned_metrics(metric_scope, metric_key, refreshed_at DESC);
CREATE TABLE IF NOT EXISTS repricing_decision_metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    market_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    strategy_slice TEXT NOT NULL,
    expected_repricing_window_seconds REAL NOT NULL,
    expected_repricing_magnitude REAL NOT NULL,
    edge_half_life_estimate_seconds REAL NOT NULL,
    execution_feasibility_score REAL NOT NULL,
    marketability_score REAL NOT NULL,
    opportunity_age_seconds REAL NOT NULL,
    opportunity_freshness REAL NOT NULL,
    entry_gate_reason TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS paper_position_context (
    market_id TEXT PRIMARY KEY,
    strategy_slice TEXT NOT NULL,
    opened_at TEXT NOT NULL,
    entry_probability REAL NOT NULL,
    model_probability REAL NOT NULL,
    edge_at_entry REAL NOT NULL,
    expected_repricing_window_seconds REAL NOT NULL,
    expected_repricing_magnitude REAL NOT NULL,
    edge_half_life_estimate_seconds REAL NOT NULL,
    execution_feasibility_score_at_entry REAL NOT NULL,
    marketability_score_at_entry REAL NOT NULL,
    spread_at_entry REAL NOT NULL,
    last_updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS paper_position_observations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    market_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    edge REAL NOT NULL,
    mark_probability REAL NOT NULL,
    spread_estimate REAL NOT NULL,
    opportunity_age_seconds REAL NOT NULL,
    captured_fraction_of_expected_repricing REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS paper_position_exits (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    market_id TEXT NOT NULL,
    strategy_slice TEXT NOT NULL,
    opened_at TEXT NOT NULL,
    exited_at TEXT NOT NULL,
    exit_reason TEXT NOT NULL,
    edge_at_entry REAL NOT NULL,
    edge_at_exit REAL NOT NULL,
    edge_after_n_cycles REAL NOT NULL,
    time_to_repricing_seconds REAL NOT NULL,
    time_to_exit_seconds REAL NOT NULL,
    captured_fraction_of_expected_repricing REAL NOT NULL,
    execution_feasibility_score_at_entry REAL NOT NULL,
    marketability_score_at_entry REAL NOT NULL,
    pnl_estimate REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS paper_position_validation_metrics (
    market_id TEXT PRIMARY KEY,
    strategy_slice TEXT NOT NULL,
    opened_at TEXT NOT NULL,
    closed_at TEXT,
    edge_at_entry REAL NOT NULL,
    market_probability_at_entry REAL NOT NULL,
    model_probability_at_entry REAL NOT NULL,
    execution_feasibility_score_at_entry REAL NOT NULL,
    marketability_score_at_entry REAL NOT NULL,
    mfe_probability_move REAL NOT NULL DEFAULT 0.0,
    mae_probability_move REAL NOT NULL DEFAULT 0.0,
    time_to_first_favorable_move_seconds REAL,
    time_to_mfe_seconds REAL,
    captured_fraction_of_initial_edge REAL NOT NULL DEFAULT 0.0,
    holding_time_seconds REAL,
    exit_reason TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS latency_trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    market_id TEXT NOT NULL,
    direction TEXT NOT NULL,
    entry_price REAL NOT NULL,
    exit_price REAL NOT NULL,
    edge_at_entry REAL NOT NULL,
    edge_at_exit REAL NOT NULL,
    captured_fraction REAL NOT NULL,
    mfe REAL NOT NULL,
    mae REAL NOT NULL,
    time_in_trade_seconds REAL NOT NULL,
    exit_reason TEXT NOT NULL,
    created_at TEXT NOT NULL,
    slippage_cost REAL NOT NULL DEFAULT 0.0,
    fees_cost REAL NOT NULL DEFAULT 0.0,
    net_pnl REAL NOT NULL DEFAULT 0.0,
    expected_pnl REAL NOT NULL DEFAULT 0.0,
    edge_capture_ratio REAL NOT NULL DEFAULT 0.0,
    latency_advantage_score REAL NOT NULL DEFAULT 0.0,
    is_event_driven INTEGER NOT NULL DEFAULT 0,
    edge_survival_time_ms REAL NOT NULL DEFAULT 0.0,
    asset_symbol TEXT NOT NULL DEFAULT '',
    movement_capture REAL NOT NULL DEFAULT 0.0,
    velocity_1s REAL NOT NULL DEFAULT 0.0,
    micro_velocity REAL NOT NULL DEFAULT 0.0,
    velocity_5s REAL NOT NULL DEFAULT 0.0,
    price_acceleration REAL NOT NULL DEFAULT 0.0,
    tick_direction_changes INTEGER NOT NULL DEFAULT 0,
    momentum_strength REAL NOT NULL DEFAULT 0.0,
    momentum_decay_rate REAL NOT NULL DEFAULT 0.0,
    velocity_drop_after_peak REAL NOT NULL DEFAULT 0.0,
    reversal_signal INTEGER NOT NULL DEFAULT 0,
    reversal_strength REAL NOT NULL DEFAULT 0.0,
    trade_quality_score REAL NOT NULL DEFAULT 0.0,
    trade_quality_level TEXT NOT NULL DEFAULT '',
    entry_type TEXT NOT NULL DEFAULT '',
    is_momentum_trade INTEGER NOT NULL DEFAULT 0,
    profit_per_second REAL NOT NULL DEFAULT 0.0,
    entry_latency_ms REAL NOT NULL DEFAULT 0.0,
    exit_latency_ms REAL NOT NULL DEFAULT 0.0,
    strategy_mode TEXT NOT NULL DEFAULT 'latency_hft',
    market_regime TEXT NOT NULL DEFAULT '',
    activation_time TEXT NOT NULL DEFAULT '',
    entry_time_in_window_seconds REAL NOT NULL DEFAULT 0.0,
    seconds_to_close_at_entry REAL NOT NULL DEFAULT 0.0,
    late_entry_mode INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_latency_trades_created_at
    ON latency_trades(created_at DESC);
"""


class Database:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.db_path)
        self.connection.row_factory = sqlite3.Row

    def initialize(self) -> None:
        self.connection.executescript(SCHEMA)
        self._ensure_latency_trade_columns()
        self.connection.commit()

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        self.connection.execute(sql, params)
        self.connection.commit()

    def fetchall(self, sql: str, params: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
        cursor = self.connection.execute(sql, params)
        return cursor.fetchall()

    def fetchone(self, sql: str, params: tuple[Any, ...] = ()) -> sqlite3.Row | None:
        cursor = self.connection.execute(sql, params)
        return cursor.fetchone()

    def backup_to(self, target: "Database") -> None:
        self.connection.backup(target.connection)
        target.connection.commit()

    def close(self) -> None:
        self.connection.close()

    def _ensure_latency_trade_columns(self) -> None:
        rows = self.connection.execute("PRAGMA table_info(latency_trades)").fetchall()
        if not rows:
            return
        existing = {str(row[1]) for row in rows}
        required = {
            "slippage_cost": "REAL NOT NULL DEFAULT 0.0",
            "fees_cost": "REAL NOT NULL DEFAULT 0.0",
            "net_pnl": "REAL NOT NULL DEFAULT 0.0",
            "expected_pnl": "REAL NOT NULL DEFAULT 0.0",
            "edge_capture_ratio": "REAL NOT NULL DEFAULT 0.0",
            "latency_advantage_score": "REAL NOT NULL DEFAULT 0.0",
            "is_event_driven": "INTEGER NOT NULL DEFAULT 0",
            "edge_survival_time_ms": "REAL NOT NULL DEFAULT 0.0",
            "asset_symbol": "TEXT NOT NULL DEFAULT ''",
            "movement_capture": "REAL NOT NULL DEFAULT 0.0",
            "velocity_1s": "REAL NOT NULL DEFAULT 0.0",
            "micro_velocity": "REAL NOT NULL DEFAULT 0.0",
            "velocity_5s": "REAL NOT NULL DEFAULT 0.0",
            "price_acceleration": "REAL NOT NULL DEFAULT 0.0",
            "tick_direction_changes": "INTEGER NOT NULL DEFAULT 0",
            "momentum_strength": "REAL NOT NULL DEFAULT 0.0",
            "momentum_decay_rate": "REAL NOT NULL DEFAULT 0.0",
            "velocity_drop_after_peak": "REAL NOT NULL DEFAULT 0.0",
            "reversal_signal": "INTEGER NOT NULL DEFAULT 0",
            "reversal_strength": "REAL NOT NULL DEFAULT 0.0",
            "trade_quality_score": "REAL NOT NULL DEFAULT 0.0",
            "trade_quality_level": "TEXT NOT NULL DEFAULT ''",
            "entry_type": "TEXT NOT NULL DEFAULT ''",
            "is_momentum_trade": "INTEGER NOT NULL DEFAULT 0",
            "profit_per_second": "REAL NOT NULL DEFAULT 0.0",
            "entry_latency_ms": "REAL NOT NULL DEFAULT 0.0",
            "exit_latency_ms": "REAL NOT NULL DEFAULT 0.0",
            "strategy_mode": "TEXT NOT NULL DEFAULT 'latency_hft'",
            "market_regime": "TEXT NOT NULL DEFAULT ''",
            "activation_time": "TEXT NOT NULL DEFAULT ''",
            "entry_time_in_window_seconds": "REAL NOT NULL DEFAULT 0.0",
            "seconds_to_close_at_entry": "REAL NOT NULL DEFAULT 0.0",
            "late_entry_mode": "INTEGER NOT NULL DEFAULT 0",
        }
        for column, ddl in required.items():
            if column not in existing:
                try:
                    self.connection.execute(f"ALTER TABLE latency_trades ADD COLUMN {column} {ddl}")
                except sqlite3.OperationalError as exc:
                    if "duplicate column name" not in str(exc).lower():
                        raise
