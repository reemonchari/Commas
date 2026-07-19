"""Central configuration for the ICT scanner.

Every tunable threshold used anywhere in `scanner/` lives here, as a single
`ScannerConfig` dataclass. Modules accept an optional config instance and fall
back to `ScannerConfig()` defaults -- no module hard-codes a threshold of its
own.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import time
from typing import Tuple

from .timeframes import Timeframe


DEFAULT_SCORE_WEIGHTS = {
    "bias_alignment": 25.0,
    "structure_break": 15.0,
    "liquidity_sweep": 20.0,
    "displacement": 15.0,
    "fvg_entry": 15.0,
    "ob_confluence": 10.0,
}


@dataclass(frozen=True)
class ScannerConfig:
    """All tunable thresholds for the scanner pipeline.

    Attributes:
        swing_lookback: Candles required on each side of a swing candidate
            (Module 2). 2 means a 5-candle fractal window.
        body_ratio_threshold: Minimum body ratio for a candle to be
            considered "directional" rather than a rejection wick (Module 1
            and the shared `is_directional` helper).
        displacement_multiplier: A candle's body must be at least this many
            times the trailing average body to qualify as a displacement via
            the body-dominance signature (Module 7).
        displacement_avg_period: Number of trailing candles averaged for the
            body-dominance displacement test (Module 7).
        atr_period: Rolling window size for ATR (shared helper).
        equal_level_tolerance_atr: Two swing prices are "equal" when their
            difference is within this many ATR units (Module 6).
        liquidity_pool_min_swings: Minimum number of equal swings required to
            call a level a liquidity "pool" rather than a plain equal-level
            pair (Module 6).
        min_fvg_size_atr: Minimum FVG size, in ATR units, to keep a gap.
            0.0 keeps all gaps regardless of size (Module 7).
        ob_sweep_lookback: Maximum candles to look backward from a
            displacement when searching for its originating order block
            candle (Module 8).
        stop_padding_atr: Extra distance, in ATR units, added beyond the
            raw stop level when pricing a setup (Module 9).
        min_risk_reward: Minimum acceptable risk:reward ratio; setups below
            this are rejected (Module 9, handoff spec Stage 7: 1:3 minimum).
        min_setup_score: Minimum 0-100 score required to accept a setup
            (Module 9).
        score_weights: Weights (must sum to 100) for each scoring component
            in Module 9.
        session_entry_start: NY wall-clock time the entry window opens
            (resolved domain decision: 08:30 default, configurable -- 09:00
            is a hypothesis to test in the ablation).
        session_entry_end: NY wall-clock time the entry window closes; a
            setup with no fill by this time expires.
        session_filter: Master toggle for the entry-window gate. False skips
            the clock check entirely (used for the ablation study).
        draw_lookback_days: How many days back an untaken swing/FVG draw may
            be and still count as a valid target (handoff spec Stage 2).
        level_tf_priority: Timeframe priority order for picking the level
            (resolved domain decision: 4H first, 1H fallback).
        mfe_lookahead_bars: Number of 5m bars after a stop-out to check
            whether price still reached the target (`mfe_after_stop`).
        engulf_max_candles: Maximum candles in a 15m confirmation sequence
            (a single strong candle or a short engulfing sequence).

    Raises:
        ValueError: If any numeric field is invalid, if `score_weights` does
            not sum to 100, or if the session window is inverted.
    """

    swing_lookback: int = 2
    body_ratio_threshold: float = 0.5
    displacement_multiplier: float = 1.5
    displacement_avg_period: int = 20
    atr_period: int = 14
    equal_level_tolerance_atr: float = 0.1
    liquidity_pool_min_swings: int = 3
    min_fvg_size_atr: float = 0.0
    ob_sweep_lookback: int = 10
    stop_padding_atr: float = 0.1
    min_risk_reward: float = 3.0
    min_setup_score: float = 60.0
    score_weights: dict = field(default_factory=lambda: dict(DEFAULT_SCORE_WEIGHTS))

    session_entry_start: time = time(8, 30)
    session_entry_end: time = time(12, 0)
    session_filter: bool = True
    draw_lookback_days: int = 7
    level_tf_priority: Tuple[Timeframe, ...] = (Timeframe.H4, Timeframe.H1)
    mfe_lookahead_bars: int = 24
    engulf_max_candles: int = 3

    def __post_init__(self) -> None:
        if self.swing_lookback < 1:
            raise ValueError("swing_lookback must be >= 1")
        if not 0.0 <= self.body_ratio_threshold <= 1.0:
            raise ValueError("body_ratio_threshold must be between 0 and 1")
        if self.displacement_multiplier <= 0:
            raise ValueError("displacement_multiplier must be positive")
        if self.displacement_avg_period < 1:
            raise ValueError("displacement_avg_period must be >= 1")
        if self.atr_period < 1:
            raise ValueError("atr_period must be >= 1")
        if self.equal_level_tolerance_atr < 0:
            raise ValueError("equal_level_tolerance_atr must be >= 0")
        if self.liquidity_pool_min_swings < 2:
            raise ValueError("liquidity_pool_min_swings must be >= 2")
        if self.min_fvg_size_atr < 0:
            raise ValueError("min_fvg_size_atr must be >= 0")
        if self.ob_sweep_lookback < 1:
            raise ValueError("ob_sweep_lookback must be >= 1")
        if self.stop_padding_atr < 0:
            raise ValueError("stop_padding_atr must be >= 0")
        if self.min_risk_reward <= 0:
            raise ValueError("min_risk_reward must be positive")
        if not 0 <= self.min_setup_score <= 100:
            raise ValueError("min_setup_score must be between 0 and 100")

        weight_sum = sum(self.score_weights.values())
        if abs(weight_sum - 100.0) > 1e-6:
            raise ValueError(
                f"score_weights must sum to 100, got {weight_sum}"
            )

        if self.session_entry_start >= self.session_entry_end:
            raise ValueError("session_entry_start must be before session_entry_end")
        if self.draw_lookback_days < 1:
            raise ValueError("draw_lookback_days must be >= 1")
        if not self.level_tf_priority:
            raise ValueError("level_tf_priority must not be empty")
        if self.mfe_lookahead_bars < 1:
            raise ValueError("mfe_lookahead_bars must be >= 1")
        if self.engulf_max_candles < 1:
            raise ValueError("engulf_max_candles must be >= 1")
