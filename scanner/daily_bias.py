"""Module 11 -- the four-input daily bias engine (handoff spec section 4,
Stage 1).

Responsibility: decide the single trading direction for a day, evaluated
once at the daily open, using only data closed before that open (every
lookup goes through `MultiTimeframeData.as_of`).

Per the resolved domain decision, `direction` is set only when ALL FOUR
inputs fire (a strict AND) -- 3-of-4 is not enough. All four flags and the
resulting `bias_score` are always recorded, even when the AND fails, so a
future ablation study can judge each input's contribution independently of
the live gate.
"""

from __future__ import annotations

from datetime import date as date_cls
from datetime import datetime, timedelta
from typing import List, Optional

from .config import ScannerConfig
from .displacement_fvg import DisplacementFvgDetector
from .models import DailyBias, Direction, Draw, FVGStatus, is_directional
from .timeframes import MultiTimeframeData, NY_TZ, Timeframe

_HTF_GAP_TIMEFRAMES = (Timeframe.H4, Timeframe.H1)


class DailyBiasEngine:
    """Computes the four-input daily bias at a given day's NY open."""

    def __init__(self, config: ScannerConfig = None):
        self.config = config or ScannerConfig()
        self._fvg_detector = DisplacementFvgDetector(self.config)

    def _daily_open(self, day: date_cls) -> datetime:
        """The evaluation instant for a trading day: NY midnight. All
        `as_of` lookups for this day's bias use this timestamp -- nothing
        from `day` itself may be used, only data closed before it."""

        return datetime(day.year, day.month, day.day, 0, 0, tzinfo=NY_TZ)

    def _input_a(self, mtf: MultiTimeframeData, t0: datetime) -> tuple:
        """Input A: yesterday's daily candle closed directional.

        Returns:
            (fired: bool, direction: Optional[Direction])
        """

        last_daily = mtf.latest_closed(Timeframe.D1, t0)
        if last_daily is None:
            return False, None

        if not is_directional(last_daily, self.config.body_ratio_threshold):
            return False, None

        direction = Direction.BULL if last_daily.close > last_daily.open else Direction.BEAR
        return True, direction

    def candidate_direction(self, mtf: MultiTimeframeData, day: date_cls) -> Optional[Direction]:
        """Returns the candidate direction from Input A alone (yesterday's
        directional daily close), or None if Input A does not fire.

        This exists so callers that need a direction to scope OTHER
        computations (e.g. `DrawDetector` needs a direction before Input C
        can be evaluated) can get it without reaching into engine internals.
        It is not a bias decision by itself -- only `compute()` applies the
        full strict-AND gate.
        """

        t0 = self._daily_open(day)
        fired, direction = self._input_a(mtf, t0)
        return direction if fired else None

    def _input_b(self, mtf: MultiTimeframeData, t0: datetime, direction: Direction) -> bool:
        """Input B: an unfilled 4H or 1H FVG in `direction` persists,
        confirmed before `t0`."""

        for tf in _HTF_GAP_TIMEFRAMES:
            if not mtf.has(tf):
                continue
            candles = mtf.as_of(tf, t0)
            if len(candles) < 3:
                continue
            fvgs, _ = self._fvg_detector.analyze(candles)
            for fvg in fvgs:
                if fvg.direction != direction:
                    continue
                if fvg.inverted:
                    continue
                if fvg.status in (FVGStatus.OPEN, FVGStatus.PARTIAL):
                    return True
        return False

    def _input_c(self, draws: List[Draw], direction: Direction) -> bool:
        """Input C: an untaken draw exists in `direction`."""

        return any(not d.taken for d in draws)

    def _input_d(self, mtf: MultiTimeframeData, t0: datetime, direction: Direction) -> bool:
        """Input D: during the prior session, an FVG in the OPPOSITE
        direction was invalidated (its inversion now points in `direction`)."""

        opposite = Direction.BEAR if direction == Direction.BULL else Direction.BULL
        window_start = t0 - timedelta(days=self.config.draw_lookback_days)

        for tf in _HTF_GAP_TIMEFRAMES:
            if not mtf.has(tf):
                continue
            candles = mtf.as_of(tf, t0)
            if len(candles) < 3:
                continue
            fvgs, _ = self._fvg_detector.analyze(candles)
            for fvg in fvgs:
                if fvg.direction != opposite or not fvg.inverted:
                    continue
                if fvg.timestamp < window_start:
                    continue
                return True
        return False

    def compute(
        self,
        mtf: MultiTimeframeData,
        day: date_cls,
        draws: List[Draw],
    ) -> DailyBias:
        """Computes the daily bias for `day`.

        Args:
            mtf: Multi-timeframe data. Must include D1 and ideally H4/H1.
            day: The NY calendar date to compute bias for.
            draws: Draws already detected in the candidate direction (see
                `DrawDetector`) -- Input C simply checks whether any is
                untaken.

        Returns:
            A DailyBias. `direction` is set only when all four inputs fire.
            When Input A itself does not fire (no directional daily close),
            there is no candidate direction to test B/C/D against, and all
            of B, C, D are recorded False with `bias_score` reflecting only
            what could be evaluated.
        """

        t0 = self._daily_open(day)

        a_fired, candidate_direction = self._input_a(mtf, t0)

        if not a_fired or candidate_direction is None:
            return DailyBias(
                date=day,
                direction=None,
                input_a_daily_directional=False,
                input_b_htf_gap_persists=False,
                input_c_draw_exists=False,
                input_d_invalidation_flip=False,
                bias_score=0,
                reason="insufficient data or no directional daily close: Input A did not fire",
            )

        b_fired = self._input_b(mtf, t0, candidate_direction)
        c_fired = self._input_c(draws, candidate_direction)
        d_fired = self._input_d(mtf, t0, candidate_direction)

        score = sum([a_fired, b_fired, c_fired, d_fired])
        direction = candidate_direction if score == 4 else None

        fired_names = [
            name
            for name, fired in (
                ("A:daily_directional", a_fired),
                ("B:htf_gap_persists", b_fired),
                ("C:draw_exists", c_fired),
                ("D:invalidation_flip", d_fired),
            )
            if fired
        ]
        if direction is not None:
            reason = (
                f"all 4 inputs fired ({', '.join(fired_names)}); "
                f"bias={direction.value}"
            )
        else:
            reason = (
                f"only {score}/4 inputs fired ({', '.join(fired_names) or 'none'}); "
                f"candidate direction {candidate_direction.value} not confirmed (strict AND required)"
            )

        return DailyBias(
            date=day,
            direction=direction,
            input_a_daily_directional=a_fired,
            input_b_htf_gap_persists=b_fired,
            input_c_draw_exists=c_fired,
            input_d_invalidation_flip=d_fired,
            bias_score=score,
            reason=reason,
        )
