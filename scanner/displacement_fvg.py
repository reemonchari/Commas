"""Module 7 -- displacement candles and Fair Value Gaps.

Responsibility: detect displacement (strong directional pushes) and Fair
Value Gaps, and track FVG lifecycle status/grade over time. Definitions come
directly from the handoff spec (sections 3.1, 3.2, 3.3, 3.6) -- this module
does not invent alternative thresholds.

Per the resolved domain decision (level touch = wick touch), an FVG midpoint
or far side is "reached" the moment a wick trades there; only a CLOSE fully
through the far side invalidates the gap.
"""

from __future__ import annotations

from dataclasses import replace
from typing import List, Optional

from .config import ScannerConfig
from .models import (
    Candle,
    Direction,
    Displacement,
    FVG,
    FVGGrade,
    FVGStatus,
    body_ratio,
    is_directional,
)


class DisplacementFvgDetector:
    """Detects displacement candles, Fair Value Gaps, and FVG lifecycle."""

    def __init__(self, config: ScannerConfig = None):
        self.config = config or ScannerConfig()

    def _fvg_at(self, candles: List[Candle], i: int) -> Optional[FVG]:
        """Builds the FVG (if any) confirmed by candle `i` via the 3-candle
        model, or None if candles i-2..i don't form a gap."""

        if i < 2:
            return None

        c0 = candles[i - 2]
        c2 = candles[i]

        if c0.high < c2.low:
            top, bottom = c2.low, c0.high
            direction = Direction.BULL
        elif c0.low > c2.high:
            top, bottom = c0.low, c2.high
            direction = Direction.BEAR
        else:
            return None

        size = top - bottom
        return FVG(
            direction=direction,
            top=top,
            bottom=bottom,
            midpoint=(top + bottom) / 2,
            size=size,
            index=i,
            timestamp=c2.timestamp,
        )

    def detect_fvgs(self, candles: List[Candle]) -> List[FVG]:
        """Detects all Fair Value Gaps confirmed by a candle close.

        Args:
            candles: The full candle series.

        Returns:
            FVGs sorted by index, each with default status OPEN / grade A.
            Gaps smaller than `config.min_fvg_size_atr` * ATR-at-confirmation
            are dropped (default threshold 0.0 keeps everything).

        Raises:
            ValueError: If candles is empty.
        """

        if not candles:
            raise ValueError("candles must not be empty")

        from .models import atr as _atr

        atr_values = _atr(candles, period=self.config.atr_period)
        min_size_atr = self.config.min_fvg_size_atr

        fvgs: List[FVG] = []
        for i in range(2, len(candles)):
            fvg = self._fvg_at(candles, i)
            if fvg is None:
                continue

            if min_size_atr > 0:
                atr_value = atr_values[i]
                if atr_value is not None and fvg.size < min_size_atr * atr_value:
                    continue

            fvgs.append(fvg)

        return fvgs

    def _grade_for_fill(self, fraction_reached: float, closed_through: bool) -> tuple:
        """Maps how far price has traded into a gap to (status, grade)."""

        if closed_through:
            return FVGStatus.INVALIDATED, FVGGrade.INVALID
        if fraction_reached >= 0.75:
            return FVGStatus.PARTIAL, FVGGrade.C
        if fraction_reached >= 0.5:
            return FVGStatus.PARTIAL, FVGGrade.B
        return FVGStatus.OPEN, FVGGrade.A

    def update_lifecycle(self, fvgs: List[FVG], candles: List[Candle]) -> List[FVG]:
        """Walks candles after each gap and assigns lifecycle status/grade.

        Args:
            fvgs: FVGs to update (as produced by `detect_fvgs`).
            candles: The full candle series the gaps were detected on.

        Returns:
            New FVG instances (originals are frozen and untouched) with
            `status`, `grade`, and `inverted` set per handoff spec 3.2/3.3:
              - A: midpoint never reached (wick touches count as reached).
              - B: traded past midpoint by wick only, no close beyond.
              - C: filled >= 75% but no close fully through the far side.
              - INVALID: a candle CLOSES fully through the far side; the gap
                also becomes `inverted=True` (a dead bullish gap becomes a
                bearish level and vice versa).
        """

        updated: List[FVG] = []

        for fvg in fvgs:
            best_status = FVGStatus.OPEN
            best_grade = FVGGrade.A
            inverted = False

            for i in range(fvg.index + 1, len(candles)):
                candle = candles[i]

                if fvg.direction == Direction.BULL:
                    # Bullish gap: far side is the bottom; price returns downward.
                    reach_price = min(candle.low, fvg.top)
                    fraction = max(0.0, (fvg.top - reach_price) / fvg.size) if fvg.size else 0.0
                    closed_through = candle.close < fvg.bottom
                else:
                    reach_price = max(candle.high, fvg.bottom)
                    fraction = max(0.0, (reach_price - fvg.bottom) / fvg.size) if fvg.size else 0.0
                    closed_through = candle.close > fvg.top

                fraction = min(fraction, 1.0)
                status, grade = self._grade_for_fill(fraction, closed_through)

                if status == FVGStatus.INVALIDATED:
                    best_status, best_grade = status, grade
                    inverted = True
                    break

                # Keep the deepest fill seen so far (grades only get worse,
                # never better, as more candles are examined).
                rank = {FVGGrade.A: 0, FVGGrade.B: 1, FVGGrade.C: 2, FVGGrade.INVALID: 3}
                if rank[grade] > rank[best_grade]:
                    best_status, best_grade = status, grade

            updated.append(replace(fvg, status=best_status, grade=best_grade, inverted=inverted))

        return updated

    def detect_displacement(self, candles: List[Candle]) -> List[Displacement]:
        """Detects displacement candles (handoff spec section 3.6).

        A candle qualifies if EITHER it completes a Fair Value Gap (`via_fvg`)
        OR its body is at least `displacement_multiplier` times the mean body
        of the trailing `displacement_avg_period` candles (`via_body`). No
        Break of Structure requirement -- BOS is one artifact of displacement,
        not its definition.

        Args:
            candles: The full candle series.

        Returns:
            Displacement events sorted by index, one per qualifying candle
            (a candle triggering both signatures gets a single Displacement
            with both flags set True).

        Raises:
            ValueError: If candles is empty.
        """

        if not candles:
            raise ValueError("candles must not be empty")

        period = self.config.displacement_avg_period
        multiplier = self.config.displacement_multiplier
        threshold = self.config.body_ratio_threshold

        bodies = [abs(c.close - c.open) for c in candles]
        fvg_confirming_indices = set()
        for i in range(2, len(candles)):
            if self._fvg_at(candles, i) is not None:
                fvg_confirming_indices.add(i)

        displacements: List[Displacement] = []
        for i, candle in enumerate(candles):
            via_fvg = i in fvg_confirming_indices

            body_vs_avg: Optional[float] = None
            via_body = False
            if i >= period:
                window = bodies[i - period : i]
                avg_body = sum(window) / period if period else 0.0
                if avg_body > 0:
                    body_vs_avg = bodies[i] / avg_body
                    via_body = body_vs_avg >= multiplier

            if not (via_fvg or via_body):
                continue

            direction = Direction.BULL if candle.close > candle.open else Direction.BEAR
            if candle.close == candle.open:
                # A doji cannot be directional displacement.
                continue
            if not is_directional(candle, threshold) and not via_fvg:
                # Body-only signature requires a genuinely directional close;
                # an FVG-confirming candle can still qualify via_fvg alone.
                continue

            displacements.append(
                Displacement(
                    index=i,
                    timestamp=candle.timestamp,
                    direction=direction,
                    via_fvg=via_fvg,
                    via_body=via_body,
                    body_ratio=body_ratio(candle),
                    body_vs_avg=body_vs_avg,
                )
            )

        return displacements

    def analyze(self, candles: List[Candle]) -> tuple:
        """Orchestration method: detects FVGs (with lifecycle applied) and
        displacement candles in one pass.

        Args:
            candles: The full candle series.

        Returns:
            A tuple `(fvgs, displacements)`.
        """

        fvgs = self.detect_fvgs(candles)
        fvgs = self.update_lifecycle(fvgs, candles)
        displacements = self.detect_displacement(candles)
        return fvgs, displacements
