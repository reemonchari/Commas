"""Module 13 -- marks the level price must touch before the anticipated move
(handoff spec section 4, Stage 3).

Responsibility: given the daily bias, pick ONE level in advance:

  1. If the bias was confirmed via Input D (an invalidation flip), the
     inverted gap's tip is the level -- it outranks everything else
     (resolved domain decision 8).
  2. Otherwise, the tip of the nearest unfilled counter-side FVG on the
     highest-priority timeframe that has one (default 4H, falling back to
     1H -- decision 8).
  3. Otherwise, the most recent unswept 15m swing high (bearish bias) / low
     (bullish bias).
  4. If none of the above exist, there is no level and no trading today.

"Counter-side" means: for a bearish bias, a bearish gap ABOVE current price
(the level price must retrace up into before the drop) -- mirrored for a
bullish bias. This is the domain insight that a 4H FVG tip IS a swing high on
the 15m chart.
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from .config import ScannerConfig
from .displacement_fvg import DisplacementFvgDetector
from .models import Bias, DailyBias, Direction, FVGStatus, Level, LevelKind
from .swing_detector import SwingDetector
from .timeframes import MultiTimeframeData, Timeframe

_BIAS_TO_DIRECTION = {Bias.BULL: Direction.BULL, Bias.BEAR: Direction.BEAR}


class LevelMarker:
    """Marks the level price must touch before the expected move."""

    def __init__(self, config: ScannerConfig = None):
        self.config = config or ScannerConfig()
        self._fvg_detector = DisplacementFvgDetector(self.config)
        self._swing_detector = SwingDetector(self.config)

    def _current_price(self, mtf: MultiTimeframeData, t: datetime) -> Optional[float]:
        for tf in (Timeframe.M5, Timeframe.M15, Timeframe.H1, Timeframe.D1):
            candle = mtf.latest_closed(tf, t)
            if candle is not None:
                return candle.close
        return None

    def _bias_direction(self, bias: DailyBias) -> Optional[Direction]:
        if bias.direction is None:
            return None
        return Direction.BULL if bias.direction == Direction.BULL else Direction.BEAR

    def _invalidation_level(
        self, mtf: MultiTimeframeData, t: datetime, direction: Direction
    ) -> Optional[Level]:
        """Input D's inverted gap, if one exists in `direction` -- this is
        the highest-priority level (decision 8)."""

        opposite = Direction.BEAR if direction == Direction.BULL else Direction.BULL

        for tf in self.config.level_tf_priority:
            if not mtf.has(tf):
                continue
            candles = mtf.as_of(tf, t)
            if len(candles) < 3:
                continue
            fvgs, _ = self._fvg_detector.analyze(candles)
            inverted = [f for f in fvgs if f.direction == opposite and f.inverted]
            if not inverted:
                continue
            # Most recently formed inversion is the relevant one.
            latest = max(inverted, key=lambda f: f.index)
            return Level(price=latest.tip, kind=LevelKind.INVERSION, tf=tf.label, timestamp=latest.timestamp)

        return None

    def _fvg_tip_level(
        self, mtf: MultiTimeframeData, t: datetime, direction: Direction, current_price: float
    ) -> Optional[Level]:
        """Tip of the nearest unfilled counter-side FVG, 4H first then 1H
        (decision 8)."""

        # Counter-side: for bearish bias, we want a BEARISH gap above price
        # (the level price retraces up INTO before dropping). For bullish
        # bias, a BULLISH gap below price.
        gap_direction = direction

        for tf in self.config.level_tf_priority:
            if not mtf.has(tf):
                continue
            candles = mtf.as_of(tf, t)
            if len(candles) < 3:
                continue
            fvgs, _ = self._fvg_detector.analyze(candles)

            candidates = []
            for fvg in fvgs:
                if fvg.direction != gap_direction or fvg.inverted:
                    continue
                if fvg.status not in (FVGStatus.OPEN, FVGStatus.PARTIAL):
                    continue
                tip = fvg.tip
                if direction == Direction.BEAR and tip <= current_price:
                    continue
                if direction == Direction.BULL and tip >= current_price:
                    continue
                candidates.append((abs(tip - current_price), fvg, tf))

            if candidates:
                candidates.sort(key=lambda item: item[0])
                _, fvg, tf = candidates[0]
                return Level(price=fvg.tip, kind=LevelKind.FVG_TIP, tf=tf.label, timestamp=fvg.timestamp)

        return None

    def _swing_fallback_level(
        self, mtf: MultiTimeframeData, t: datetime, direction: Direction, current_price: float
    ) -> Optional[Level]:
        """Most recent unswept 15m swing high (bearish) / low (bullish)."""

        if not mtf.has(Timeframe.M15):
            return None

        candles = mtf.as_of(Timeframe.M15, t)
        swings = self._swing_detector.detect(candles)

        wanted_kind = "high" if direction == Direction.BEAR else "low"
        matching = [s for s in swings if s.kind.value == wanted_kind]
        if not matching:
            return None

        for swing in reversed(matching):
            if direction == Direction.BEAR and swing.price > current_price:
                return Level(
                    price=swing.price, kind=LevelKind.SWING, tf=Timeframe.M15.label, timestamp=swing.timestamp
                )
            if direction == Direction.BULL and swing.price < current_price:
                return Level(
                    price=swing.price, kind=LevelKind.SWING, tf=Timeframe.M15.label, timestamp=swing.timestamp
                )

        return None

    def mark(self, mtf: MultiTimeframeData, t: datetime, bias: DailyBias) -> Optional[Level]:
        """Marks the level for the day, or returns None if no trading today.

        Args:
            mtf: Multi-timeframe data.
            t: Evaluation timestamp (the daily open).
            bias: The daily bias result. If `bias.direction` is None, there
                is nothing to mark.

        Returns:
            The Level to watch, chosen by priority: invalidation inversion,
            then 4H FVG tip, then 1H FVG tip, then a 15m swing fallback. None
            if nothing qualifies.
        """

        direction = self._bias_direction(bias)
        if direction is None:
            return None

        current_price = self._current_price(mtf, t)
        if current_price is None:
            return None

        if bias.input_d_invalidation_flip:
            level = self._invalidation_level(mtf, t, direction)
            if level is not None:
                return level

        level = self._fvg_tip_level(mtf, t, direction, current_price)
        if level is not None:
            return level

        return self._swing_fallback_level(mtf, t, direction, current_price)
