"""Module 10 -- detects ICT breaker blocks.

Responsibility: given candles and swings, find impulse legs that originated
at a swing and later FAILED -- price closed back through the leg's origin --
turning that origin candle's range into a level in the opposite direction
(handoff spec section 3.5).

A bullish impulse leg runs from a swing low up to the next swing high. If a
later candle CLOSES below that origin low, the leg has failed: the origin
candle's range becomes a bearish breaker (resistance). The bearish case
mirrors this. Per the resolved domain decision (level touch = wick touch), a
wick through the origin does not fail the leg -- only a close does. The same
convention governs invalidation of a confirmed breaker.
"""

from __future__ import annotations

from dataclasses import replace
from typing import List, Optional

from .config import ScannerConfig
from .models import Breaker, Candle, Direction, Swing, SwingType


class BreakerDetector:
    """Detects breaker blocks from failed impulse legs between swings."""

    def __init__(self, config: ScannerConfig = None):
        self.config = config or ScannerConfig()

    def _next_swing_after(
        self, swings: List[Swing], index: int, kind: SwingType
    ) -> Optional[Swing]:
        """Returns the earliest swing of `kind` at an index strictly after
        `index`, or None if none exists."""

        candidates = [s for s in swings if s.kind == kind and s.index > index]
        if not candidates:
            return None
        return min(candidates, key=lambda s: s.index)

    def detect(self, candles: List[Candle], swings: List[Swing]) -> List[Breaker]:
        """Detects breaker blocks from failed impulse legs.

        Args:
            candles: The full candle series.
            swings: Swings detected over the same series.

        Returns:
            Breaker instances, one per failed leg, sorted by the origin
            swing's index. A breaker that is later invalidated (a candle
            CLOSES beyond its far side) remains in the output with
            `valid=False`; a wick through never invalidates it.

        Raises:
            ValueError: If candles is empty.
        """

        if not candles:
            raise ValueError("candles must not be empty")

        breakers: List[Breaker] = []

        lows = [s for s in swings if s.kind == SwingType.LOW]
        highs = [s for s in swings if s.kind == SwingType.HIGH]

        # Bullish leg: origin = swing low, destination = the next swing high.
        # If a later candle CLOSES below the origin low, the leg failed and
        # the origin candle's range becomes a bearish breaker.
        for origin in lows:
            destination = self._next_swing_after(swings, origin.index, SwingType.HIGH)
            if destination is None:
                continue

            fail_index = None
            for i in range(destination.index + 1, len(candles)):
                if candles[i].close < origin.price:
                    fail_index = i
                    break

            if fail_index is None:
                continue

            origin_candle = candles[origin.index]
            top = origin_candle.high
            bottom = origin_candle.low

            valid = True
            for i in range(fail_index, len(candles)):
                if candles[i].close > top:
                    valid = False
                    break

            breakers.append(
                Breaker(
                    direction=Direction.BEAR,
                    top=top,
                    bottom=bottom,
                    index=origin.index,
                    timestamp=origin_candle.timestamp,
                    valid=valid,
                )
            )

        # Bearish leg: origin = swing high, destination = the next swing low.
        # If a later candle CLOSES above the origin high, the leg failed and
        # the origin candle's range becomes a bullish breaker.
        for origin in highs:
            destination = self._next_swing_after(swings, origin.index, SwingType.LOW)
            if destination is None:
                continue

            fail_index = None
            for i in range(destination.index + 1, len(candles)):
                if candles[i].close > origin.price:
                    fail_index = i
                    break

            if fail_index is None:
                continue

            origin_candle = candles[origin.index]
            top = origin_candle.high
            bottom = origin_candle.low

            valid = True
            for i in range(fail_index, len(candles)):
                if candles[i].close < bottom:
                    valid = False
                    break

            breakers.append(
                Breaker(
                    direction=Direction.BULL,
                    top=top,
                    bottom=bottom,
                    index=origin.index,
                    timestamp=origin_candle.timestamp,
                    valid=valid,
                )
            )

        breakers.sort(key=lambda b: b.index)
        return breakers
