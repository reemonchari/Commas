"""Module 4 -- detects Break of Structure (BOS) and Change of Character (CHoCH).

Responsibility: given candles and swings, find every swing break confirmed by
a candle CLOSE (never a wick-only poke -- per the resolved decision that wick
touches are sweeps/liquidity events, Module 6's domain, not breaks). Classify
each break as BOS (continuation of the prevailing internal trend) or CHoCH
(the first break against it).
"""

from __future__ import annotations

from typing import List, Optional

from .config import ScannerConfig
from .models import BreakType, Candle, Direction, Swing, SwingType, StructureBreak


class BosChochDetector:
    """Detects close-confirmed structure breaks and classifies them."""

    def __init__(self, config: ScannerConfig = None):
        self.config = config or ScannerConfig()

    def _find_confirmation(
        self,
        candles: List[Candle],
        swing: Swing,
        direction: Direction,
    ) -> Optional[int]:
        """Finds the index of the first candle after `swing` whose CLOSE
        breaks the swing's price in `direction`. Returns None if never
        broken."""

        for i in range(swing.index + 1, len(candles)):
            close = candles[i].close
            if direction == Direction.BULL and close > swing.price:
                return i
            if direction == Direction.BEAR and close < swing.price:
                return i
        return None

    def detect(self, candles: List[Candle], swings: List[Swing]) -> List[StructureBreak]:
        """Detects all close-confirmed structure breaks, in chronological order.

        Args:
            candles: The full candle series.
            swings: Swings detected over the same series (as produced by
                `SwingDetector.detect`).

        Returns:
            A list of StructureBreak, sorted by confirmation index. A given
            swing can only be broken (and appear) once, by its first
            close-through candle.

        Raises:
            ValueError: If candles is empty.
        """

        if not candles:
            raise ValueError("candles must not be empty")

        candidates = []
        for swing in swings:
            direction = Direction.BULL if swing.kind == SwingType.HIGH else Direction.BEAR
            confirm_index = self._find_confirmation(candles, swing, direction)
            if confirm_index is not None:
                candidates.append((confirm_index, swing, direction))

        candidates.sort(key=lambda item: item[0])

        breaks: List[StructureBreak] = []
        trend: Optional[Direction] = None

        for confirm_index, swing, direction in candidates:
            if trend is None or direction == trend:
                kind = BreakType.BOS
            else:
                kind = BreakType.CHOCH

            trend = direction

            confirm_candle = candles[confirm_index]
            breaks.append(
                StructureBreak(
                    kind=kind,
                    direction=direction,
                    broken_swing=swing,
                    confirm_index=confirm_index,
                    confirm_timestamp=confirm_candle.timestamp,
                    confirm_close=confirm_candle.close,
                )
            )

        return breaks
