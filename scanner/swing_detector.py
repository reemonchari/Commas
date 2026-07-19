"""Module 2 -- detects swing highs and swing lows.

Responsibility: given a candle series, identify fractal swing points only.
Structure classification, breaks, and liquidity are downstream concerns and
do not belong here.
"""

from __future__ import annotations

from typing import List

from .config import ScannerConfig
from .models import Candle, Swing, SwingType


class SwingDetector:
    """Detects fractal swing highs and lows in a candle series."""

    def __init__(self, config: ScannerConfig = None):
        self.config = config or ScannerConfig()

    def _is_swing_high(self, candles: List[Candle], index: int, lookback: int) -> bool:
        """Returns True if candle[index]'s high is strictly greater than the
        highs of `lookback` candles on both sides."""

        pivot = candles[index].high
        left = candles[index - lookback : index]
        right = candles[index + 1 : index + 1 + lookback]

        return all(pivot > c.high for c in left) and all(pivot > c.high for c in right)

    def _is_swing_low(self, candles: List[Candle], index: int, lookback: int) -> bool:
        """Returns True if candle[index]'s low is strictly lower than the
        lows of `lookback` candles on both sides."""

        pivot = candles[index].low
        left = candles[index - lookback : index]
        right = candles[index + 1 : index + 1 + lookback]

        return all(pivot < c.low for c in left) and all(pivot < c.low for c in right)

    def detect(self, candles: List[Candle], lookback: int = None) -> List[Swing]:
        """Detects all confirmed swing highs and lows in a candle series.

        A swing candidate needs `lookback` fully-formed candles on each side,
        so the first and last `lookback` candles in the series can never be
        confirmed swings -- this is the no-lookahead rule, not an omission.

        Args:
            candles: The candle series, in chronological order.
            lookback: Candles required on each side of a swing candidate.
                Defaults to `config.swing_lookback` (2 = a 5-candle window;
                1 = the classic 3-candle swing).

        Returns:
            Swings sorted by index. Fewer than `2 * lookback + 1` candles
            yields an empty list.

        Raises:
            ValueError: If `lookback` is not a positive integer.
        """

        lookback = self.config.swing_lookback if lookback is None else lookback
        if lookback < 1:
            raise ValueError("lookback must be a positive integer")

        window = 2 * lookback + 1
        if len(candles) < window:
            return []

        swings: List[Swing] = []
        for i in range(lookback, len(candles) - lookback):
            if self._is_swing_high(candles, i, lookback):
                swings.append(
                    Swing(
                        index=i,
                        timestamp=candles[i].timestamp,
                        price=candles[i].high,
                        kind=SwingType.HIGH,
                    )
                )
            if self._is_swing_low(candles, i, lookback):
                swings.append(
                    Swing(
                        index=i,
                        timestamp=candles[i].timestamp,
                        price=candles[i].low,
                        kind=SwingType.LOW,
                    )
                )

        swings.sort(key=lambda s: s.index)
        return swings
