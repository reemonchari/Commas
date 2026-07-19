"""Module 6 -- detects liquidity: equal highs/lows, pools, and sweeps.

Responsibility: given candles and swings, find equal-level clusters (potential
liquidity) and sweeps of those levels. Tolerance is expressed in ATR units so
it scales across instruments (handoff spec section 3.8 rationale) rather than
a fixed pip value.

Per the resolved domain decision, a level TOUCH is a WICK touch: a candle
that wicks through a level and closes back on the original side is a sweep.
A candle that CLOSES through the level is a break (Module 4's domain, BOS/
CHoCH) and is never reported as a sweep here.
"""

from __future__ import annotations

from typing import List, Optional

from .config import ScannerConfig
from .models import (
    Candle,
    Direction,
    LiquidityEvent,
    LiquidityType,
    Swing,
    SwingType,
    atr,
)


class LiquidityDetector:
    """Detects equal highs/lows, liquidity pools, and liquidity sweeps."""

    def __init__(self, config: ScannerConfig = None):
        self.config = config or ScannerConfig()

    def _cluster_swings(
        self,
        swings: List[Swing],
        atr_values: List[Optional[float]],
        tolerance_atr: float,
    ) -> List[List[Swing]]:
        """Groups swings of the same kind into clusters of mutually-equal
        prices, using the ATR at each swing's index for tolerance. Skips
        swings whose ATR isn't available yet (warm-up)."""

        clusters: List[List[Swing]] = []

        for swing in swings:
            atr_value = atr_values[swing.index]
            if atr_value is None:
                continue

            tolerance = tolerance_atr * atr_value
            placed = False
            for cluster in clusters:
                if abs(cluster[0].price - swing.price) <= tolerance:
                    cluster.append(swing)
                    placed = True
                    break
            if not placed:
                clusters.append([swing])

        return [c for c in clusters if len(c) >= 2]

    def _equal_level_events(
        self, clusters: List[List[Swing]], kind: SwingType
    ) -> List[LiquidityEvent]:
        """Builds EQUAL_HIGHS/EQUAL_LOWS (and POOL, where large enough)
        events from clusters of a single swing kind."""

        events: List[LiquidityEvent] = []
        liquidity_kind = (
            LiquidityType.EQUAL_HIGHS if kind == SwingType.HIGH else LiquidityType.EQUAL_LOWS
        )
        direction = Direction.BULL if kind == SwingType.HIGH else Direction.BEAR

        for cluster in clusters:
            cluster_sorted = sorted(cluster, key=lambda s: s.index)
            mean_price = sum(s.price for s in cluster_sorted) / len(cluster_sorted)
            last = cluster_sorted[-1]

            events.append(
                LiquidityEvent(
                    kind=liquidity_kind,
                    price=mean_price,
                    direction=direction,
                    index=last.index,
                    timestamp=last.timestamp,
                    swings=tuple(cluster_sorted),
                )
            )

            if len(cluster_sorted) >= self.config.liquidity_pool_min_swings:
                events.append(
                    LiquidityEvent(
                        kind=LiquidityType.POOL,
                        price=mean_price,
                        direction=direction,
                        index=last.index,
                        timestamp=last.timestamp,
                        swings=tuple(cluster_sorted),
                    )
                )

        return events

    def _detect_sweeps(
        self,
        candles: List[Candle],
        clusters: List[List[Swing]],
        kind: SwingType,
    ) -> List[LiquidityEvent]:
        """Detects wick-through-close-back sweeps of each equal-level cluster.

        A sweep fires the first time, after the cluster's last contributing
        swing, that a candle wicks beyond the level but closes back on the
        original side. A candle that closes beyond the level is a break, not
        a sweep, and is skipped (and no further sweep is sought for that
        cluster once the level has been closed through, since it is no
        longer an intact liquidity level).
        """

        direction = Direction.BULL if kind == SwingType.HIGH else Direction.BEAR
        events: List[LiquidityEvent] = []

        for cluster in clusters:
            cluster_sorted = sorted(cluster, key=lambda s: s.index)
            level = sum(s.price for s in cluster_sorted) / len(cluster_sorted)
            start = cluster_sorted[-1].index + 1

            for i in range(start, len(candles)):
                candle = candles[i]
                if kind == SwingType.HIGH:
                    wicked_through = candle.high > level
                    closed_through = candle.close > level
                else:
                    wicked_through = candle.low < level
                    closed_through = candle.close < level

                if not wicked_through:
                    continue

                if closed_through:
                    # A close through invalidates the level as a sweep target;
                    # this is a break, handled by Module 4, not reported here.
                    break

                events.append(
                    LiquidityEvent(
                        kind=LiquidityType.SWEEP,
                        price=level,
                        direction=direction,
                        index=i,
                        timestamp=candle.timestamp,
                        swings=tuple(cluster_sorted),
                    )
                )
                break

        return events

    def detect(self, candles: List[Candle], swings: List[Swing]) -> List[LiquidityEvent]:
        """Detects equal highs/lows, pools, and sweeps.

        Args:
            candles: The full candle series.
            swings: Swings detected over the same series.

        Returns:
            A list of LiquidityEvent, sorted by index.

        Raises:
            ValueError: If candles is empty.
        """

        if not candles:
            raise ValueError("candles must not be empty")

        atr_values = atr(candles, period=self.config.atr_period)
        tolerance = self.config.equal_level_tolerance_atr

        highs = [s for s in swings if s.kind == SwingType.HIGH]
        lows = [s for s in swings if s.kind == SwingType.LOW]

        high_clusters = self._cluster_swings(highs, atr_values, tolerance)
        low_clusters = self._cluster_swings(lows, atr_values, tolerance)

        events: List[LiquidityEvent] = []
        events.extend(self._equal_level_events(high_clusters, SwingType.HIGH))
        events.extend(self._equal_level_events(low_clusters, SwingType.LOW))
        events.extend(self._detect_sweeps(candles, high_clusters, SwingType.HIGH))
        events.extend(self._detect_sweeps(candles, low_clusters, SwingType.LOW))

        events.sort(key=lambda e: e.index)
        return events
