"""Module 12 -- finds and ranks untaken draws (handoff spec section 4, Stage 2).

Responsibility: given multi-timeframe data and a bias direction, find every
candidate draw (an untaken swing low/high, or an unfilled HTF FVG) within the
recency window, exclude any that have already been taken, and order them per
the resolved domain decisions:

  - Liquidity draws always outrank FVG draws (decision 2), regardless of
    distance.
  - Within a type, nearest to current price wins (decisions 2 and 5).
  - A draw is "taken" the moment a wick reaches it (decision 3) -- checked
    only against candles closed at or before the evaluation time, so the
    check itself never looks ahead.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import List

from .config import ScannerConfig
from .displacement_fvg import DisplacementFvgDetector
from .models import Direction, Draw, DrawKind, FVGStatus, atr
from .swing_detector import SwingDetector
from .timeframes import MultiTimeframeData, Timeframe

_HTF_GAP_TIMEFRAMES = (Timeframe.H4, Timeframe.H1)


class DrawDetector:
    """Finds and ranks untaken liquidity/FVG draws in a bias direction."""

    def __init__(self, config: ScannerConfig = None):
        self.config = config or ScannerConfig()
        self._swing_detector = SwingDetector(self.config)
        self._fvg_detector = DisplacementFvgDetector(self.config)

    def _current_price(self, mtf: MultiTimeframeData, t: datetime) -> float:
        """The last known close at or before `t`, used as "current price"."""

        for tf in (Timeframe.M5, Timeframe.M15, Timeframe.H1, Timeframe.D1):
            candle = mtf.latest_closed(tf, t)
            if candle is not None:
                return candle.close
        raise ValueError("no closed candle available on any timeframe at or before t")

    def _is_taken(
        self,
        price: float,
        formed_at: datetime,
        direction: Direction,
        mtf: MultiTimeframeData,
        t: datetime,
    ) -> bool:
        """A draw is taken the moment any candle STRICTLY AFTER the draw's
        own formation time -- and closed at or before `t` -- wicks through it
        (decision 3). Candles at or before `formed_at` never count: a swing
        low's own forming candle trivially touches its own price, and that is
        not a sweep of the level.
        """

        for tf in (Timeframe.M1, Timeframe.M5, Timeframe.M15, Timeframe.H1, Timeframe.D1):
            for candle in mtf.as_of(tf, t):
                if candle.timestamp <= formed_at:
                    continue
                if direction == Direction.BEAR:
                    if candle.low <= price:
                        return True
                else:
                    if candle.high >= price:
                        return True
        return False

    def _liquidity_draws(
        self,
        mtf: MultiTimeframeData,
        t: datetime,
        direction: Direction,
        current_price: float,
    ) -> List[Draw]:
        """Untaken liquidity draws within the lookback window, in the bias
        direction relative to current price. Two sources, both named
        explicitly by the domain expert as targets:

          - Confirmed D1 swing lows/highs (a multi-day fractal -- needs
            follow-through candles to confirm, so it lags by design).
          - The prior calendar day's raw low/high and the prior ISO week's
            raw low/high (known immediately once that day/week closes; this
            does NOT require fractal confirmation, matching "yesterday's
            low" / "last week's low" as spoken targets).
        """

        window_start = t - timedelta(days=self.config.draw_lookback_days)
        daily = mtf.as_of(Timeframe.D1, t)
        wanted_kind = "low" if direction == Direction.BEAR else "high"
        draws: List[Draw] = []
        seen_prices: List[float] = []

        def add_candidate(price: float, timestamp: datetime, tf_label: str) -> None:
            if timestamp < window_start:
                return
            if direction == Direction.BEAR and price >= current_price:
                return
            if direction == Direction.BULL and price <= current_price:
                return
            if price in seen_prices:
                return
            seen_prices.append(price)
            taken = self._is_taken(price, timestamp, direction, mtf, t)
            draws.append(
                Draw(price=price, kind=DrawKind.LIQUIDITY, tf=tf_label, timestamp=timestamp, taken=taken)
            )

        swings = self._swing_detector.detect(daily)
        for swing in swings:
            if swing.kind.value != wanted_kind:
                continue
            add_candidate(swing.price, swing.timestamp, Timeframe.D1.label)

        if daily:
            prior_day = daily[-1]
            prior_day_price = prior_day.low if direction == Direction.BEAR else prior_day.high
            add_candidate(prior_day_price, prior_day.timestamp, Timeframe.D1.label)

            prior_week_days = daily[-7:]
            if prior_week_days:
                week_price = (
                    min(c.low for c in prior_week_days)
                    if direction == Direction.BEAR
                    else max(c.high for c in prior_week_days)
                )
                week_timestamp = prior_week_days[-1].timestamp
                add_candidate(week_price, week_timestamp, "1W")

        return draws

    def _fvg_draws(
        self,
        mtf: MultiTimeframeData,
        t: datetime,
        direction: Direction,
        current_price: float,
    ) -> List[Draw]:
        """Untaken, unfilled HTF (4H/1H) FVGs in the bias direction relative
        to current price, within the lookback window."""

        window_start = t - timedelta(days=self.config.draw_lookback_days)
        draws: List[Draw] = []

        for tf in _HTF_GAP_TIMEFRAMES:
            if not mtf.has(tf):
                continue
            candles = mtf.as_of(tf, t)
            if len(candles) < 3:
                continue

            fvgs, _ = (
                self._fvg_detector.detect_fvgs(candles),
                None,
            )
            fvgs = self._fvg_detector.update_lifecycle(fvgs, candles)

            for fvg in fvgs:
                if fvg.direction != direction or fvg.inverted:
                    continue
                if fvg.status not in (FVGStatus.OPEN, FVGStatus.PARTIAL):
                    continue
                if fvg.timestamp < window_start:
                    continue

                target_price = fvg.tip
                if direction == Direction.BEAR and target_price >= current_price:
                    continue
                if direction == Direction.BULL and target_price <= current_price:
                    continue

                taken = self._is_taken(target_price, fvg.timestamp, direction, mtf, t)
                draws.append(
                    Draw(
                        price=target_price,
                        kind=DrawKind.FVG,
                        tf=tf.label,
                        timestamp=fvg.timestamp,
                        taken=taken,
                    )
                )

        return draws

    def detect(
        self,
        mtf: MultiTimeframeData,
        t: datetime,
        direction: Direction,
    ) -> List[Draw]:
        """Detects and ranks untaken draws in `direction` as of time `t`.

        Args:
            mtf: Multi-timeframe data (D1 required for liquidity draws; H4/H1
                for FVG draws).
            t: Evaluation timestamp; only data closed at or before `t` is
                used anywhere in this method.
            direction: The candidate bias direction. Draws are targets BEYOND
                current price in this direction (below price for BEAR, above
                for BULL).

        Returns:
            Untaken draws only, ordered with all liquidity draws before all
            FVG draws (decision 2), nearest-to-current-price first within
            each type. Deduplicates draws within
            `equal_level_tolerance_atr * ATR(D1)` of each other, keeping the
            nearer one. Empty list if nothing qualifies.
        """

        current_price = self._current_price(mtf, t)

        liquidity = [d for d in self._liquidity_draws(mtf, t, direction, current_price) if not d.taken]
        fvg_draws = [d for d in self._fvg_draws(mtf, t, direction, current_price) if not d.taken]

        def distance(draw: Draw) -> float:
            return abs(draw.price - current_price)

        liquidity.sort(key=distance)
        fvg_draws.sort(key=distance)

        daily = mtf.as_of(Timeframe.D1, t)
        atr_values = atr(daily, period=self.config.atr_period) if daily else []
        tolerance_atr = self.config.equal_level_tolerance_atr
        latest_atr = next((v for v in reversed(atr_values) if v is not None), None)
        tolerance = tolerance_atr * latest_atr if latest_atr else 0.0

        def dedupe(draws: List[Draw]) -> List[Draw]:
            kept: List[Draw] = []
            for draw in draws:
                if any(abs(draw.price - k.price) <= tolerance for k in kept):
                    continue
                kept.append(draw)
            return kept

        return dedupe(liquidity) + dedupe(fvg_draws)
