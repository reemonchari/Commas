"""Module 8 -- detects ICT Order Blocks.

Responsibility: given candles, swings, and displacement events, find the
order block candle behind each qualifying displacement, mark confluence with
bias/FVGs, and invalidate order blocks once price closes through them.

Per the resolved domain decision (level touch = wick touch), an order block's
originating candle only needs to have WICKED through the relevant swing to
qualify -- a close through is not required. Invalidation, by contrast, is a
close-through event, mirroring the FVG and BOS/CHoCH rules.
"""

from __future__ import annotations

from dataclasses import replace
from typing import List, Optional

from .config import ScannerConfig
from .models import (
    BiasResult,
    Bias,
    Candle,
    Direction,
    Displacement,
    FVG,
    OrderBlock,
    Swing,
    SwingType,
)


class OrderBlockDetector:
    """Detects, confirms, and invalidates ICT order blocks."""

    def __init__(self, config: ScannerConfig = None):
        self.config = config or ScannerConfig()

    def _most_recent_swing_before(
        self, swings: List[Swing], index: int, kind: SwingType
    ) -> Optional[Swing]:
        """Returns the most recent swing of `kind` at or before `index`."""

        candidates = [s for s in swings if s.kind == kind and s.index <= index]
        if not candidates:
            return None
        return max(candidates, key=lambda s: s.index)

    def _find_ob_candle(
        self,
        candles: List[Candle],
        swings: List[Swing],
        displacement: Displacement,
    ) -> Optional[int]:
        """Finds the index of the order block candle behind a displacement.

        Walks backward from the displacement candle looking for the nearest
        opposite-direction candle whose wick traded through the most recent
        relevant swing (a swing low for a bullish OB, a swing high for a
        bearish OB), within `config.ob_sweep_lookback` candles.
        """

        lookback = self.config.ob_sweep_lookback
        start = max(0, displacement.index - lookback)

        swing_kind = SwingType.LOW if displacement.direction == Direction.BULL else SwingType.HIGH
        relevant_swing = self._most_recent_swing_before(
            swings, displacement.index, swing_kind
        )
        if relevant_swing is None:
            return None

        for i in range(displacement.index - 1, start - 1, -1):
            candle = candles[i]
            is_opposite = (
                candle.close < candle.open
                if displacement.direction == Direction.BULL
                else candle.close > candle.open
            )
            if not is_opposite:
                continue

            if displacement.direction == Direction.BULL:
                swept = candle.low <= relevant_swing.price
            else:
                swept = candle.high >= relevant_swing.price

            if swept:
                return i

        return None

    def _overlaps_fvg(self, top: float, bottom: float, fvgs: List[FVG], direction: Direction) -> bool:
        """Returns True if any same-direction FVG range overlaps [bottom, top]."""

        for fvg in fvgs:
            if fvg.direction != direction:
                continue
            if fvg.bottom <= top and fvg.top >= bottom:
                return True
        return False

    def detect(
        self,
        candles: List[Candle],
        swings: List[Swing],
        displacements: List[Displacement],
        fvgs: Optional[List[FVG]] = None,
        bias: Optional[BiasResult] = None,
    ) -> List[OrderBlock]:
        """Detects order blocks behind qualifying displacements.

        Args:
            candles: The full candle series.
            swings: Swings detected over the same series.
            displacements: Displacement events (as produced by
                `DisplacementFvgDetector.detect_displacement`).
            fvgs: Optional FVGs, used to mark confluence (does not gate).
            bias: Optional bias result, used to mark alignment (does not
                gate).

        Returns:
            OrderBlock instances, one per displacement with a qualifying
            origin candle, sorted by index. Displacements with no qualifying
            origin candle produce no order block. Invalidated blocks (a
            later candle CLOSED beyond the zone) remain in the output with
            `valid=False`.

        Raises:
            ValueError: If candles is empty.
        """

        if not candles:
            raise ValueError("candles must not be empty")

        fvgs = fvgs or []
        blocks: List[OrderBlock] = []

        for displacement in displacements:
            ob_index = self._find_ob_candle(candles, swings, displacement)
            if ob_index is None:
                continue

            ob_candle = candles[ob_index]
            top = ob_candle.high
            bottom = ob_candle.low

            valid = True
            for i in range(displacement.index, len(candles)):
                candle = candles[i]
                if displacement.direction == Direction.BULL and candle.close < bottom:
                    valid = False
                    break
                if displacement.direction == Direction.BEAR and candle.close > top:
                    valid = False
                    break

            aligned_with_bias: Optional[bool] = None
            if bias is not None:
                bias_direction = {Bias.BULL: Direction.BULL, Bias.BEAR: Direction.BEAR}.get(
                    bias.bias
                )
                aligned_with_bias = bias_direction == displacement.direction

            overlaps_fvg = self._overlaps_fvg(top, bottom, fvgs, displacement.direction)

            blocks.append(
                OrderBlock(
                    direction=displacement.direction,
                    top=top,
                    bottom=bottom,
                    index=ob_index,
                    timestamp=ob_candle.timestamp,
                    valid=valid,
                    displacement_index=displacement.index,
                    aligned_with_bias=aligned_with_bias,
                    overlaps_fvg=overlaps_fvg,
                )
            )

        blocks.sort(key=lambda b: b.index)
        return blocks
