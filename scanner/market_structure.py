"""Module 3 -- classifies market structure from swings.

Responsibility: given a list of swings, determine whether the market is
bullish, bearish, sideways, or unknown by comparing the last two swing highs
and the last two swing lows. Never guesses when data is insufficient.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from .config import ScannerConfig
from .models import MarketStructure, StructureState, Swing, SwingType


class MarketStructureAnalyzer:
    """Determines the current market structure from a series of swings."""

    def __init__(self, config: ScannerConfig = None):
        self.config = config or ScannerConfig()

    def _last_two(self, swings: List[Swing], kind: SwingType) -> Optional[Tuple[Swing, Swing]]:
        """Returns the last two swings of the given kind, in chronological
        order, or None if fewer than two exist."""

        matching = [s for s in swings if s.kind == kind]
        if len(matching) < 2:
            return None
        return matching[-2], matching[-1]

    def analyze(self, swings: List[Swing]) -> StructureState:
        """Classifies market structure from the most recent swing highs/lows.

        Args:
            swings: Swings in chronological order (as produced by
                `SwingDetector.detect`).

        Returns:
            A StructureState. Requires at least two swing highs AND at least
            two swing lows; otherwise the state is UNKNOWN with a reason
            explaining what's missing -- structure is never guessed.
        """

        highs = self._last_two(swings, SwingType.HIGH)
        lows = self._last_two(swings, SwingType.LOW)

        if highs is None or lows is None:
            return StructureState(
                state=MarketStructure.UNKNOWN,
                reason="insufficient swings: need at least 2 swing highs and 2 swing lows",
                swings_used=tuple(),
            )

        prev_high, last_high = highs
        prev_low, last_low = lows
        swings_used = (prev_high, last_high, prev_low, last_low)

        higher_high = last_high.price > prev_high.price
        lower_high = last_high.price < prev_high.price
        higher_low = last_low.price > prev_low.price
        lower_low = last_low.price < prev_low.price

        high_desc = f"high {last_high.price} vs prior high {prev_high.price}"
        low_desc = f"low {last_low.price} vs prior low {prev_low.price}"

        if higher_high and higher_low:
            return StructureState(
                state=MarketStructure.BULLISH,
                reason=f"HH ({high_desc}) and HL ({low_desc})",
                swings_used=swings_used,
            )

        if lower_high and lower_low:
            return StructureState(
                state=MarketStructure.BEARISH,
                reason=f"LH ({high_desc}) and LL ({low_desc})",
                swings_used=swings_used,
            )

        if (higher_high and lower_low) or (lower_high and higher_low):
            return StructureState(
                state=MarketStructure.SIDEWAYS,
                reason=f"mixed structure: {high_desc}, {low_desc}",
                swings_used=swings_used,
            )

        return StructureState(
            state=MarketStructure.SIDEWAYS,
            reason=f"equal swing(s), ambiguous structure: {high_desc}, {low_desc}",
            swings_used=swings_used,
        )
