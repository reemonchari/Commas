"""Module 5 -- combines market structure and BOS/CHoCH into a single bias.

Responsibility: given a structure state and its confirmed breaks, determine
bullish, bearish, or neutral bias. A CHoCH is treated as a warning, not an
immediate flip -- the bias only flips once a BOS confirms the new direction
(handoff spec Stage 1 framing, applied here at the intra-timeframe level).

Note: this is intra-timeframe structural bias, distinct from the four-input
daily bias engine (Stage 1 of the multi-timeframe waterfall) which is Phase 2
work and is a strict AND of its four inputs per the resolved domain decision.
"""

from __future__ import annotations

from typing import List, Optional

from .config import ScannerConfig
from .models import (
    Bias,
    BiasResult,
    BreakType,
    Direction,
    MarketStructure,
    StructureBreak,
    StructureState,
)

_STRUCTURE_TO_DIRECTION = {
    MarketStructure.BULLISH: Direction.BULL,
    MarketStructure.BEARISH: Direction.BEAR,
}

_BIAS_FOR_DIRECTION = {
    Direction.BULL: Bias.BULL,
    Direction.BEAR: Bias.BEAR,
}


class BiasConfirmation:
    """Confirms a single bias from market structure and structure breaks."""

    def __init__(self, config: ScannerConfig = None):
        self.config = config or ScannerConfig()

    def confirm(
        self,
        structure: StructureState,
        breaks: List[StructureBreak],
    ) -> BiasResult:
        """Combines structure and breaks into one bias result.

        Args:
            structure: The current market structure classification.
            breaks: All confirmed structure breaks, in chronological order.

        Returns:
            A BiasResult. Rules:
              - Directional structure confirmed by a same-direction BOS ->
                that direction, no warning.
              - Most recent break is a CHoCH -> the PRE-CHoCH bias is kept
                (derived from structure), `choch_warning=True`. If there is
                no prior directional structure to fall back on, bias is
                NEUTRAL with the warning still set.
              - Sideways/unknown structure with no confirming break, or
                structure and breaks contradicting each other -> NEUTRAL,
                reason states the contradiction.
        """

        latest_break: Optional[StructureBreak] = breaks[-1] if breaks else None
        structure_direction = _STRUCTURE_TO_DIRECTION.get(structure.state)

        if latest_break is not None and latest_break.kind == BreakType.CHOCH:
            if structure_direction is not None and structure_direction != latest_break.direction:
                return BiasResult(
                    bias=_BIAS_FOR_DIRECTION[structure_direction],
                    reason=(
                        f"CHoCH warning ({latest_break.direction.value}) against prevailing "
                        f"structure ({structure.reason}); bias holds pre-CHoCH direction "
                        "until a confirming BOS"
                    ),
                    choch_warning=True,
                )
            return BiasResult(
                bias=Bias.NEUTRAL,
                reason=(
                    f"CHoCH warning ({latest_break.direction.value}) with no prior "
                    f"directional structure to fall back on ({structure.reason})"
                ),
                choch_warning=True,
            )

        if latest_break is not None and latest_break.kind == BreakType.BOS:
            if structure_direction == latest_break.direction:
                return BiasResult(
                    bias=_BIAS_FOR_DIRECTION[structure_direction],
                    reason=(
                        f"structure is {structure.state.value} ({structure.reason}) confirmed "
                        f"by {latest_break.direction.value} BOS"
                    ),
                    choch_warning=False,
                )
            return BiasResult(
                bias=Bias.NEUTRAL,
                reason=(
                    f"contradiction: structure is {structure.state.value} ({structure.reason}) "
                    f"but latest confirmed break is a {latest_break.direction.value} BOS"
                ),
                choch_warning=False,
            )

        if structure_direction is not None:
            return BiasResult(
                bias=Bias.NEUTRAL,
                reason=(
                    f"structure is {structure.state.value} ({structure.reason}) but no "
                    "confirming break exists yet"
                ),
                choch_warning=False,
            )

        return BiasResult(
            bias=Bias.NEUTRAL,
            reason=f"structure is {structure.state.value} ({structure.reason})",
            choch_warning=False,
        )
