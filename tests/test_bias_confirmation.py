"""Tests for Module 5 -- BiasConfirmation."""

from __future__ import annotations

from datetime import datetime, timedelta

from scanner.bias_confirmation import BiasConfirmation
from scanner.models import (
    Bias,
    BreakType,
    Direction,
    MarketStructure,
    StructureBreak,
    StructureState,
    Swing,
    SwingType,
)

T0 = datetime(2024, 1, 1)


def _swing(index, price, kind):
    return Swing(index=index, timestamp=T0 + timedelta(minutes=index), price=price, kind=kind)


def _break(kind, direction, index=1):
    return StructureBreak(
        kind=kind,
        direction=direction,
        broken_swing=_swing(0, 1.0, SwingType.HIGH if direction == Direction.BULL else SwingType.LOW),
        confirm_index=index,
        confirm_timestamp=T0 + timedelta(minutes=index),
        confirm_close=1.05,
    )


def test_bos_aligned_with_structure_gives_directional_bias():
    structure = StructureState(state=MarketStructure.BULLISH, reason="HH and HL")
    breaks = [_break(BreakType.BOS, Direction.BULL)]
    confirmation = BiasConfirmation()

    result = confirmation.confirm(structure, breaks)

    assert result.bias == Bias.BULL
    assert result.choch_warning is False


def test_choch_is_warning_not_flip():
    structure = StructureState(state=MarketStructure.BULLISH, reason="HH and HL")
    breaks = [
        _break(BreakType.BOS, Direction.BULL, index=1),
        _break(BreakType.CHOCH, Direction.BEAR, index=2),
    ]
    confirmation = BiasConfirmation()

    result = confirmation.confirm(structure, breaks)

    # Bias holds the pre-CHoCH (bullish, from structure) direction, but flags the warning.
    assert result.bias == Bias.BULL
    assert result.choch_warning is True


def test_choch_then_confirming_bos_flips_bias():
    structure = StructureState(state=MarketStructure.BEARISH, reason="LH and LL")
    breaks = [
        _break(BreakType.CHOCH, Direction.BEAR, index=1),
        _break(BreakType.BOS, Direction.BEAR, index=2),
    ]
    confirmation = BiasConfirmation()

    result = confirmation.confirm(structure, breaks)

    assert result.bias == Bias.BEAR
    assert result.choch_warning is False


def test_contradiction_gives_neutral():
    structure = StructureState(state=MarketStructure.BEARISH, reason="LH and LL")
    breaks = [_break(BreakType.BOS, Direction.BULL)]
    confirmation = BiasConfirmation()

    result = confirmation.confirm(structure, breaks)

    assert result.bias == Bias.NEUTRAL


def test_sideways_no_breaks_is_neutral():
    structure = StructureState(state=MarketStructure.SIDEWAYS, reason="mixed")
    confirmation = BiasConfirmation()

    result = confirmation.confirm(structure, [])

    assert result.bias == Bias.NEUTRAL
