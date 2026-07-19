"""Tests for Module 3 -- MarketStructureAnalyzer."""

from __future__ import annotations

from datetime import datetime, timedelta

from scanner.market_structure import MarketStructureAnalyzer
from scanner.models import MarketStructure, Swing, SwingType

T0 = datetime(2024, 1, 1)


def _swing(index, price, kind):
    return Swing(index=index, timestamp=T0 + timedelta(minutes=index), price=price, kind=kind)


def test_bullish_structure_higher_high_higher_low():
    swings = [
        _swing(0, 1.00, SwingType.LOW),
        _swing(1, 1.10, SwingType.HIGH),
        _swing(2, 1.05, SwingType.LOW),
        _swing(3, 1.15, SwingType.HIGH),
    ]
    analyzer = MarketStructureAnalyzer()

    state = analyzer.analyze(swings)

    assert state.state == MarketStructure.BULLISH
    assert "HH" in state.reason
    assert "HL" in state.reason


def test_bearish_structure_lower_high_lower_low():
    swings = [
        _swing(0, 1.10, SwingType.HIGH),
        _swing(1, 1.00, SwingType.LOW),
        _swing(2, 1.05, SwingType.HIGH),
        _swing(3, 0.95, SwingType.LOW),
    ]
    analyzer = MarketStructureAnalyzer()

    state = analyzer.analyze(swings)

    assert state.state == MarketStructure.BEARISH
    assert "LH" in state.reason
    assert "LL" in state.reason


def test_sideways_mixed_hh_ll():
    swings = [
        _swing(0, 1.00, SwingType.LOW),
        _swing(1, 1.10, SwingType.HIGH),
        _swing(2, 0.90, SwingType.LOW),  # lower low
        _swing(3, 1.15, SwingType.HIGH),  # higher high
    ]
    analyzer = MarketStructureAnalyzer()

    state = analyzer.analyze(swings)

    assert state.state == MarketStructure.SIDEWAYS


def test_unknown_when_fewer_than_two_highs():
    swings = [
        _swing(0, 1.00, SwingType.LOW),
        _swing(1, 1.10, SwingType.HIGH),
        _swing(2, 0.95, SwingType.LOW),
    ]
    analyzer = MarketStructureAnalyzer()

    state = analyzer.analyze(swings)

    assert state.state == MarketStructure.UNKNOWN
    assert "insufficient" in state.reason


def test_unknown_when_no_swings():
    analyzer = MarketStructureAnalyzer()

    state = analyzer.analyze([])

    assert state.state == MarketStructure.UNKNOWN


def test_equal_swings_are_sideways_not_guessed():
    swings = [
        _swing(0, 1.00, SwingType.LOW),
        _swing(1, 1.10, SwingType.HIGH),
        _swing(2, 1.00, SwingType.LOW),  # equal low
        _swing(3, 1.10, SwingType.HIGH),  # equal high
    ]
    analyzer = MarketStructureAnalyzer()

    state = analyzer.analyze(swings)

    assert state.state == MarketStructure.SIDEWAYS
    assert "equal" in state.reason.lower()
