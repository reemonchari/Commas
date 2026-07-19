"""Tests for Module 4 -- BosChochDetector."""

from __future__ import annotations

from scanner.bos_choch import BosChochDetector
from scanner.models import BreakType, Direction, Swing, SwingType
from tests.conftest import make_series


def _swing(index, price, kind):
    from datetime import datetime, timedelta

    return Swing(
        index=index,
        timestamp=datetime(2024, 1, 1) + timedelta(minutes=index),
        price=price,
        kind=kind,
    )


def test_wick_through_swing_high_without_close_is_no_break():
    series = make_series(
        [
            (1.00, 1.01, 0.99, 1.00),  # index 0: swing high candle, high=1.01
            (1.00, 1.03, 0.995, 1.005),  # index 1: wicks to 1.03 but closes at 1.005 (below 1.01)
        ]
    )
    swing_high = _swing(0, 1.01, SwingType.HIGH)
    detector = BosChochDetector()

    breaks = detector.detect(series, [swing_high])

    assert breaks == []


def test_close_through_swing_high_confirms_break_at_correct_candle():
    series = make_series(
        [
            (1.00, 1.01, 0.99, 1.00),  # index 0: swing high, high=1.01
            (1.00, 1.02, 0.99, 1.005),  # index 1: no close through
            (1.005, 1.03, 1.00, 1.02),  # index 2: closes through 1.01
        ]
    )
    swing_high = _swing(0, 1.01, SwingType.HIGH)
    detector = BosChochDetector()

    breaks = detector.detect(series, [swing_high])

    assert len(breaks) == 1
    assert breaks[0].confirm_index == 2
    assert breaks[0].direction == Direction.BULL


def test_first_break_establishes_trend_as_bos():
    series = make_series(
        [
            (1.00, 1.01, 0.99, 1.00),
            (1.00, 1.05, 0.99, 1.03),  # closes above 1.01 -> BOS
        ]
    )
    swing_high = _swing(0, 1.01, SwingType.HIGH)
    detector = BosChochDetector()

    breaks = detector.detect(series, [swing_high])

    assert breaks[0].kind == BreakType.BOS


def test_choch_after_trend_flip():
    series = make_series(
        [
            (1.00, 1.01, 0.99, 1.00),  # 0: swing high @1.01
            (1.00, 1.05, 0.99, 1.03),  # 1: closes above 1.01 -> bull BOS
            (1.03, 1.04, 0.90, 0.95),  # 2: swing low candle @0.90 (defined below)
            (0.95, 0.98, 0.85, 0.88),  # 3: closes below 0.90 -> bearish CHoCH (against bull trend)
        ]
    )
    swing_high = _swing(0, 1.01, SwingType.HIGH)
    swing_low = _swing(2, 0.90, SwingType.LOW)
    detector = BosChochDetector()

    breaks = detector.detect(series, [swing_high, swing_low])

    assert len(breaks) == 2
    assert breaks[0].kind == BreakType.BOS
    assert breaks[0].direction == Direction.BULL
    assert breaks[1].kind == BreakType.CHOCH
    assert breaks[1].direction == Direction.BEAR


def test_swing_broken_only_once():
    series = make_series(
        [
            (1.00, 1.01, 0.99, 1.00),  # 0: swing high @1.01
            (1.00, 1.05, 0.99, 1.03),  # 1: closes above -> break confirmed here
            (1.03, 1.08, 1.00, 1.06),  # 2: also closes above 1.01, but swing already broken
        ]
    )
    swing_high = _swing(0, 1.01, SwingType.HIGH)
    detector = BosChochDetector()

    breaks = detector.detect(series, [swing_high])

    assert len(breaks) == 1
    assert breaks[0].confirm_index == 1
