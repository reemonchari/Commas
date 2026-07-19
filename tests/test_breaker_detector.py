"""Tests for Module 10 -- BreakerDetector."""

from __future__ import annotations

from scanner.breaker_detector import BreakerDetector
from scanner.config import ScannerConfig
from scanner.models import Direction
from scanner.swing_detector import SwingDetector
from tests.conftest import make_series


def test_bearish_breaker_after_failed_bullish_leg():
    # A bullish leg: swing low @ index 2, swing high @ index 4-ish, then
    # price closes back below the origin low -> bearish breaker.
    series = make_series(
        [
            (1.10, 1.11, 1.05, 1.06),  # 0
            (1.06, 1.07, 1.02, 1.03),  # 1
            (1.03, 1.04, 1.00, 1.01),  # 2: swing low candidate @ 1.00
            (1.01, 1.05, 1.005, 1.04),  # 3
            (1.04, 1.15, 1.03, 1.12),  # 4: swing high candidate @ 1.15
            (1.12, 1.13, 1.08, 1.09),  # 5
            (1.09, 1.10, 1.02, 1.05),  # 6
            (1.05, 1.06, 0.95, 0.97),  # 7: closes at 0.97, BELOW origin low 1.00 -> leg fails
        ]
    )
    config = ScannerConfig(swing_lookback=1)
    swings = SwingDetector(config).detect(series)
    detector = BreakerDetector(config)

    breakers = detector.detect(series, swings)

    bearish = [b for b in breakers if b.direction == Direction.BEAR]
    assert len(bearish) >= 1
    assert bearish[0].index == 2
    assert bearish[0].valid is True


def test_no_breaker_while_origin_low_holds():
    series = make_series(
        [
            (1.10, 1.11, 1.05, 1.06),
            (1.06, 1.07, 1.02, 1.03),
            (1.03, 1.04, 1.00, 1.01),  # swing low @ 1.00
            (1.01, 1.05, 1.005, 1.04),
            (1.04, 1.15, 1.03, 1.12),  # swing high @ 1.15
            (1.12, 1.13, 1.08, 1.09),
            (1.09, 1.10, 1.02, 1.05),
            (1.05, 1.06, 1.01, 1.03),  # closes at 1.03, still above origin low 1.00 -> no failure
        ]
    )
    config = ScannerConfig(swing_lookback=1)
    swings = SwingDetector(config).detect(series)
    detector = BreakerDetector(config)

    breakers = detector.detect(series, swings)

    assert breakers == []


def test_close_through_far_side_invalidates_breaker():
    series = make_series(
        [
            (1.10, 1.11, 1.05, 1.06),
            (1.06, 1.07, 1.02, 1.03),
            (1.03, 1.04, 1.00, 1.01),  # swing low @ 1.00 (candle range 1.00-1.04)
            (1.01, 1.05, 1.005, 1.04),
            (1.04, 1.15, 1.03, 1.12),  # swing high @ 1.15
            (1.12, 1.13, 1.08, 1.09),
            (1.09, 1.10, 1.02, 1.05),
            (1.05, 1.06, 0.95, 0.97),  # leg fails -> bearish breaker formed (top=1.04)
            (0.97, 1.10, 0.96, 1.08),  # closes at 1.08, ABOVE breaker top 1.04 -> invalidated
        ]
    )
    config = ScannerConfig(swing_lookback=1)
    swings = SwingDetector(config).detect(series)
    detector = BreakerDetector(config)

    breakers = detector.detect(series, swings)

    bearish = [b for b in breakers if b.direction == Direction.BEAR]
    assert len(bearish) >= 1
    assert bearish[0].valid is False


def test_wick_through_far_side_does_not_invalidate():
    series = make_series(
        [
            (1.10, 1.11, 1.05, 1.06),
            (1.06, 1.07, 1.02, 1.03),
            (1.03, 1.04, 1.00, 1.01),  # swing low @ 1.00 (candle range 1.00-1.04)
            (1.01, 1.05, 1.005, 1.04),
            (1.04, 1.15, 1.03, 1.12),  # swing high @ 1.15
            (1.12, 1.13, 1.08, 1.09),
            (1.09, 1.10, 1.02, 1.05),
            (1.05, 1.06, 0.95, 0.97),  # leg fails -> bearish breaker formed (top=1.04)
            (0.97, 1.10, 0.96, 1.00),  # wicks to 1.10 (above top 1.04) but CLOSES at 1.00 -> still valid
        ]
    )
    config = ScannerConfig(swing_lookback=1)
    swings = SwingDetector(config).detect(series)
    detector = BreakerDetector(config)

    breakers = detector.detect(series, swings)

    bearish = [b for b in breakers if b.direction == Direction.BEAR]
    assert len(bearish) >= 1
    assert bearish[0].valid is True


def test_empty_candles_raises():
    detector = BreakerDetector()
    import pytest

    with pytest.raises(ValueError):
        detector.detect([], [])
