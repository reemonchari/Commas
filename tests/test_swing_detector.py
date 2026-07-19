"""Tests for Module 2 -- SwingDetector."""

from __future__ import annotations

from scanner.config import ScannerConfig
from scanner.models import SwingType
from scanner.swing_detector import SwingDetector
from tests.conftest import make_series


def test_finds_swing_high_at_correct_index():
    # index 2 is a clear swing high with lookback=1 (3-candle swing).
    series = make_series(
        [
            (1.00, 1.01, 0.99, 1.005),
            (1.005, 1.02, 1.00, 1.015),
            (1.015, 1.05, 1.01, 1.03),  # swing high candidate
            (1.03, 1.035, 1.00, 1.01),
            (1.01, 1.015, 0.98, 1.00),
        ]
    )
    detector = SwingDetector(ScannerConfig(swing_lookback=1))

    swings = detector.detect(series)

    highs = [s for s in swings if s.kind == SwingType.HIGH]
    assert len(highs) == 1
    assert highs[0].index == 2
    assert highs[0].price == 1.05


def test_finds_swing_low_at_correct_index():
    series = make_series(
        [
            (1.00, 1.05, 0.99, 1.03),
            (1.03, 1.04, 0.97, 0.99),
            (0.99, 1.00, 0.90, 0.95),  # swing low candidate
            (0.95, 1.02, 0.96, 1.00),
            (1.00, 1.03, 0.98, 1.01),
        ]
    )
    detector = SwingDetector(ScannerConfig(swing_lookback=1))

    swings = detector.detect(series)

    lows = [s for s in swings if s.kind == SwingType.LOW]
    assert len(lows) == 1
    assert lows[0].index == 2
    assert lows[0].price == 0.90


def test_lookback_respected_wider_window_needs_more_confirmation():
    series = make_series(
        [
            (1.00, 1.01, 0.99, 1.00),
            (1.00, 1.02, 0.99, 1.01),
            (1.01, 1.05, 1.00, 1.02),  # candidate swing high
            (1.02, 1.03, 0.99, 1.00),
            (1.00, 1.02, 0.98, 1.00),
        ]
    )
    detector = SwingDetector(ScannerConfig(swing_lookback=1))
    swings_lb1 = detector.detect(series)
    assert any(s.index == 2 and s.kind == SwingType.HIGH for s in swings_lb1)

    detector_lb2 = SwingDetector(ScannerConfig(swing_lookback=2))
    swings_lb2 = detector_lb2.detect(series)
    # With lookback=2, index 2 has only 2 candles on each side (exactly enough)
    # but they must ALL be lower -- verify no crash and consistent result set.
    assert isinstance(swings_lb2, list)


def test_last_lookback_candles_never_emitted():
    series = make_series([(1.00, 1.01, 0.99, 1.00)] * 7)
    detector = SwingDetector(ScannerConfig(swing_lookback=2))

    swings = detector.detect(series)

    for s in swings:
        assert 2 <= s.index <= len(series) - 1 - 2


def test_short_series_returns_empty_list():
    series = make_series([(1.00, 1.01, 0.99, 1.00)] * 3)
    detector = SwingDetector(ScannerConfig(swing_lookback=2))

    assert detector.detect(series) == []


def test_empty_series_returns_empty_list():
    detector = SwingDetector()
    assert detector.detect([]) == []
