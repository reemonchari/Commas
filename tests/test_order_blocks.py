"""Tests for Module 8 -- OrderBlockDetector."""

from __future__ import annotations

from scanner.config import ScannerConfig
from scanner.displacement_fvg import DisplacementFvgDetector
from scanner.models import Direction
from scanner.order_blocks import OrderBlockDetector
from scanner.swing_detector import SwingDetector
from tests.conftest import make_series


def _bullish_setup_series():
    # A swing low forms, then a bearish candle wicks below it (the OB candle),
    # then a strong bullish displacement candle.
    return make_series(
        [
            (1.05, 1.06, 1.00, 1.02),  # 0
            (1.02, 1.03, 0.98, 1.00),  # 1
            (1.00, 1.01, 0.90, 0.95),  # 2: swing low candidate @ 0.90 (needs neighbors higher)
            (0.95, 0.97, 0.91, 0.93),  # 3
            (0.93, 0.94, 0.89, 0.90),  # 4: bearish OB candle, wicks to 0.89 (below swing low 0.90)
            (0.90, 1.20, 0.90, 1.18),  # 5: strong bullish displacement
        ]
    )


def test_ob_found_behind_displacement_with_swept_swing():
    series = _bullish_setup_series()
    config = ScannerConfig(swing_lookback=1, displacement_multiplier=1.2, displacement_avg_period=3)
    swings = SwingDetector(config).detect(series)
    displacements = DisplacementFvgDetector(config).detect_displacement(series)
    bull_displacements = [d for d in displacements if d.direction == Direction.BULL]
    assert bull_displacements

    detector = OrderBlockDetector(config)
    obs = detector.detect(series, swings, bull_displacements)

    assert len(obs) >= 1
    assert obs[0].direction == Direction.BULL
    assert obs[0].valid is True


def test_no_displacement_means_no_order_block():
    series = make_series([(1.00, 1.01, 0.99, 1.00) for _ in range(10)])
    config = ScannerConfig()
    swings = SwingDetector(config).detect(series)
    detector = OrderBlockDetector(config)

    obs = detector.detect(series, swings, [])

    assert obs == []


def test_close_through_zone_invalidates_order_block():
    series = _bullish_setup_series()
    # Add a candle that closes back below the OB's bottom (0.89), invalidating it.
    series = series + make_series([(1.18, 1.19, 0.80, 0.85)])[0:1]
    # Re-timestamp properly by rebuilding as one series:
    from tests.conftest import make_candle

    base = _bullish_setup_series()
    extra = make_candle(1.18, 1.19, 0.80, 0.85, index=len(base))
    series = base + [extra]

    config = ScannerConfig(swing_lookback=1, displacement_multiplier=1.2, displacement_avg_period=3)
    swings = SwingDetector(config).detect(series)
    displacements = DisplacementFvgDetector(config).detect_displacement(series)
    bull_displacements = [d for d in displacements if d.direction == Direction.BULL]

    detector = OrderBlockDetector(config)
    obs = detector.detect(series, swings, bull_displacements)

    assert len(obs) >= 1
    assert obs[0].valid is False
