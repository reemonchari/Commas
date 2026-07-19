"""Tests for Module 7 -- DisplacementFvgDetector."""

from __future__ import annotations

from scanner.config import ScannerConfig
from scanner.displacement_fvg import DisplacementFvgDetector
from scanner.models import Direction, FVGGrade, FVGStatus
from tests.conftest import make_series


def test_bullish_fvg_detected_on_3_candle_pattern():
    series = make_series(
        [
            (1.00, 1.02, 0.99, 1.01),  # index 0: high = 1.02
            (1.01, 1.10, 1.00, 1.08),  # index 1: displacement candle
            (1.08, 1.12, 1.05, 1.10),  # index 2: low = 1.05 > high[0]=1.02 -> bullish FVG
        ]
    )
    detector = DisplacementFvgDetector()

    fvgs = detector.detect_fvgs(series)

    assert len(fvgs) == 1
    assert fvgs[0].direction == Direction.BULL
    assert fvgs[0].bottom == 1.02
    assert fvgs[0].top == 1.05
    assert fvgs[0].index == 2


def test_bearish_fvg_detected_on_3_candle_pattern():
    series = make_series(
        [
            (1.10, 1.11, 1.08, 1.09),  # index 0: low = 1.08
            (1.09, 1.00, 0.95, 0.98),  # index 1: displacement down (note: high must be >= max(o,c))
            (0.98, 1.00, 0.90, 0.95),  # index 2: high = 1.00 < low[0]=1.08? need low[0] > high[2]
        ]
    )
    # Rebuild explicitly to satisfy validity and the bearish gap condition low[0] > high[2].
    series = make_series(
        [
            (1.10, 1.11, 1.08, 1.09),  # index 0: low = 1.08
            (1.09, 1.09, 0.95, 0.98),  # index 1: displacement down
            (0.98, 1.00, 0.90, 0.95),  # index 2: high = 1.00 < low[0] = 1.08 -> bearish FVG
        ]
    )
    detector = DisplacementFvgDetector()

    fvgs = detector.detect_fvgs(series)

    assert len(fvgs) == 1
    assert fvgs[0].direction == Direction.BEAR
    assert fvgs[0].top == 1.08
    assert fvgs[0].bottom == 1.00


def test_no_fvg_on_overlapping_candles():
    series = make_series(
        [
            (1.00, 1.05, 0.99, 1.02),
            (1.02, 1.06, 1.00, 1.04),
            (1.04, 1.07, 1.01, 1.05),  # low(1.01) overlaps high[0]=1.05 -> no gap
        ]
    )
    detector = DisplacementFvgDetector()

    fvgs = detector.detect_fvgs(series)

    assert fvgs == []


def _bullish_gap_series(follow_up):
    base = [
        (1.00, 1.02, 0.99, 1.01),  # index 0
        (1.01, 1.10, 1.00, 1.08),  # index 1
        (1.08, 1.12, 1.05, 1.10),  # index 2: gap (1.02, 1.05)
    ]
    return make_series(base + follow_up)


def test_lifecycle_grade_a_when_midpoint_never_reached():
    series = _bullish_gap_series(
        [
            (1.10, 1.15, 1.09, 1.13),  # stays well above midpoint (1.035)
        ]
    )
    detector = DisplacementFvgDetector()
    fvgs = detector.detect_fvgs(series)

    updated = detector.update_lifecycle(fvgs, series)

    assert updated[0].grade == FVGGrade.A
    assert updated[0].status == FVGStatus.OPEN


def test_lifecycle_grade_b_wick_past_midpoint_no_close_beyond():
    # Gap is (bottom=1.02, top=1.05, midpoint=1.035). A wick down to 1.03
    # fills ~67% of the gap (past the 50% midpoint, short of the 75%
    # threshold for grade C) and closes back at 1.09, well above the gap --
    # this should land as grade B.
    series = _bullish_gap_series(
        [
            (1.10, 1.11, 1.03, 1.09),
        ]
    )
    detector = DisplacementFvgDetector()
    fvgs = detector.detect_fvgs(series)

    updated = detector.update_lifecycle(fvgs, series)

    assert updated[0].grade == FVGGrade.B
    assert updated[0].status == FVGStatus.PARTIAL


def test_lifecycle_invalid_and_inverted_on_close_through_far_side():
    series = _bullish_gap_series(
        [
            (1.10, 1.11, 0.99, 1.00),  # closes at 1.00, fully through bottom (1.02)
        ]
    )
    detector = DisplacementFvgDetector()
    fvgs = detector.detect_fvgs(series)

    updated = detector.update_lifecycle(fvgs, series)

    assert updated[0].grade == FVGGrade.INVALID
    assert updated[0].status == FVGStatus.INVALIDATED
    assert updated[0].inverted is True


def test_displacement_via_body_multiple():
    # 20 quiet candles (small bodies), then a big body candle.
    quiet = [(1.00, 1.001, 0.999, 1.0005) for _ in range(20)]
    big = [(1.0005, 1.05, 1.0000, 1.045)]
    series = make_series(quiet + big)
    config = ScannerConfig(displacement_avg_period=20, displacement_multiplier=1.5)
    detector = DisplacementFvgDetector(config)

    displacements = detector.detect_displacement(series)

    assert any(d.index == 20 and d.via_body for d in displacements)


def test_displacement_via_fvg_independent_of_body():
    series = make_series(
        [
            (1.00, 1.02, 0.99, 1.01),
            (1.01, 1.10, 1.00, 1.08),
            (1.08, 1.12, 1.05, 1.10),  # confirms bullish FVG here (index 2)
        ]
    )
    detector = DisplacementFvgDetector()

    displacements = detector.detect_displacement(series)

    assert any(d.index == 2 and d.via_fvg for d in displacements)
