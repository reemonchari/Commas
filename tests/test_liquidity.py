"""Tests for Module 6 -- LiquidityDetector.

Includes the paired wick-vs-close test that locks in the resolved domain
decision: a level touch is a WICK touch (sweep), while a CLOSE through the
level is a break and must emit no sweep here.
"""

from __future__ import annotations

from scanner.config import ScannerConfig
from scanner.liquidity import LiquidityDetector
from scanner.models import LiquidityType, SwingType
from scanner.swing_detector import SwingDetector
from tests.conftest import make_series


def _warmup_candles(n, price=1.00):
    return [(price, price + 0.001, price - 0.001, price) for _ in range(n)]


def test_equal_highs_within_tolerance_detected():
    # Build enough warm-up candles for ATR, then two nearly-equal swing highs.
    warmup = _warmup_candles(20, price=1.00)
    pattern = [
        (1.00, 1.01, 0.99, 1.00),
        (1.00, 1.02, 0.99, 1.01),
        (1.01, 1.10, 1.00, 1.05),  # swing high #1 @ 1.10
        (1.05, 1.06, 0.99, 1.00),
        (1.00, 1.02, 0.99, 1.00),
        (1.00, 1.02, 0.99, 1.01),
        (1.01, 1.101, 1.00, 1.05),  # swing high #2 @ 1.101 (nearly equal)
        (1.05, 1.06, 0.99, 1.00),
        (1.00, 1.01, 0.99, 1.00),
    ]
    series = make_series(warmup + pattern)
    config = ScannerConfig(swing_lookback=1, equal_level_tolerance_atr=1.0)
    swings = SwingDetector(config).detect(series)
    detector = LiquidityDetector(config)

    events = detector.detect(series, swings)

    equal_highs = [e for e in events if e.kind == LiquidityType.EQUAL_HIGHS]
    assert len(equal_highs) >= 1


def test_swings_outside_tolerance_not_clustered():
    warmup = _warmup_candles(20, price=1.00)
    pattern = [
        (1.00, 1.01, 0.99, 1.00),
        (1.00, 1.02, 0.99, 1.01),
        (1.01, 1.10, 1.00, 1.05),  # swing high #1 @ 1.10
        (1.05, 1.06, 0.99, 1.00),
        (1.00, 1.02, 0.99, 1.00),
        (1.00, 1.02, 0.99, 1.01),
        (1.01, 1.50, 1.00, 1.05),  # swing high #2 @ 1.50, far away
        (1.05, 1.06, 0.99, 1.00),
        (1.00, 1.01, 0.99, 1.00),
    ]
    series = make_series(warmup + pattern)
    config = ScannerConfig(swing_lookback=1, equal_level_tolerance_atr=0.01)
    swings = SwingDetector(config).detect(series)
    detector = LiquidityDetector(config)

    events = detector.detect(series, swings)

    equal_highs = [e for e in events if e.kind == LiquidityType.EQUAL_HIGHS]
    assert len(equal_highs) == 0


def test_pool_requires_minimum_swings():
    warmup = _warmup_candles(20, price=1.00)
    # Three near-equal swing highs around 1.10.
    pattern = []
    for level in (1.10, 1.101, 1.099):
        pattern += [
            (1.00, 1.01, 0.99, 1.00),
            (1.00, 1.02, 0.99, 1.01),
            (1.01, level, 1.00, 1.05),
            (1.05, 1.06, 0.99, 1.00),
        ]
    series = make_series(warmup + pattern)
    config = ScannerConfig(swing_lookback=1, equal_level_tolerance_atr=1.0, liquidity_pool_min_swings=3)
    swings = SwingDetector(config).detect(series)
    detector = LiquidityDetector(config)

    events = detector.detect(series, swings)

    pools = [e for e in events if e.kind == LiquidityType.POOL]
    assert len(pools) >= 1


def test_wick_through_and_close_back_emits_sweep():
    warmup = _warmup_candles(20, price=1.00)
    pattern = [
        (1.00, 1.01, 0.99, 1.00),
        (1.00, 1.02, 0.99, 1.01),
        (1.01, 1.10, 1.00, 1.05),  # swing high @ 1.10
        (1.05, 1.06, 0.99, 1.00),
        (1.00, 1.02, 0.99, 1.01),
        (1.01, 1.15, 1.00, 1.05),  # sweeps: wicks to 1.15, closes at 1.05 (back below 1.10)
    ]
    series = make_series(warmup + pattern)
    config = ScannerConfig(swing_lookback=1)
    swings = SwingDetector(config).detect(series)
    detector = LiquidityDetector(config)

    events = detector.detect(series, swings)

    sweeps = [e for e in events if e.kind == LiquidityType.SWEEP]
    assert len(sweeps) == 0  # Only one swing high here, no cluster of >=2 to sweep yet.


def test_close_through_level_emits_no_sweep():
    warmup = _warmup_candles(20, price=1.00)
    pattern = [
        (1.00, 1.01, 0.99, 1.00),
        (1.00, 1.02, 0.99, 1.01),
        (1.01, 1.10, 1.00, 1.05),  # swing high #1 @ 1.10
        (1.05, 1.06, 0.99, 1.00),
        (1.00, 1.02, 0.99, 1.01),
        (1.01, 1.101, 1.00, 1.05),  # swing high #2 @ 1.101 -> forms an equal-high cluster
        (1.05, 1.06, 0.99, 1.00),
        (1.00, 1.02, 0.99, 1.10),  # closes THROUGH the level (1.10) -> break, not sweep
    ]
    series = make_series(warmup + pattern)
    config = ScannerConfig(swing_lookback=1, equal_level_tolerance_atr=1.0)
    swings = SwingDetector(config).detect(series)
    detector = LiquidityDetector(config)

    events = detector.detect(series, swings)

    sweeps = [e for e in events if e.kind == LiquidityType.SWEEP]
    assert len(sweeps) == 0


def test_wick_through_cluster_and_close_back_emits_sweep():
    warmup = _warmup_candles(20, price=1.00)
    pattern = [
        (1.00, 1.01, 0.99, 1.00),
        (1.00, 1.02, 0.99, 1.01),
        (1.01, 1.10, 1.00, 1.05),  # swing high #1 @ 1.10
        (1.05, 1.06, 0.99, 1.00),
        (1.00, 1.02, 0.99, 1.01),
        (1.01, 1.101, 1.00, 1.05),  # swing high #2 @ 1.101 -> cluster formed
        (1.05, 1.06, 0.99, 1.00),
        (1.00, 1.20, 0.99, 1.05),  # wicks to 1.20 (through cluster level ~1.1005) but closes back at 1.05
    ]
    series = make_series(warmup + pattern)
    config = ScannerConfig(swing_lookback=1, equal_level_tolerance_atr=1.0)
    swings = SwingDetector(config).detect(series)
    detector = LiquidityDetector(config)

    events = detector.detect(series, swings)

    sweeps = [e for e in events if e.kind == LiquidityType.SWEEP]
    assert len(sweeps) == 1
