"""Tests for Module 12 -- DrawDetector.

Locks in resolved domain decision 2: liquidity draws always outrank FVG
draws regardless of distance; nearest-first applies only within a type.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from scanner.config import ScannerConfig
from scanner.draw_detector import DrawDetector
from scanner.models import Candle, Direction, DrawKind
from scanner.timeframes import MultiTimeframeData, NY_TZ, Timeframe


def _d(ts, o, h, l, c):
    return Candle(timestamp=ts, open=o, high=h, low=l, close=c)


def test_liquidity_draw_ordered_before_nearer_fvg_draw():
    t0 = datetime(2024, 1, 10, 0, 0, tzinfo=NY_TZ)

    # Daily series with a clean swing low at 1.00, well below current price 1.20.
    daily = []
    base = t0 - timedelta(days=10)
    prices = [1.20, 1.18, 1.10, 1.00, 1.08, 1.15, 1.20, 1.22, 1.21, 1.20]
    for i, p in enumerate(prices):
        ts = base + timedelta(days=i)
        daily.append(_d(ts, p, p + 0.01, p - 0.01, p))

    # An unfilled bearish H4 FVG whose tip (1.15) is NEARER to current price
    # (1.20) than the liquidity draw (1.00) -- liquidity must still win.
    h4 = [
        Candle(timestamp=t0 - timedelta(hours=12), open=1.20, high=1.205, low=1.195, close=1.19),
        Candle(timestamp=t0 - timedelta(hours=8), open=1.19, high=1.191, low=1.15, close=1.16),
        Candle(timestamp=t0 - timedelta(hours=4), open=1.16, high=1.161, low=1.155, close=1.158),
    ]

    mtf = MultiTimeframeData({Timeframe.D1: daily, Timeframe.H4: h4})
    detector = DrawDetector()

    draws = detector.detect(mtf, t0, Direction.BEAR)

    assert len(draws) >= 1
    assert draws[0].kind == DrawKind.LIQUIDITY


def test_nearest_first_within_liquidity_type():
    # t0 must be late enough that BOTH swing lows' candles have fully closed
    # (a D1 bar closes a full day after it opens) AND both fall inside the
    # default 7-day draw_lookback_days window measured back from t0.
    base = datetime(2024, 1, 1, 0, 0, tzinfo=NY_TZ)

    # The FARTHER/deeper low (0.90) forms first, then price recovers and
    # forms a NEARER low (1.10) later -- so the earlier deep low never gets
    # swept by the later shallower one, and both survive as untaken draws.
    prices = [1.30, 1.28, 1.20, 0.90, 1.18, 1.25, 1.30, 1.28, 1.20, 1.10, 1.18, 1.25, 1.30, 1.30]
    daily = [
        _d(base + timedelta(days=i), p, p + 0.01, p - 0.01, p) for i, p in enumerate(prices)
    ]
    t0 = daily[-1].timestamp + timedelta(days=1)  # just after the last candle closes

    mtf = MultiTimeframeData({Timeframe.D1: daily})
    detector = DrawDetector(ScannerConfig(draw_lookback_days=14))

    draws = detector.detect(mtf, t0, Direction.BEAR)
    liquidity_draws = [d for d in draws if d.kind == DrawKind.LIQUIDITY]

    assert len(liquidity_draws) >= 2
    distances = [abs(d.price - 1.30) for d in liquidity_draws]
    assert distances == sorted(distances)


def test_taken_draw_excluded():
    t0 = datetime(2024, 1, 10, 0, 0, tzinfo=NY_TZ)
    base = t0 - timedelta(days=10)
    # Swing low at 1.00, but a later daily candle wicks down to 0.95 (taking it).
    prices_ohlc = [
        (1.20, 1.21, 1.19, 1.20),
        (1.20, 1.21, 1.18, 1.19),
        (1.19, 1.20, 1.10, 1.15),
        (1.15, 1.16, 1.00, 1.10),  # swing low @ 1.00
        (1.10, 1.18, 1.09, 1.15),
        (1.15, 1.20, 1.14, 1.18),
        (1.18, 1.22, 1.17, 1.20),
        (1.20, 1.21, 1.19, 1.20),
        (1.20, 1.21, 0.95, 1.05),  # wicks to 0.95 -- takes the swing low
        (1.05, 1.10, 1.04, 1.08),
    ]
    daily = [
        _d(base + timedelta(days=i), o, h, l, c) for i, (o, h, l, c) in enumerate(prices_ohlc)
    ]

    mtf = MultiTimeframeData({Timeframe.D1: daily})
    detector = DrawDetector()

    draws = detector.detect(mtf, t0, Direction.BEAR)

    assert all(d.price != 1.00 for d in draws)


def test_draw_outside_lookback_excluded():
    t0 = datetime(2024, 1, 20, 0, 0, tzinfo=NY_TZ)
    config = ScannerConfig(draw_lookback_days=3)
    detector = DrawDetector(config)

    # Swing low far in the past (well outside a 3-day lookback).
    base = t0 - timedelta(days=30)
    prices = [1.20, 1.18, 1.10, 1.00, 1.08, 1.15, 1.20]
    daily = [
        _d(base + timedelta(days=i), p, p + 0.01, p - 0.01, p) for i, p in enumerate(prices)
    ]
    # Recent flat candles to establish current price near t0.
    for i in range(28):
        daily.append(_d(base + timedelta(days=7 + i), 1.20, 1.21, 1.19, 1.20))

    mtf = MultiTimeframeData({Timeframe.D1: daily})

    draws = detector.detect(mtf, t0, Direction.BEAR)

    assert all(d.price != 1.00 for d in draws)


def test_lookahead_safe_draw_not_taken_by_future_bars():
    # A draw at 1.00 that only gets swept by a bar AFTER t -- must still be
    # reported as untaken when evaluated at t.
    t0 = datetime(2024, 1, 10, 0, 0, tzinfo=NY_TZ)
    base = t0 - timedelta(days=10)
    prices_ohlc = [
        (1.20, 1.21, 1.19, 1.20),
        (1.20, 1.21, 1.18, 1.19),
        (1.19, 1.20, 1.10, 1.15),
        (1.15, 1.16, 1.00, 1.10),  # swing low @ 1.00
        (1.10, 1.18, 1.09, 1.15),
        (1.15, 1.20, 1.14, 1.18),
        (1.18, 1.22, 1.17, 1.20),
        (1.20, 1.21, 1.19, 1.20),  # last candle before t0 -- does NOT take 1.00
        (1.20, 1.21, 1.19, 1.20),
    ]
    daily = [
        _d(base + timedelta(days=i), o, h, l, c) for i, (o, h, l, c) in enumerate(prices_ohlc)
    ]
    # A future bar (after t0) that WOULD take the draw -- must be ignored.
    daily.append(_d(t0 + timedelta(days=1), 1.20, 1.21, 0.50, 0.60))

    mtf = MultiTimeframeData({Timeframe.D1: daily})
    detector = DrawDetector()

    draws = detector.detect(mtf, t0, Direction.BEAR)

    assert any(d.price == 1.00 and not d.taken for d in draws)
