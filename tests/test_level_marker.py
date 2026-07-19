"""Tests for Module 13 -- LevelMarker.

Locks in resolved domain decision 8: 4H gap tip first, 1H fallback, with
an invalidation inversion outranking both.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

from scanner.config import ScannerConfig
from scanner.level_marker import LevelMarker
from scanner.models import Candle, DailyBias, Direction, LevelKind
from scanner.timeframes import MultiTimeframeData, NY_TZ, Timeframe


def _bias(direction=Direction.BEAR, input_d=False):
    return DailyBias(
        date=date(2024, 1, 3),
        direction=direction,
        input_a_daily_directional=True,
        input_b_htf_gap_persists=True,
        input_c_draw_exists=True,
        input_d_invalidation_flip=input_d,
        bias_score=4 if not input_d else 4,
        reason="test",
    )


def test_4h_tip_chosen_over_1h_when_both_exist():
    t0 = datetime(2024, 1, 3, 0, 0, tzinfo=NY_TZ)

    # Current price via a closed M5 candle, well below both gaps.
    m5 = [Candle(timestamp=t0 - timedelta(minutes=5), open=1.00, high=1.01, low=0.99, close=1.00)]

    # Unfilled bearish 4H FVG above price: low[0]=1.20 > high[2]=1.15 -> tip=1.15.
    h4 = [
        Candle(timestamp=t0 - timedelta(hours=12), open=1.22, high=1.23, low=1.20, close=1.21),
        Candle(timestamp=t0 - timedelta(hours=8), open=1.21, high=1.22, low=1.05, close=1.10),
        Candle(timestamp=t0 - timedelta(hours=4), open=1.10, high=1.15, low=1.02, close=1.05),
    ]
    # Unfilled bearish 1H FVG above price too, NEARER (tip=1.10) -- 4H must still win.
    h1 = [
        Candle(timestamp=t0 - timedelta(hours=3), open=1.12, high=1.13, low=1.10, close=1.11),
        Candle(timestamp=t0 - timedelta(hours=2), open=1.11, high=1.12, low=1.02, close=1.05),
        Candle(timestamp=t0 - timedelta(hours=1), open=1.05, high=1.08, low=1.00, close=1.03),
    ]

    mtf = MultiTimeframeData({Timeframe.M5: m5, Timeframe.H4: h4, Timeframe.H1: h1})
    marker = LevelMarker()

    level = marker.mark(mtf, t0, _bias())

    assert level is not None
    assert level.tf == "4H"
    assert level.kind == LevelKind.FVG_TIP
    assert level.price == 1.15


def test_1h_used_when_no_4h_gap():
    t0 = datetime(2024, 1, 3, 0, 0, tzinfo=NY_TZ)
    m5 = [Candle(timestamp=t0 - timedelta(minutes=5), open=1.00, high=1.01, low=0.99, close=1.00)]

    # No gap on H4 (heavily overlapping candles).
    h4 = [
        Candle(timestamp=t0 - timedelta(hours=12), open=1.10, high=1.12, low=1.08, close=1.10),
        Candle(timestamp=t0 - timedelta(hours=8), open=1.10, high=1.12, low=1.08, close=1.11),
        Candle(timestamp=t0 - timedelta(hours=4), open=1.11, high=1.13, low=1.09, close=1.10),
    ]
    # Unfilled bearish 1H FVG above price: low[0]=1.10 > high[2]=1.08 -> tip=1.08.
    h1 = [
        Candle(timestamp=t0 - timedelta(hours=3), open=1.09, high=1.10, low=1.08, close=1.085),
        Candle(timestamp=t0 - timedelta(hours=2), open=1.085, high=1.09, low=1.03, close=1.05),
        Candle(timestamp=t0 - timedelta(hours=1), open=1.05, high=1.06, low=1.02, close=1.04),
    ]

    mtf = MultiTimeframeData({Timeframe.M5: m5, Timeframe.H4: h4, Timeframe.H1: h1})
    marker = LevelMarker()

    level = marker.mark(mtf, t0, _bias())

    assert level is not None
    assert level.tf == "1H"


def test_inversion_outranks_both_when_input_d_fired():
    t0 = datetime(2024, 1, 3, 0, 0, tzinfo=NY_TZ)
    m5 = [Candle(timestamp=t0 - timedelta(minutes=5), open=1.10, high=1.101, low=1.099, close=1.10)]

    # A bullish gap that gets invalidated (closed through) -> inverts to bearish.
    h4 = [
        Candle(timestamp=t0 - timedelta(hours=40), open=1.00, high=1.02, low=0.99, close=1.01),
        Candle(timestamp=t0 - timedelta(hours=36), open=1.01, high=1.10, low=1.00, close=1.08),
        Candle(timestamp=t0 - timedelta(hours=32), open=1.08, high=1.12, low=1.05, close=1.10),  # bull FVG (1.02,1.05)
        Candle(timestamp=t0 - timedelta(hours=28), open=1.10, high=1.11, low=0.90, close=0.95),  # closes through 1.02 -> inverted
    ]
    # A separate fresh bearish FVG on 1H too (tip=0.98) -- inversion must still win.
    h1 = [
        Candle(timestamp=t0 - timedelta(hours=3), open=1.02, high=1.03, low=1.00, close=1.01),
        Candle(timestamp=t0 - timedelta(hours=2), open=1.01, high=1.015, low=0.90, close=0.95),
        Candle(timestamp=t0 - timedelta(hours=1), open=0.95, high=0.98, low=0.85, close=0.90),
    ]

    mtf = MultiTimeframeData({Timeframe.M5: m5, Timeframe.H4: h4, Timeframe.H1: h1})
    marker = LevelMarker()

    level = marker.mark(mtf, t0, _bias(input_d=True))

    assert level is not None
    assert level.kind == LevelKind.INVERSION


def test_none_when_bias_has_no_direction():
    t0 = datetime(2024, 1, 3, 0, 0, tzinfo=NY_TZ)
    mtf = MultiTimeframeData({})
    marker = LevelMarker()

    level = marker.mark(mtf, t0, _bias(direction=None))

    assert level is None
