"""Tests for Module 11 -- DailyBiasEngine.

Locks in resolved domain decision 1: bias is a strict AND of all four
inputs, but every input is always recorded individually.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

import pytest

from scanner.config import ScannerConfig
from scanner.daily_bias import DailyBiasEngine
from scanner.models import Candle, Direction, Draw, DrawKind
from scanner.timeframes import MultiTimeframeData, NY_TZ, Timeframe


def _daily_candle(day: date, o, h, l, c):
    ts = datetime(day.year, day.month, day.day, 0, 0, tzinfo=NY_TZ)
    return Candle(timestamp=ts, open=o, high=h, low=l, close=c)


def _h4_bearish_gap_series(start: datetime):
    """3 H4 candles confirming an unfilled bearish gap, ending before `start`."""

    return [
        Candle(timestamp=start - timedelta(hours=12), open=1.20, high=1.205, low=1.195, close=1.19),
        Candle(timestamp=start - timedelta(hours=8), open=1.19, high=1.191, low=1.05, close=1.06),
        Candle(timestamp=start - timedelta(hours=4), open=1.06, high=1.10, low=1.07, close=1.08),
    ]


def test_all_four_inputs_fire_gives_directional_bias():
    day = date(2024, 1, 3)
    t0 = datetime(2024, 1, 3, 0, 0, tzinfo=NY_TZ)

    # Yesterday's daily candle: strongly bearish, body-dominant.
    daily = [
        _daily_candle(date(2024, 1, 1), 1.30, 1.31, 1.28, 1.29),
        _daily_candle(date(2024, 1, 2), 1.29, 1.295, 1.19, 1.20),  # bearish, body-dominant
    ]
    h4 = _h4_bearish_gap_series(t0)

    draws = [Draw(price=1.10, kind=DrawKind.LIQUIDITY, tf="1D", timestamp=t0, taken=False)]

    mtf = MultiTimeframeData({Timeframe.D1: daily, Timeframe.H4: h4})
    engine = DailyBiasEngine()

    bias = engine.compute(mtf, day, draws)

    assert bias.input_a_daily_directional is True
    assert bias.input_b_htf_gap_persists is True
    assert bias.input_c_draw_exists is True
    # Input D requires a prior invalidation -- not present here.
    assert bias.direction is None
    assert bias.bias_score == 3


def test_input_a_withheld_gives_no_direction_others_false():
    day = date(2024, 1, 3)
    # Yesterday's daily candle is a doji / rejection (not directional).
    daily = [
        _daily_candle(date(2024, 1, 1), 1.30, 1.31, 1.28, 1.29),
        _daily_candle(date(2024, 1, 2), 1.20, 1.31, 1.10, 1.205),  # huge wicks, tiny body
    ]
    mtf = MultiTimeframeData({Timeframe.D1: daily})
    engine = DailyBiasEngine()

    bias = engine.compute(mtf, day, [])

    assert bias.input_a_daily_directional is False
    assert bias.input_b_htf_gap_persists is False
    assert bias.input_c_draw_exists is False
    assert bias.input_d_invalidation_flip is False
    assert bias.direction is None
    assert bias.bias_score == 0


def test_input_b_withheld_when_no_htf_gap():
    day = date(2024, 1, 3)
    t0 = datetime(2024, 1, 3, 0, 0, tzinfo=NY_TZ)
    daily = [
        _daily_candle(date(2024, 1, 1), 1.30, 1.31, 1.28, 1.29),
        _daily_candle(date(2024, 1, 2), 1.29, 1.295, 1.19, 1.20),
    ]
    # H4 series with no gaps at all (heavily overlapping candles).
    h4 = [
        Candle(timestamp=t0 - timedelta(hours=12), open=1.20, high=1.22, low=1.18, close=1.19),
        Candle(timestamp=t0 - timedelta(hours=8), open=1.19, high=1.21, low=1.17, close=1.18),
        Candle(timestamp=t0 - timedelta(hours=4), open=1.18, high=1.20, low=1.16, close=1.19),
    ]
    draws = [Draw(price=1.10, kind=DrawKind.LIQUIDITY, tf="1D", timestamp=t0, taken=False)]
    mtf = MultiTimeframeData({Timeframe.D1: daily, Timeframe.H4: h4})
    engine = DailyBiasEngine()

    bias = engine.compute(mtf, day, draws)

    assert bias.input_a_daily_directional is True
    assert bias.input_b_htf_gap_persists is False
    assert bias.input_c_draw_exists is True
    assert bias.direction is None
    assert bias.bias_score == 2


def test_input_c_withheld_when_no_untaken_draw():
    day = date(2024, 1, 3)
    t0 = datetime(2024, 1, 3, 0, 0, tzinfo=NY_TZ)
    daily = [
        _daily_candle(date(2024, 1, 1), 1.30, 1.31, 1.28, 1.29),
        _daily_candle(date(2024, 1, 2), 1.29, 1.295, 1.19, 1.20),
    ]
    h4 = _h4_bearish_gap_series(t0)
    draws = [Draw(price=1.10, kind=DrawKind.LIQUIDITY, tf="1D", timestamp=t0, taken=True)]

    mtf = MultiTimeframeData({Timeframe.D1: daily, Timeframe.H4: h4})
    engine = DailyBiasEngine()

    bias = engine.compute(mtf, day, draws)

    assert bias.input_a_daily_directional is True
    assert bias.input_b_htf_gap_persists is True
    assert bias.input_c_draw_exists is False
    assert bias.direction is None
    assert bias.bias_score == 2


def test_all_four_inputs_fire_direction_confirmed():
    day = date(2024, 1, 3)
    t0 = datetime(2024, 1, 3, 0, 0, tzinfo=NY_TZ)

    daily = [
        _daily_candle(date(2024, 1, 1), 1.30, 1.31, 1.28, 1.29),
        _daily_candle(date(2024, 1, 2), 1.29, 1.295, 1.19, 1.20),  # bearish, body-dominant
    ]

    # H4 series: a bullish FVG that gets invalidated+inverted (Input D fires
    # bearish), followed by fresh unfilled bearish FVGs (Input B fires).
    h4 = [
        Candle(timestamp=t0 - timedelta(hours=40), open=1.00, high=1.02, low=0.99, close=1.01),
        Candle(timestamp=t0 - timedelta(hours=36), open=1.01, high=1.10, low=1.00, close=1.08),
        Candle(timestamp=t0 - timedelta(hours=32), open=1.08, high=1.12, low=1.05, close=1.10),
        Candle(timestamp=t0 - timedelta(hours=28), open=1.10, high=1.11, low=0.90, close=0.95),
        Candle(timestamp=t0 - timedelta(hours=24), open=0.95, high=0.96, low=0.80, close=0.85),
        Candle(timestamp=t0 - timedelta(hours=20), open=0.85, high=0.86, low=0.70, close=0.75),
        Candle(timestamp=t0 - timedelta(hours=16), open=0.75, high=0.751, low=0.60, close=0.62),
        Candle(timestamp=t0 - timedelta(hours=12), open=0.62, high=0.621, low=0.50, close=0.52),
        Candle(timestamp=t0 - timedelta(hours=8), open=0.52, high=0.521, low=0.40, close=0.42),
        Candle(timestamp=t0 - timedelta(hours=4), open=0.42, high=0.421, low=0.30, close=0.32),
    ]

    draws = [Draw(price=0.10, kind=DrawKind.LIQUIDITY, tf="1D", timestamp=t0, taken=False)]

    mtf = MultiTimeframeData({Timeframe.D1: daily, Timeframe.H4: h4})
    engine = DailyBiasEngine()

    bias = engine.compute(mtf, day, draws)

    assert bias.input_a_daily_directional is True
    assert bias.input_b_htf_gap_persists is True
    assert bias.input_c_draw_exists is True
    assert bias.input_d_invalidation_flip is True
    assert bias.bias_score == 4
    assert bias.direction == Direction.BEAR


def test_no_closed_daily_candle_is_insufficient_data():
    day = date(2024, 1, 3)
    mtf = MultiTimeframeData({Timeframe.D1: []})
    engine = DailyBiasEngine()

    bias = engine.compute(mtf, day, [])

    assert bias.direction is None
    assert bias.bias_score == 0
    assert "insufficient" in bias.reason.lower()
