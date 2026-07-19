"""Tests for scanner/timeframes.py -- the anti-lookahead gate and resampling."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from scanner.models import Candle
from scanner.timeframes import MultiTimeframeData, NY_TZ, Timeframe, resample


def _candle(ts, o=1.0, h=1.01, l=0.99, c=1.005, v=0.0):
    return Candle(timestamp=ts, open=o, high=h, low=l, close=c, volume=v)


def test_as_of_excludes_bar_not_yet_closed():
    # A 15m bar starting at 09:00 closes at 09:15.
    start = datetime(2024, 1, 2, 9, 0, tzinfo=NY_TZ)
    candles = [_candle(start)]
    mtf = MultiTimeframeData({Timeframe.M15: candles})

    t = start + timedelta(minutes=15) - timedelta(seconds=1)
    assert mtf.as_of(Timeframe.M15, t) == []


def test_as_of_includes_bar_closing_exactly_at_t():
    start = datetime(2024, 1, 2, 9, 0, tzinfo=NY_TZ)
    candles = [_candle(start)]
    mtf = MultiTimeframeData({Timeframe.M15: candles})

    t = start + timedelta(minutes=15)
    result = mtf.as_of(Timeframe.M15, t)

    assert len(result) == 1
    assert result[0].timestamp == start


def test_naive_timestamp_rejected_at_construction():
    naive = datetime(2024, 1, 2, 9, 0)
    with pytest.raises(ValueError):
        MultiTimeframeData({Timeframe.M15: [_candle(naive)]})


def test_naive_timestamp_rejected_in_as_of():
    start = datetime(2024, 1, 2, 9, 0, tzinfo=NY_TZ)
    mtf = MultiTimeframeData({Timeframe.M15: [_candle(start)]})

    with pytest.raises(ValueError):
        mtf.as_of(Timeframe.M15, datetime(2024, 1, 2, 9, 30))


def test_out_of_order_series_rejected():
    t0 = datetime(2024, 1, 2, 9, 0, tzinfo=NY_TZ)
    t1 = datetime(2024, 1, 2, 8, 0, tzinfo=NY_TZ)
    with pytest.raises(ValueError):
        MultiTimeframeData({Timeframe.M15: [_candle(t0), _candle(t1)]})


def test_duplicate_timestamp_rejected():
    t0 = datetime(2024, 1, 2, 9, 0, tzinfo=NY_TZ)
    with pytest.raises(ValueError):
        MultiTimeframeData({Timeframe.M15: [_candle(t0), _candle(t0)]})


def test_resample_1m_to_5m_aggregates_ohlcv():
    base = datetime(2024, 1, 2, 9, 0, tzinfo=NY_TZ)
    candles = [
        _candle(base + timedelta(minutes=0), o=1.00, h=1.02, l=0.99, c=1.01, v=10),
        _candle(base + timedelta(minutes=1), o=1.01, h=1.03, l=1.00, c=1.02, v=10),
        _candle(base + timedelta(minutes=2), o=1.02, h=1.05, l=1.01, c=1.03, v=10),
        _candle(base + timedelta(minutes=3), o=1.03, h=1.04, l=0.98, c=1.00, v=10),
        _candle(base + timedelta(minutes=4), o=1.00, h=1.02, l=0.97, c=1.01, v=10),
        # Next bucket, complete, so the first bucket counts as closed.
        _candle(base + timedelta(minutes=5), o=1.01, h=1.02, l=1.00, c=1.015, v=10),
    ]

    result = resample(candles, Timeframe.M5, source=Timeframe.M1)

    assert len(result) == 1
    bar = result[0]
    assert bar.timestamp == base
    assert bar.open == 1.00
    assert bar.high == 1.05
    assert bar.low == 0.97
    assert bar.close == 1.01  # close of the last candle in the bucket (minute 4)
    assert bar.volume == 50


def test_resample_drops_incomplete_trailing_bucket():
    base = datetime(2024, 1, 2, 9, 0, tzinfo=NY_TZ)
    candles = [
        _candle(base + timedelta(minutes=0)),
        _candle(base + timedelta(minutes=1)),
        # Only 2 of 5 minutes present in the last bucket -- must be dropped.
    ]

    result = resample(candles, Timeframe.M5, source=Timeframe.M1)

    assert result == []


def test_resample_rejects_coarser_source_than_target():
    base = datetime(2024, 1, 2, 9, 0, tzinfo=NY_TZ)
    candles = [_candle(base)]

    with pytest.raises(ValueError):
        resample(candles, Timeframe.M1, source=Timeframe.H1)


def test_session_of_boundaries():
    ny_start = datetime(2024, 1, 2, 8, 0, tzinfo=NY_TZ)
    london_edge = datetime(2024, 1, 2, 7, 59, tzinfo=NY_TZ)
    asia_edge = datetime(2024, 1, 2, 18, 0, tzinfo=NY_TZ)

    assert MultiTimeframeData.session_of(ny_start) == "ny"
    assert MultiTimeframeData.session_of(london_edge) == "london"
    assert MultiTimeframeData.session_of(asia_edge) == "asia"


def test_session_of_requires_aware_timestamp():
    with pytest.raises(ValueError):
        MultiTimeframeData.session_of(datetime(2024, 1, 2, 8, 0))


def test_dst_transition_date_resolves_without_error():
    # US DST spring-forward 2024-03-10.
    before = datetime(2024, 3, 10, 1, 30, tzinfo=NY_TZ)
    after = datetime(2024, 3, 10, 3, 30, tzinfo=NY_TZ)
    mtf = MultiTimeframeData({Timeframe.H1: [_candle(before), _candle(after)]})

    result = mtf.as_of(Timeframe.H1, after + timedelta(hours=1))

    assert len(result) == 2


def test_day_slice_filters_by_ny_calendar_date():
    day1 = datetime(2024, 1, 2, 23, 0, tzinfo=NY_TZ)
    day2 = datetime(2024, 1, 3, 1, 0, tzinfo=NY_TZ)
    mtf = MultiTimeframeData({Timeframe.H1: [_candle(day1), _candle(day2)]})

    from datetime import date

    result = mtf.day_slice(Timeframe.H1, date(2024, 1, 2))

    assert len(result) == 1
    assert result[0].timestamp == day1
