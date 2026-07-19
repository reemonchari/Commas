"""Tests for Module 1 -- CandleAnalyzer."""

from __future__ import annotations

import pytest

from scanner.candle_analyzer import CandleAnalyzer
from tests.conftest import make_candle


def test_valid_bullish_candle_metrics():
    analyzer = CandleAnalyzer()
    candle = make_candle(o=1.2000, h=1.2080, l=1.1980, c=1.2060)

    metrics = analyzer.analyze(candle)

    assert metrics.bullish is True
    assert metrics.bearish is False
    assert metrics.doji is False
    assert metrics.body == pytest.approx(0.0060)
    assert metrics.upper_wick == pytest.approx(0.0020)
    assert metrics.lower_wick == pytest.approx(0.0020)
    assert metrics.range == pytest.approx(0.0100)
    assert metrics.midpoint == pytest.approx((1.2080 + 1.1980) / 2)
    assert metrics.body_ratio == pytest.approx(0.6)
    assert metrics.is_directional is True


def test_valid_bearish_candle_metrics():
    analyzer = CandleAnalyzer()
    candle = make_candle(o=1.2060, h=1.2080, l=1.1980, c=1.2000)

    metrics = analyzer.analyze(candle)

    assert metrics.bearish is True
    assert metrics.bullish is False


def test_doji_candle():
    analyzer = CandleAnalyzer()
    candle = make_candle(o=1.2000, h=1.2050, l=1.1950, c=1.2000)

    metrics = analyzer.analyze(candle)

    assert metrics.doji is True
    assert metrics.bullish is False
    assert metrics.bearish is False


@pytest.mark.parametrize(
    "o,h,l,c",
    [
        (1.2000, 1.2010, 1.1980, 1.2060),  # high below body top
        (1.2060, 1.2080, 1.2050, 1.2000),  # low above body bottom
        (1.2000, 1.1990, 1.2050, 1.2010),  # high below low
    ],
)
def test_impossible_candles_raise(o, h, l, c):
    analyzer = CandleAnalyzer()
    candle = make_candle(o=o, h=h, l=l, c=c)

    with pytest.raises(ValueError):
        analyzer.analyze(candle)


def test_zero_range_candle_percentages_are_zero_no_crash():
    analyzer = CandleAnalyzer()
    candle = make_candle(o=1.2000, h=1.2000, l=1.2000, c=1.2000)

    metrics = analyzer.analyze(candle)

    assert metrics.range == 0
    assert metrics.body_pct == 0
    assert metrics.upper_wick_pct == 0
    assert metrics.lower_wick_pct == 0
    assert metrics.body_ratio == 0
    assert metrics.is_directional is False
