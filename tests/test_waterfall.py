"""Tests for the WaterfallScanner orchestrator, using the same 3-day
scenario as demo_waterfall.py: day 1 sets an untaken low, day 2 is a
bearish body-dominant day that invalidates an earlier bullish gap (Input D)
and leaves a fresh bearish gap (Input B), and day 3 sweeps the resulting
inversion level, confirms, displaces, and fills a winning short.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from scanner.models import Candle, Direction
from scanner.timeframes import MultiTimeframeData, NY_TZ, Timeframe
from scanner.waterfall import WaterfallScanner

DAY1 = datetime(2024, 1, 1, 0, 0, tzinfo=NY_TZ)
DAY2 = datetime(2024, 1, 2, 0, 0, tzinfo=NY_TZ)
DAY3 = datetime(2024, 1, 3, 0, 0, tzinfo=NY_TZ)

DAY1_LOW = 1.2000
LEVEL_PRICE = 1.2300


def _c(ts, o, h, l, c):
    return Candle(timestamp=ts, open=o, high=h, low=l, close=c)


def _build_mtf():
    d1 = [
        _c(DAY1 - timedelta(days=4), 1.2400, 1.2450, 1.2380, 1.2420),
        _c(DAY1 - timedelta(days=3), 1.2420, 1.2460, 1.2400, 1.2430),
        _c(DAY1 - timedelta(days=2), 1.2430, 1.2470, 1.2380, 1.2250),
        _c(DAY1 - timedelta(days=1), 1.2250, 1.2270, 1.2200, 1.2210),
        _c(DAY1, 1.2210, 1.2220, DAY1_LOW, 1.2180),
        _c(DAY2, 1.2180, 1.2190, 1.2050, 1.2060),
        _c(DAY3, 1.2060, 1.2070, 1.1900, 1.1950),
    ]

    h4 = []
    t = DAY1 - timedelta(hours=16)
    h4.append(_c(t, 1.2200, 1.2205, 1.2195, 1.2200))
    t += timedelta(hours=4)
    h4.append(_c(t, 1.2200, 1.2280, 1.2195, 1.2270))
    t += timedelta(hours=4)
    h4.append(_c(t, 1.2300, 1.2320, 1.2300, 1.2310))  # bullish FVG, tip=1.2300
    t += timedelta(hours=4)
    while t < DAY2 + timedelta(hours=8):
        h4.append(_c(t, 1.2260, 1.2280, 1.2240, 1.2260))
        t += timedelta(hours=4)
    h4.append(_c(t, 1.2260, 1.2262, 1.2050, 1.2060))  # invalidates + inverts
    t += timedelta(hours=4)
    h4.append(_c(t, 1.2060, 1.2065, 1.2050, 1.2055))
    t += timedelta(hours=4)
    h4.append(_c(t, 1.2055, 1.2056, 1.1950, 1.1955))
    t += timedelta(hours=4)
    h4.append(_c(t, 1.1955, 1.2010, 1.1900, 1.1910))  # fresh bearish FVG, unfilled
    t += timedelta(hours=4)
    while t < DAY3:
        h4.append(_c(t, 1.1910, 1.1915, 1.1905, 1.1910))
        t += timedelta(hours=4)

    m15 = []
    t = DAY3
    while t < datetime(2024, 1, 3, 3, 30, tzinfo=NY_TZ):
        m15.append(_c(t, 1.2260, 1.2265, 1.2255, 1.2260))
        t += timedelta(minutes=15)
    m15.append(_c(t, 1.2260, LEVEL_PRICE + 0.0015, 1.2255, 1.2270))
    t += timedelta(minutes=15)
    m15.append(_c(t, 1.2270, 1.2272, 1.2210, 1.2220))
    t += timedelta(minutes=15)
    while t < datetime(2024, 1, 3, 16, 0, tzinfo=NY_TZ):
        m15.append(_c(t, 1.2220, 1.2230, 1.2210, 1.2220))
        t += timedelta(minutes=15)

    m5 = []
    t = DAY3
    while t < datetime(2024, 1, 3, 9, 0, tzinfo=NY_TZ):
        m5.append(_c(t, 1.2220, 1.2230, 1.2210, 1.2220))
        t += timedelta(minutes=5)
    m5.append(_c(t, 1.2220, 1.2222, 1.2215, 1.2218))
    t += timedelta(minutes=5)
    m5.append(_c(t, 1.2218, 1.2219, 1.2160, 1.2165))
    t += timedelta(minutes=5)
    m5.append(_c(t, 1.2165, 1.2210, 1.2140, 1.2150))
    t += timedelta(minutes=5)
    m5.append(_c(t, 1.2150, 1.2215, 1.2145, 1.2190))
    t += timedelta(minutes=5)
    price = 1.2190
    while t < datetime(2024, 1, 3, 16, 0, tzinfo=NY_TZ):
        o = price
        c = price - 0.0080
        m5.append(_c(t, o, o + 0.0005, c - 0.0005, c))
        price = c
        t += timedelta(minutes=5)
        if price < 1.10:
            break

    return MultiTimeframeData({Timeframe.D1: d1, Timeframe.H4: h4, Timeframe.M15: m15, Timeframe.M5: m5})


def test_scan_returns_exactly_one_setup():
    mtf = _build_mtf()
    scanner = WaterfallScanner()

    records = scanner.scan(mtf)

    assert len(records) == 1


def test_setup_has_all_four_bias_inputs_fired():
    mtf = _build_mtf()
    records = WaterfallScanner().scan(mtf)

    record = records[0]
    assert record.bias_score == 4
    assert record.bias_input_a_daily_directional is True
    assert record.bias_input_b_htf_gap_persists is True
    assert record.bias_input_c_draw_exists is True
    assert record.bias_input_d_invalidation_flip is True


def test_setup_swept_in_london_entered_in_ny_window():
    mtf = _build_mtf()
    records = WaterfallScanner().scan(mtf)

    record = records[0]
    assert record.sweep_session == "london"
    assert 8 <= record.entry_hour <= 12


def test_setup_wins_with_rr_at_least_three():
    mtf = _build_mtf()
    records = WaterfallScanner().scan(mtf)

    record = records[0]
    assert record.win is True
    assert record.rr_available >= 3.0


def test_days_1_and_2_produce_no_setup():
    mtf = _build_mtf()
    records = WaterfallScanner().scan(mtf)

    dates = [r.date for r in records]
    assert DAY1.date() not in dates
    assert DAY2.date() not in dates
