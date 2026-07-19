"""Demo: runs the Phase 2 multi-timeframe waterfall over a hand-crafted
3-day synthetic scenario matching the domain expert's narrative exactly.

Day 1 (Jan 1): establishes a daily low that stays untaken -- the draw.
Day 2 (Jan 2): a bearish, body-dominant daily candle. Its decline both
    invalidates an earlier bullish 4H gap (inverting it into a bearish
    level -- Input D) and leaves a fresh, unfilled bearish 4H gap of its
    own (Input B). Day 2 approaches day 1's low without reaching it.
Day 3 (Jan 3): the setup day. Price sweeps the inverted 4H level during the
    London session, the 15m shows a body-dominant bearish rejection, a 5m
    displacement leaves a bearish FVG, price retraces to touch that FVG's
    tip at 09:15 NY (inside the entry window), then sells off through the
    untaken draws below.

Stdlib only -- no third-party dependencies (beyond the zoneinfo backport
scanner/timeframes.py already declares for Python 3.8).
"""

from __future__ import annotations

from datetime import datetime, timedelta

from scanner.models import Candle, Direction
from scanner.timeframes import MultiTimeframeData, NY_TZ, Timeframe
from scanner.daily_bias import DailyBiasEngine
from scanner.draw_detector import DrawDetector
from scanner.level_marker import LevelMarker
from scanner.setups_writer import SetupsWriter
from scanner.waterfall import WaterfallScanner

DAY1 = datetime(2024, 1, 1, 0, 0, tzinfo=NY_TZ)
DAY2 = datetime(2024, 1, 2, 0, 0, tzinfo=NY_TZ)
DAY3 = datetime(2024, 1, 3, 0, 0, tzinfo=NY_TZ)

DAY1_LOW = 1.2000
LEVEL_PRICE = 1.2300  # the level day 3 sweeps (an inverted 4H gap's tip)


def _c(ts, o, h, l, c):
    return Candle(timestamp=ts, open=o, high=h, low=l, close=c)


def build_daily_series():
    """D1 candles: lead-in history, day 1 (sets the low), day 2 (bearish,
    body-dominant, approaches but doesn't reach day 1's low), day 3."""

    return [
        _c(DAY1 - timedelta(days=4), 1.2400, 1.2450, 1.2380, 1.2420),
        _c(DAY1 - timedelta(days=3), 1.2420, 1.2460, 1.2400, 1.2430),
        _c(DAY1 - timedelta(days=2), 1.2430, 1.2470, 1.2380, 1.2250),
        _c(DAY1 - timedelta(days=1), 1.2250, 1.2270, 1.2200, 1.2210),
        _c(DAY1, 1.2210, 1.2220, DAY1_LOW, 1.2180),
        _c(DAY2, 1.2180, 1.2190, 1.2050, 1.2060),
        _c(DAY3, 1.2060, 1.2070, 1.1900, 1.1950),
    ]


def build_h4_series():
    """H4 candles: a bullish gap forms before day 1 (tip = LEVEL_PRICE),
    stays unfilled through day 1, then day 2's decline closes below its
    bottom -- invalidating and inverting it (Input D) -- and leaves its own
    fresh, unfilled bearish gap further down (Input B).
    """

    h4 = []
    t = DAY1 - timedelta(hours=16)

    h4.append(_c(t, 1.2200, 1.2205, 1.2195, 1.2200))  # candle i-2: high=1.2205
    t += timedelta(hours=4)
    h4.append(_c(t, 1.2200, 1.2280, 1.2195, 1.2270))  # displacement up
    t += timedelta(hours=4)
    h4.append(_c(t, 1.2300, 1.2320, 1.2300, 1.2310))  # candle i: low=1.2300 > high[i-2] -> bullish FVG, tip=1.2300
    t += timedelta(hours=4)

    while t < DAY2 + timedelta(hours=8):
        h4.append(_c(t, 1.2260, 1.2280, 1.2240, 1.2260))  # flat/overlapping, stays above the gap's bottom
        t += timedelta(hours=4)

    h4.append(_c(t, 1.2260, 1.2262, 1.2050, 1.2060))  # closes below 1.2205 -> invalidates + inverts the gap
    t += timedelta(hours=4)
    h4.append(_c(t, 1.2060, 1.2065, 1.2050, 1.2055))  # candle i-2 of a fresh gap: high=1.2065
    t += timedelta(hours=4)
    h4.append(_c(t, 1.2055, 1.2056, 1.1950, 1.1955))  # displacement down
    t += timedelta(hours=4)
    h4.append(_c(t, 1.1955, 1.2010, 1.1900, 1.1910))  # high=1.2010 < 1.2065 -> fresh bearish FVG, unfilled into day 3
    t += timedelta(hours=4)

    while t < DAY3:
        h4.append(_c(t, 1.1910, 1.1915, 1.1905, 1.1910))
        t += timedelta(hours=4)

    return h4


def build_m15_series():
    """M15 candles for day 3: quiet until the London sweep of LEVEL_PRICE,
    then a body-dominant bearish confirmation, then quiet filler."""

    m15 = []
    t = DAY3
    while t < datetime(2024, 1, 3, 3, 30, tzinfo=NY_TZ):
        m15.append(_c(t, 1.2260, 1.2265, 1.2255, 1.2260))
        t += timedelta(minutes=15)

    m15.append(_c(t, 1.2260, LEVEL_PRICE + 0.0015, 1.2255, 1.2270))  # sweep: wicks above, closes back below
    t += timedelta(minutes=15)
    m15.append(_c(t, 1.2270, 1.2272, 1.2210, 1.2220))  # body-dominant bearish confirmation
    t += timedelta(minutes=15)

    while t < datetime(2024, 1, 3, 16, 0, tzinfo=NY_TZ):
        m15.append(_c(t, 1.2220, 1.2230, 1.2210, 1.2220))
        t += timedelta(minutes=15)

    return m15


def build_m5_series():
    """M5 candles for day 3: quiet until 09:00, a 3-candle displacement leg
    leaving a bearish FVG, a retrace touch at 09:15 (inside the entry
    window), then a sell-off through the untaken draws."""

    m5 = []
    t = DAY3
    while t < datetime(2024, 1, 3, 9, 0, tzinfo=NY_TZ):
        m5.append(_c(t, 1.2220, 1.2230, 1.2210, 1.2220))
        t += timedelta(minutes=5)

    m5.append(_c(t, 1.2220, 1.2222, 1.2215, 1.2218))  # candle i-2: low=1.2215
    t += timedelta(minutes=5)
    m5.append(_c(t, 1.2218, 1.2219, 1.2160, 1.2165))  # displacement candle
    t += timedelta(minutes=5)
    m5.append(_c(t, 1.2165, 1.2210, 1.2140, 1.2150))  # confirms bearish FVG, tip=1.2210
    t += timedelta(minutes=5)

    m5.append(_c(t, 1.2150, 1.2215, 1.2145, 1.2190))  # retrace touches entry (1.2210) at 09:15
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

    return m5


def print_day_diagnostics(mtf: MultiTimeframeData, day) -> None:
    """Prints the bias/draw/level outcome for one calendar date, so days
    1-2 (which produce no trade) show WHY, not just silence."""

    bias_engine = DailyBiasEngine()
    draw_detector = DrawDetector()
    level_marker = LevelMarker()

    daily_open = datetime(day.year, day.month, day.day, 0, 0, tzinfo=NY_TZ)
    candidate_direction = bias_engine.candidate_direction(mtf, day)

    print(f"\n=== {day} ===")
    if candidate_direction is None:
        print("  Input A did not fire (no directional daily close yet) -> no trading today")
        return

    draws = draw_detector.detect(mtf, daily_open, candidate_direction)
    bias = bias_engine.compute(mtf, day, draws)
    print(f"  bias: direction={bias.direction}, score={bias.bias_score}/4")
    print(f"    A(daily directional)={bias.input_a_daily_directional}")
    print(f"    B(htf gap persists)={bias.input_b_htf_gap_persists}")
    print(f"    C(draw exists)={bias.input_c_draw_exists}")
    print(f"    D(invalidation flip)={bias.input_d_invalidation_flip}")
    print(f"    reason: {bias.reason}")

    if bias.direction is None:
        print("  -> bias not confirmed (strict AND), no trading today")
        return

    print(f"  draws found: {len(draws)}")
    for d in draws:
        print(f"    {d.kind.value} @ {d.price:.4f} ({d.tf}), taken={d.taken}")

    level = level_marker.mark(mtf, daily_open, bias)
    if level is None:
        print("  -> no level found, no trading today")
        return
    print(f"  level: {level.kind.value} @ {level.price:.4f} ({level.tf})")


def main() -> None:
    mtf = MultiTimeframeData(
        {
            Timeframe.D1: build_daily_series(),
            Timeframe.H4: build_h4_series(),
            Timeframe.M15: build_m15_series(),
            Timeframe.M5: build_m5_series(),
        }
    )

    for day in (DAY1.date(), DAY2.date(), DAY3.date()):
        print_day_diagnostics(mtf, day)

    scanner = WaterfallScanner()
    records = scanner.scan(mtf)

    print(f"\n=== Scan complete: {len(records)} setup(s) found ===")
    for record in records:
        print(f"\n{record.date} [{record.pair}]")
        print(f"  bias: {record.bias_direction.value}, score={record.bias_score}/4")
        print(f"  draw: {record.draw_type.value} @ {record.draw_price:.4f}")
        print(f"  level: {record.level_type.value} @ {record.level_price:.4f} ({record.level_tf})")
        print(f"  sweep: {record.sweep_time} ({record.sweep_session})")
        print(f"  entry: {record.entry_time} (hour={record.entry_hour})")
        print(f"  confirm: {record.confirm_type} (bos={record.confirm_bos})")
        print(f"  displacement: {record.displacement_type}")
        print(
            f"  entry_kind={record.entry_kind.value} entry={record.entry_price:.4f} "
            f"stop={record.stop_price:.4f} target={record.target_price:.4f} rr={record.rr_available:.2f}"
        )
        print(f"  opposing_gap_in_path={record.opposing_gap_in_path}")
        print(f"  outcome: win={record.win}, r_multiple={record.r_multiple}, bars_held={record.bars_held}")

    csv_path = "demo_setups.csv"
    SetupsWriter().write(records, csv_path)
    print(f"\nWrote {len(records)} row(s) to {csv_path}")


if __name__ == "__main__":
    main()
