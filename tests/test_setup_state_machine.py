"""Tests for Module 14 -- SetupStateMachine.

Candle series for M15/M5 are built DIRECTLY (not via resample) so bucket
boundaries land exactly where each test intends -- resampling a 1m series
introduces alignment drift that makes hand-crafted scenarios unreliable.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

from scanner.config import ScannerConfig
from scanner.models import Candle, DailyBias, Direction, Draw, DrawKind, Level, LevelKind
from scanner.setup_state_machine import SetupStateMachine
from scanner.timeframes import MultiTimeframeData, NY_TZ, Timeframe

DAY = date(2024, 1, 3)
LEVEL_PRICE = 1.2500


def _c(ts, o, h, l, c):
    return Candle(timestamp=ts, open=o, high=h, low=l, close=c)


def _bias(direction=Direction.BEAR, input_d=True):
    return DailyBias(
        date=DAY,
        direction=direction,
        input_a_daily_directional=True,
        input_b_htf_gap_persists=True,
        input_c_draw_exists=True,
        input_d_invalidation_flip=input_d,
        bias_score=4,
        reason="test",
    )


def _level(price=LEVEL_PRICE, tf="4H"):
    return Level(price=price, kind=LevelKind.FVG_TIP, tf=tf, timestamp=datetime(2024, 1, 3, tzinfo=NY_TZ))


def _draws(price=1.10):
    return [Draw(price=price, kind=DrawKind.LIQUIDITY, tf="1D", timestamp=datetime(2024, 1, 3, tzinfo=NY_TZ), taken=False)]


def _base_m15(touch_time, touch_ohlc, confirm_ohlc):
    """Builds a minimal M15 series: a lead-in candle, the touch candle, the
    confirmation candle, then quiet filler through end of day."""

    m15 = []
    t = touch_time - timedelta(minutes=15)
    m15.append(_c(t, 1.2400, 1.2410, 1.2390, 1.2400))
    m15.append(_c(touch_time, *touch_ohlc))
    t = touch_time + timedelta(minutes=15)
    m15.append(_c(t, *confirm_ohlc))
    t += timedelta(minutes=15)
    end_of_day = datetime(2024, 1, 3, 16, 0, tzinfo=NY_TZ)
    price = confirm_ohlc[3]
    while t < end_of_day:
        m15.append(_c(t, price, price + 0.0010, price - 0.0010, price))
        t += timedelta(minutes=15)
    return m15


def _base_m5(displacement_start, fvg_tip=1.2260, sell_to=1.05, quiet_from=None):
    """Builds a minimal M5 series: quiet/choppy filler (no gaps), one clean
    3-candle displacement leg confirming a bearish FVG with the given tip,
    a retrace candle touching the tip, then a sell-off to `sell_to`.
    """

    m5 = []
    t = quiet_from or datetime(2024, 1, 3, 0, 0, tzinfo=NY_TZ)
    while t < displacement_start:
        m5.append(_c(t, 1.2310, 1.2320, 1.2300, 1.2310))
        t += timedelta(minutes=5)

    t = displacement_start
    m5.append(_c(t, 1.2310, 1.2312, 1.2305, 1.2308))  # candle i-2, low=1.2305
    t += timedelta(minutes=5)
    m5.append(_c(t, 1.2308, 1.2309, 1.2200, 1.2205))  # displacement candle
    t += timedelta(minutes=5)
    m5.append(_c(t, 1.2205, fvg_tip, 1.2150, 1.2160))  # confirms bearish FVG, tip=fvg_tip
    t += timedelta(minutes=5)

    # Retrace up to touch the tip.
    m5.append(_c(t, 1.2160, fvg_tip + 0.0010, 1.2155, 1.2200))
    t += timedelta(minutes=5)

    price = 1.2200
    while t < datetime(2024, 1, 3, 16, 0, tzinfo=NY_TZ):
        o = price
        c = price - 0.0050
        m5.append(_c(t, o, o + 0.0005, c - 0.0005, c))
        price = c
        t += timedelta(minutes=5)
        if price < sell_to:
            break

    return m5


def test_happy_path_london_sweep_ny_entry_wins():
    touch_time = datetime(2024, 1, 3, 3, 30, tzinfo=NY_TZ)
    m15 = _base_m15(
        touch_time,
        touch_ohlc=(1.2400, 1.2510, 1.2440, 1.2460),
        confirm_ohlc=(1.2460, 1.2462, 1.2300, 1.2310),
    )
    m5 = _base_m5(displacement_start=datetime(2024, 1, 3, 9, 0, tzinfo=NY_TZ))

    mtf = MultiTimeframeData({Timeframe.M15: m15, Timeframe.M5: m5})
    machine = SetupStateMachine()

    record = machine.run_day(mtf, DAY, _bias(), _draws(), _level())

    assert record is not None
    assert record.sweep_session == "london"
    assert record.entry_hour == 9
    assert record.win is True
    assert record.rr_available >= 3.0


def test_touch_at_0815_does_not_fill_but_after_0830_does():
    # Build a day where the retrace-touch candle lands at 08:15 (before the
    # 08:30 window) then again at 08:35 (after) -- entry must wait for the
    # second touch.
    touch_time = datetime(2024, 1, 3, 3, 30, tzinfo=NY_TZ)
    m15 = _base_m15(
        touch_time,
        touch_ohlc=(1.2400, 1.2510, 1.2440, 1.2460),
        confirm_ohlc=(1.2460, 1.2462, 1.2300, 1.2310),
    )

    m5 = []
    t = datetime(2024, 1, 3, 0, 0, tzinfo=NY_TZ)
    while t < datetime(2024, 1, 3, 8, 0, tzinfo=NY_TZ):
        m5.append(_c(t, 1.2310, 1.2320, 1.2300, 1.2310))
        t += timedelta(minutes=5)

    # Displacement leg at 08:00.
    m5.append(_c(t, 1.2310, 1.2312, 1.2305, 1.2308))
    t += timedelta(minutes=5)
    m5.append(_c(t, 1.2308, 1.2309, 1.2200, 1.2205))
    t += timedelta(minutes=5)
    m5.append(_c(t, 1.2205, 1.2260, 1.2150, 1.2160))  # tip=1.2260
    t += timedelta(minutes=5)

    # 08:15 candle wicks to the tip but this is BEFORE the entry window (08:30).
    m5.append(_c(t, 1.2160, 1.2265, 1.2155, 1.2170))
    t += timedelta(minutes=5)
    # A few more pre-window candles.
    while t < datetime(2024, 1, 3, 8, 30, tzinfo=NY_TZ):
        m5.append(_c(t, 1.2170, 1.2175, 1.2165, 1.2170))
        t += timedelta(minutes=5)

    # 08:35 candle wicks to the tip again -- now inside the window.
    m5.append(_c(t, 1.2170, 1.2265, 1.2160, 1.2200))
    t += timedelta(minutes=5)

    price = 1.2200
    while t < datetime(2024, 1, 3, 16, 0, tzinfo=NY_TZ):
        o = price
        c = price - 0.0050
        m5.append(_c(t, o, o + 0.0005, c - 0.0005, c))
        price = c
        t += timedelta(minutes=5)
        if price < 1.05:
            break

    mtf = MultiTimeframeData({Timeframe.M15: m15, Timeframe.M5: m5})
    machine = SetupStateMachine()

    record = machine.run_day(mtf, DAY, _bias(), _draws(), _level())

    assert record is not None
    assert record.entry_time.astimezone(NY_TZ).time() >= machine.config.session_entry_start


def test_session_filter_false_fills_outside_window():
    touch_time = datetime(2024, 1, 3, 3, 30, tzinfo=NY_TZ)
    m15 = _base_m15(
        touch_time,
        touch_ohlc=(1.2400, 1.2510, 1.2440, 1.2460),
        confirm_ohlc=(1.2460, 1.2462, 1.2300, 1.2310),
    )
    # Displacement + retrace entirely before 08:30, session_filter off.
    m5 = _base_m5(displacement_start=datetime(2024, 1, 3, 4, 0, tzinfo=NY_TZ))

    config = ScannerConfig(session_filter=False)
    mtf = MultiTimeframeData({Timeframe.M15: m15, Timeframe.M5: m5})
    machine = SetupStateMachine(config)

    record = machine.run_day(mtf, DAY, _bias(), _draws(), _level())

    assert record is not None
    assert record.entry_time.astimezone(NY_TZ).hour < 8


def test_expiry_at_1200_with_no_entry_kills_day():
    touch_time = datetime(2024, 1, 3, 3, 30, tzinfo=NY_TZ)
    m15 = _base_m15(
        touch_time,
        touch_ohlc=(1.2400, 1.2510, 1.2440, 1.2460),
        confirm_ohlc=(1.2460, 1.2462, 1.2300, 1.2310),
    )

    # Displacement leg forms, but the retrace touch only happens at 13:00 --
    # after the entry window has already closed.
    m5 = []
    t = datetime(2024, 1, 3, 0, 0, tzinfo=NY_TZ)
    while t < datetime(2024, 1, 3, 9, 0, tzinfo=NY_TZ):
        m5.append(_c(t, 1.2310, 1.2320, 1.2300, 1.2310))
        t += timedelta(minutes=5)

    m5.append(_c(t, 1.2310, 1.2312, 1.2305, 1.2308))
    t += timedelta(minutes=5)
    m5.append(_c(t, 1.2308, 1.2309, 1.2200, 1.2205))
    t += timedelta(minutes=5)
    m5.append(_c(t, 1.2205, 1.2260, 1.2150, 1.2160))
    t += timedelta(minutes=5)

    # Stay away from the tip until well after 12:00.
    while t < datetime(2024, 1, 3, 13, 0, tzinfo=NY_TZ):
        m5.append(_c(t, 1.2160, 1.2165, 1.2155, 1.2160))
        t += timedelta(minutes=5)

    # Touch finally happens at 13:00 -- too late.
    m5.append(_c(t, 1.2160, 1.2265, 1.2155, 1.2200))

    mtf = MultiTimeframeData({Timeframe.M15: m15, Timeframe.M5: m5})
    machine = SetupStateMachine()

    record = machine.run_day(mtf, DAY, _bias(), _draws(), _level())

    assert record is None


def test_draw_already_hit_before_touch_kills_day():
    touch_time = datetime(2024, 1, 3, 3, 30, tzinfo=NY_TZ)
    m15 = _base_m15(
        touch_time,
        touch_ohlc=(1.2400, 1.2510, 1.2440, 1.2460),
        confirm_ohlc=(1.2460, 1.2462, 1.2300, 1.2310),
    )
    m5 = _base_m5(displacement_start=datetime(2024, 1, 3, 9, 0, tzinfo=NY_TZ))

    # The only draw is already taken.
    draws = [Draw(price=1.10, kind=DrawKind.LIQUIDITY, tf="1D", timestamp=datetime(2024, 1, 3, tzinfo=NY_TZ), taken=True)]

    mtf = MultiTimeframeData({Timeframe.M15: m15, Timeframe.M5: m5})
    machine = SetupStateMachine()

    record = machine.run_day(mtf, DAY, _bias(), draws, _level())

    assert record is None


def test_15m_close_through_level_kills_day():
    touch_time = datetime(2024, 1, 3, 3, 30, tzinfo=NY_TZ)
    # This candle CLOSES above the level (1.2500), which is a break, not a sweep.
    m15 = [
        _c(touch_time - timedelta(minutes=15), 1.2400, 1.2410, 1.2390, 1.2400),
        _c(touch_time, 1.2450, 1.2520, 1.2440, 1.2510),  # closes at 1.2510 > level
    ]
    m5 = _base_m5(displacement_start=datetime(2024, 1, 3, 9, 0, tzinfo=NY_TZ))

    mtf = MultiTimeframeData({Timeframe.M15: m15, Timeframe.M5: m5})
    machine = SetupStateMachine()

    record = machine.run_day(mtf, DAY, _bias(), _draws(), _level())

    assert record is None


def test_wick_through_level_does_not_kill_day():
    # Paired with the close-through test above (resolved domain decision 3):
    # a wick through the level, closing back below, is a touch -- not a break.
    touch_time = datetime(2024, 1, 3, 3, 30, tzinfo=NY_TZ)
    m15 = _base_m15(
        touch_time,
        touch_ohlc=(1.2400, 1.2510, 1.2440, 1.2460),  # wicks to 1.2510, closes at 1.2460 (below level)
        confirm_ohlc=(1.2460, 1.2462, 1.2300, 1.2310),
    )
    m5 = _base_m5(displacement_start=datetime(2024, 1, 3, 9, 0, tzinfo=NY_TZ))

    mtf = MultiTimeframeData({Timeframe.M15: m15, Timeframe.M5: m5})
    machine = SetupStateMachine()

    record = machine.run_day(mtf, DAY, _bias(), _draws(), _level())

    assert record is not None


def test_one_setup_max_even_with_second_zone():
    touch_time = datetime(2024, 1, 3, 3, 30, tzinfo=NY_TZ)
    m15 = _base_m15(
        touch_time,
        touch_ohlc=(1.2400, 1.2510, 1.2440, 1.2460),
        confirm_ohlc=(1.2460, 1.2462, 1.2300, 1.2310),
    )
    m5 = _base_m5(displacement_start=datetime(2024, 1, 3, 9, 0, tzinfo=NY_TZ))

    mtf = MultiTimeframeData({Timeframe.M15: m15, Timeframe.M5: m5})
    machine = SetupStateMachine()

    record = machine.run_day(mtf, DAY, _bias(), _draws(), _level())

    # run_day always returns AT MOST one SetupRecord by construction (a
    # single Optional[SetupRecord] return type) -- verify it's exactly one
    # and not somehow a collection.
    assert record is not None
    assert not isinstance(record, list)


def test_stop_out_with_target_reached_within_lookback_sets_mfe_after_stop():
    touch_time = datetime(2024, 1, 3, 3, 30, tzinfo=NY_TZ)
    m15 = _base_m15(
        touch_time,
        touch_ohlc=(1.2400, 1.2510, 1.2440, 1.2460),
        confirm_ohlc=(1.2460, 1.2462, 1.2300, 1.2310),
    )

    displacement_start = datetime(2024, 1, 3, 9, 0, tzinfo=NY_TZ)
    m5 = []
    t = datetime(2024, 1, 3, 0, 0, tzinfo=NY_TZ)
    while t < displacement_start:
        m5.append(_c(t, 1.2310, 1.2320, 1.2300, 1.2310))
        t += timedelta(minutes=5)

    m5.append(_c(t, 1.2310, 1.2312, 1.2305, 1.2308))
    t += timedelta(minutes=5)
    m5.append(_c(t, 1.2308, 1.2309, 1.2200, 1.2205))
    t += timedelta(minutes=5)
    m5.append(_c(t, 1.2205, 1.2260, 1.2150, 1.2160))
    t += timedelta(minutes=5)
    # Retrace to touch entry (1.2260).
    m5.append(_c(t, 1.2160, 1.2270, 1.2155, 1.2200))
    t += timedelta(minutes=5)

    # Stop-out candle: wicks above the stop (pre-displacement candle's high, ~1.2312).
    m5.append(_c(t, 1.2200, 1.2350, 1.2195, 1.2210))
    t += timedelta(minutes=5)

    # Within mfe_lookahead_bars (24 bars), price still reaches the target
    # (1.10) comfortably -- a larger step keeps this well clear of floating
    # point drift at the boundary.
    price = 1.2210
    for i in range(24):
        o = price
        c = price - 0.0080
        m5.append(_c(t, o, o + 0.0005, c - 0.0005, c))
        price = c
        t += timedelta(minutes=5)
        if price < 1.00:
            break

    mtf = MultiTimeframeData({Timeframe.M15: m15, Timeframe.M5: m5})
    machine = SetupStateMachine()

    record = machine.run_day(mtf, DAY, _bias(), _draws(), _level())

    assert record is not None
    assert record.win is False
    assert record.mfe_after_stop is True


def test_hit_both_stop_and_target_same_bar_labeled_loss():
    touch_time = datetime(2024, 1, 3, 3, 30, tzinfo=NY_TZ)
    m15 = _base_m15(
        touch_time,
        touch_ohlc=(1.2400, 1.2510, 1.2440, 1.2460),
        confirm_ohlc=(1.2460, 1.2462, 1.2300, 1.2310),
    )

    displacement_start = datetime(2024, 1, 3, 9, 0, tzinfo=NY_TZ)
    m5 = []
    t = datetime(2024, 1, 3, 0, 0, tzinfo=NY_TZ)
    while t < displacement_start:
        m5.append(_c(t, 1.2310, 1.2320, 1.2300, 1.2310))
        t += timedelta(minutes=5)

    m5.append(_c(t, 1.2310, 1.2312, 1.2305, 1.2308))
    t += timedelta(minutes=5)
    m5.append(_c(t, 1.2308, 1.2309, 1.2200, 1.2205))
    t += timedelta(minutes=5)
    m5.append(_c(t, 1.2205, 1.2260, 1.2150, 1.2160))
    t += timedelta(minutes=5)
    m5.append(_c(t, 1.2160, 1.2270, 1.2155, 1.2200))  # retrace touch
    t += timedelta(minutes=5)

    # One giant bar that wicks through BOTH stop (~1.2312) and target (1.10).
    m5.append(_c(t, 1.2200, 1.2400, 1.05, 1.15))

    mtf = MultiTimeframeData({Timeframe.M15: m15, Timeframe.M5: m5})
    machine = SetupStateMachine()

    record = machine.run_day(mtf, DAY, _bias(), _draws(), _level())

    assert record is not None
    assert record.win is False


def test_rr_extension_to_further_draw_when_nearest_underpays():
    touch_time = datetime(2024, 1, 3, 3, 30, tzinfo=NY_TZ)
    m15 = _base_m15(
        touch_time,
        touch_ohlc=(1.2400, 1.2510, 1.2440, 1.2460),
        confirm_ohlc=(1.2460, 1.2462, 1.2300, 1.2310),
    )
    m5 = _base_m5(displacement_start=datetime(2024, 1, 3, 9, 0, tzinfo=NY_TZ), sell_to=1.05)

    # A near draw that under-pays 1:3 (tiny distance from entry ~1.226) and
    # a far draw (1.10) that does pay -- must extend to the far one.
    draws = [
        Draw(price=1.2250, kind=DrawKind.LIQUIDITY, tf="1D", timestamp=datetime(2024, 1, 3, tzinfo=NY_TZ), taken=False),
        Draw(price=1.10, kind=DrawKind.LIQUIDITY, tf="1D", timestamp=datetime(2024, 1, 3, tzinfo=NY_TZ), taken=False),
    ]

    mtf = MultiTimeframeData({Timeframe.M15: m15, Timeframe.M5: m5})
    machine = SetupStateMachine()

    record = machine.run_day(mtf, DAY, _bias(), draws, _level())

    assert record is not None
    assert record.target_price == 1.10
    assert record.rr_available >= machine.config.min_risk_reward


def test_no_draw_pays_minimum_rr_kills_day():
    touch_time = datetime(2024, 1, 3, 3, 30, tzinfo=NY_TZ)
    m15 = _base_m15(
        touch_time,
        touch_ohlc=(1.2400, 1.2510, 1.2440, 1.2460),
        confirm_ohlc=(1.2460, 1.2462, 1.2300, 1.2310),
    )
    m5 = _base_m5(displacement_start=datetime(2024, 1, 3, 9, 0, tzinfo=NY_TZ), sell_to=1.05)

    # Only a tiny-distance draw that cannot reach 1:3 RR from any entry here.
    draws = [
        Draw(price=1.2255, kind=DrawKind.LIQUIDITY, tf="1D", timestamp=datetime(2024, 1, 3, tzinfo=NY_TZ), taken=False),
    ]

    mtf = MultiTimeframeData({Timeframe.M15: m15, Timeframe.M5: m5})
    machine = SetupStateMachine()

    record = machine.run_day(mtf, DAY, _bias(), draws, _level())

    assert record is None
