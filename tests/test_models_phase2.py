"""Tests for Phase 2 additions to scanner/models.py: FVG.tip and the new
waterfall dataclasses (DailyBias, Draw, Level, Breaker, SetupRecord).
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

from scanner.models import (
    Breaker,
    DailyBias,
    Direction,
    Draw,
    DrawKind,
    EntryKind,
    FVG,
    FVGGrade,
    FVGStatus,
    Level,
    LevelKind,
    SetupRecord,
)

T0 = datetime(2024, 1, 1)


def test_fvg_tip_is_bottom_for_bearish_gap():
    fvg = FVG(
        direction=Direction.BEAR,
        top=1.10,
        bottom=1.05,
        midpoint=1.075,
        size=0.05,
        index=2,
        timestamp=T0,
    )
    assert fvg.tip == 1.05


def test_fvg_tip_is_top_for_bullish_gap():
    fvg = FVG(
        direction=Direction.BULL,
        top=1.10,
        bottom=1.05,
        midpoint=1.075,
        size=0.05,
        index=2,
        timestamp=T0,
    )
    assert fvg.tip == 1.10


def test_daily_bias_round_trips_to_dict():
    bias = DailyBias(
        date=date(2024, 1, 2),
        direction=Direction.BEAR,
        input_a_daily_directional=True,
        input_b_htf_gap_persists=True,
        input_c_draw_exists=True,
        input_d_invalidation_flip=False,
        bias_score=3,
        reason="3 of 4 inputs fired",
    )
    d = bias.to_dict()
    assert d["direction"] == "bear"
    assert d["bias_score"] == 3


def test_draw_construction_and_dict():
    draw = Draw(price=1.20, kind=DrawKind.LIQUIDITY, tf="1D", timestamp=T0, taken=False)
    d = draw.to_dict()
    assert d["kind"] == "liquidity"
    assert d["taken"] is False


def test_level_construction_and_dict():
    level = Level(price=1.25, kind=LevelKind.FVG_TIP, tf="4H", timestamp=T0)
    d = level.to_dict()
    assert d["kind"] == "fvg_tip"
    assert d["tf"] == "4H"


def test_breaker_construction_and_dict():
    breaker = Breaker(direction=Direction.BEAR, top=1.30, bottom=1.28, index=5, timestamp=T0)
    d = breaker.to_dict()
    assert d["direction"] == "bear"
    assert d["valid"] is True


def test_setup_record_construction_and_dict():
    record = SetupRecord(
        pair="SYNTH",
        date=date(2024, 1, 3),
        bias_direction=Direction.BEAR,
        bias_input_a_daily_directional=True,
        bias_input_b_htf_gap_persists=True,
        bias_input_c_draw_exists=True,
        bias_input_d_invalidation_flip=True,
        bias_score=4,
        draw_type=DrawKind.LIQUIDITY,
        draw_price=1.10,
        draw_distance_atr=2.5,
        approached_prior_day=True,
        level_type=LevelKind.FVG_TIP,
        level_tf="4H",
        level_price=1.25,
        swept_tip=True,
        sweep_time=T0,
        sweep_session="london",
        entry_time=T0 + timedelta(hours=1),
        entry_hour=9,
        confirm_type="single",
        confirm_bos=False,
        displacement_type="both",
        displacement_strength_atr=2.0,
        displacement_volume_ratio=0.0,
        entry_kind=EntryKind.FVG,
        entry_tf="5m",
        entry_price=1.20,
        stop_price=1.26,
        stop_distance_atr=1.0,
        target_price=1.10,
        rr_available=3.5,
        grade=FVGGrade.A,
        opposing_gap_in_path=False,
        win=True,
        r_multiple=3.5,
        bars_held=10,
        mfe_after_stop=None,
    )
    d = record.to_dict()
    assert d["pair"] == "SYNTH"
    assert d["bias_score"] == 4
    assert d["entry_kind"] == "fvg"
    assert d["win"] is True
