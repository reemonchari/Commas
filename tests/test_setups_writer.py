"""Tests for Module 15 -- SetupsWriter."""

from __future__ import annotations

import csv
from datetime import date, datetime

from scanner.models import Direction, DrawKind, EntryKind, FVGGrade, LevelKind, SetupRecord
from scanner.setups_writer import SetupsWriter

T0 = datetime(2024, 1, 3)


def _record(pair="SYNTH", win=True):
    return SetupRecord(
        pair=pair,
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
        entry_time=T0,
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
        win=win,
        r_multiple=3.5 if win else -1.0,
        bars_held=10,
        mfe_after_stop=None,
    )


def test_write_and_read_round_trip(tmp_path):
    path = str(tmp_path / "setups.csv")
    writer = SetupsWriter()

    writer.write([_record(), _record(win=False)], path)

    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 2
    assert rows[0]["pair"] == "SYNTH"
    assert rows[0]["bias_score"] == "4"
    assert rows[0]["win"] == "True"
    assert rows[1]["win"] == "False"


def test_column_order_stable(tmp_path):
    path = str(tmp_path / "setups.csv")
    writer = SetupsWriter()
    writer.write([_record()], path)

    with open(path, newline="") as f:
        header = next(csv.reader(f))

    assert header[0] == "pair"
    assert header[1] == "date"
    assert "win" in header
    assert "mfe_after_stop" in header


def test_append_creates_header_once(tmp_path):
    path = str(tmp_path / "setups.csv")
    writer = SetupsWriter()

    writer.append(_record(pair="A"), path)
    writer.append(_record(pair="B"), path)

    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 2
    assert rows[0]["pair"] == "A"
    assert rows[1]["pair"] == "B"

    with open(path) as f:
        lines = f.readlines()
    header_lines = [l for l in lines if l.startswith("pair,")]
    assert len(header_lines) == 1


def test_floats_render_plain_not_scientific(tmp_path):
    path = str(tmp_path / "setups.csv")
    writer = SetupsWriter()
    writer.write([_record()], path)

    with open(path) as f:
        content = f.read()

    assert "e+" not in content.lower()
    assert "e-" not in content.lower()
