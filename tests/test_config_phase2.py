"""Tests for Phase 2 additions to scanner/config.py."""

from __future__ import annotations

from datetime import time

import pytest

from scanner.config import ScannerConfig
from scanner.timeframes import Timeframe


def test_defaults_match_spec():
    config = ScannerConfig()
    assert config.session_entry_start == time(8, 30)
    assert config.session_entry_end == time(12, 0)
    assert config.session_filter is True
    assert config.draw_lookback_days == 7
    assert config.level_tf_priority == (Timeframe.H4, Timeframe.H1)
    assert config.mfe_lookahead_bars == 24
    assert config.engulf_max_candles == 3


def test_session_window_inverted_raises():
    with pytest.raises(ValueError):
        ScannerConfig(session_entry_start=time(12, 0), session_entry_end=time(8, 30))


def test_session_window_equal_raises():
    with pytest.raises(ValueError):
        ScannerConfig(session_entry_start=time(9, 0), session_entry_end=time(9, 0))


def test_draw_lookback_days_must_be_positive():
    with pytest.raises(ValueError):
        ScannerConfig(draw_lookback_days=0)


def test_empty_level_tf_priority_raises():
    with pytest.raises(ValueError):
        ScannerConfig(level_tf_priority=())


def test_mfe_lookahead_bars_must_be_positive():
    with pytest.raises(ValueError):
        ScannerConfig(mfe_lookahead_bars=0)


def test_engulf_max_candles_must_be_positive():
    with pytest.raises(ValueError):
        ScannerConfig(engulf_max_candles=0)


def test_custom_session_start_09_00_accepted():
    config = ScannerConfig(session_entry_start=time(9, 0))
    assert config.session_entry_start == time(9, 0)
