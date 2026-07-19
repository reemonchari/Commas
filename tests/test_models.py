"""Tests for shared helpers in scanner/models.py."""

from __future__ import annotations

import pytest

from scanner.models import atr, body_ratio, is_directional, true_range
from tests.conftest import make_series


def test_true_range_first_candle_uses_high_low_only():
    series = make_series([(1.00, 1.05, 0.98, 1.02)])
    assert true_range(series[0], None) == pytest.approx(0.07)


def test_true_range_accounts_for_prev_close_gap():
    series = make_series([(1.00, 1.05, 0.98, 1.02), (1.10, 1.12, 1.09, 1.11)])
    # True range = max(high-low, |high-prev_close|, |low-prev_close|)
    # = max(0.03, |1.12-1.02|=0.10, |1.09-1.02|=0.07) = 0.10
    assert true_range(series[1], series[0]) == pytest.approx(0.10)


def test_atr_none_during_warmup_then_populated():
    series = make_series([(1.00, 1.01, 0.99, 1.00) for _ in range(5)])
    values = atr(series, period=3)

    assert values[0] is None
    assert values[1] is None
    assert values[2] is not None
    assert values[4] is not None


def test_atr_invalid_period_raises():
    series = make_series([(1.00, 1.01, 0.99, 1.00)])
    with pytest.raises(ValueError):
        atr(series, period=0)


def test_body_ratio_zero_range_no_crash():
    series = make_series([(1.00, 1.00, 1.00, 1.00)])
    assert body_ratio(series[0]) == 0.0


def test_is_directional_threshold():
    series = make_series([(1.00, 1.10, 0.99, 1.09)])  # body 0.09, range 0.11 -> ratio ~0.818
    assert is_directional(series[0], 0.5) is True
    assert is_directional(series[0], 0.9) is False
