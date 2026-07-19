"""Shared pytest fixtures: candle builders for hand-crafted test series."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from scanner.models import Candle

BASE_TIME = datetime(2024, 1, 1, 0, 0)


def make_candle(o: float, h: float, l: float, c: float, index: int = 0, volume: float = 0.0) -> Candle:
    """Builds a single Candle at `BASE_TIME + index minutes`."""

    return Candle(
        timestamp=BASE_TIME + timedelta(minutes=index),
        open=o,
        high=h,
        low=l,
        close=c,
        volume=volume,
    )


def make_series(ohlc_tuples) -> list:
    """Builds a chronological list of Candles from (o, h, l, c) tuples."""

    return [make_candle(o, h, l, c, index=i) for i, (o, h, l, c) in enumerate(ohlc_tuples)]


@pytest.fixture
def candle_factory():
    return make_candle


@pytest.fixture
def series_factory():
    return make_series
