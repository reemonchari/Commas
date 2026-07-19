"""Tests for the ScannerPipeline orchestrator."""

from __future__ import annotations

import random
from datetime import datetime, timedelta

from scanner.models import Candle
from scanner.pipeline import PipelineResult, ScannerPipeline


def _synthetic_series(n=200, seed=42):
    random.seed(seed)
    candles = []
    t = datetime(2024, 1, 1)
    price = 1.2000
    for i in range(n):
        o = price
        c = price + random.uniform(-0.0012, 0.0018)
        h = max(o, c) + random.uniform(0, 0.0006)
        l = min(o, c) - random.uniform(0, 0.0006)
        candles.append(
            Candle(timestamp=t + timedelta(minutes=i), open=o, high=h, low=l, close=c)
        )
        price = c
    return candles


def test_pipeline_run_populates_every_stage():
    candles = _synthetic_series()
    pipeline = ScannerPipeline()

    result = pipeline.run(candles)

    assert isinstance(result, PipelineResult)
    assert len(result.candle_metrics) == len(candles)
    assert result.structure is not None
    assert result.bias is not None
    assert isinstance(result.swings, list)
    assert isinstance(result.breaks, list)
    assert isinstance(result.liquidity, list)
    assert isinstance(result.fvgs, list)
    assert isinstance(result.displacements, list)
    assert isinstance(result.order_blocks, list)


def test_pipeline_raises_on_empty_candles():
    pipeline = ScannerPipeline()
    import pytest

    with pytest.raises(ValueError):
        pipeline.run([])
