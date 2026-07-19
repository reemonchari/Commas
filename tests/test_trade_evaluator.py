"""Tests for Module 9 -- TradeSetupEvaluator."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from scanner.config import ScannerConfig
from scanner.models import (
    Bias,
    BiasResult,
    BreakType,
    Direction,
    Displacement,
    EntryKind,
    FVG,
    FVGGrade,
    FVGStatus,
    LiquidityEvent,
    LiquidityType,
    MarketStructure,
    OrderBlock,
    StructureBreak,
    StructureState,
    Swing,
    SwingType,
)
from scanner.trade_evaluator import TradeSetupEvaluator
from tests.conftest import make_series

T0 = datetime(2024, 1, 1)


def _swing(index, price, kind):
    return Swing(index=index, timestamp=T0 + timedelta(minutes=index), price=price, kind=kind)


def test_config_raises_when_weights_dont_sum_to_100():
    with pytest.raises(ValueError):
        ScannerConfig(score_weights={"bias_alignment": 50.0, "structure_break": 10.0})


def test_full_bullish_setup_scores_and_prices_correctly():
    series = make_series([(1.00, 1.02, 0.99, 1.01) for _ in range(30)])
    bias = BiasResult(bias=Bias.BULL, reason="bullish structure confirmed", choch_warning=False)
    structure = StructureState(state=MarketStructure.BULLISH, reason="HH and HL")
    breaks = [
        StructureBreak(
            kind=BreakType.BOS,
            direction=Direction.BULL,
            broken_swing=_swing(0, 1.05, SwingType.HIGH),
            confirm_index=5,
            confirm_timestamp=T0 + timedelta(minutes=5),
            confirm_close=1.10,
        )
    ]
    liquidity = [
        LiquidityEvent(
            kind=LiquidityType.SWEEP,
            price=0.95,
            direction=Direction.BEAR,
            index=3,
            timestamp=T0 + timedelta(minutes=3),
        ),
        LiquidityEvent(
            kind=LiquidityType.POOL,
            price=1.50,
            direction=Direction.BULL,
            index=10,
            timestamp=T0 + timedelta(minutes=10),
        ),
    ]
    fvg = FVG(
        direction=Direction.BULL,
        top=1.05,
        bottom=1.00,
        midpoint=1.025,
        size=0.05,
        index=6,
        timestamp=T0 + timedelta(minutes=6),
        status=FVGStatus.OPEN,
        grade=FVGGrade.A,
    )
    displacement = Displacement(
        index=6,
        timestamp=T0 + timedelta(minutes=6),
        direction=Direction.BULL,
        via_fvg=True,
        via_body=True,
        body_ratio=0.9,
        body_vs_avg=2.0,
    )
    ob = OrderBlock(
        direction=Direction.BULL,
        top=1.01,
        bottom=0.98,
        index=4,
        timestamp=T0 + timedelta(minutes=4),
        valid=True,
        displacement_index=6,
        overlaps_fvg=True,
    )

    evaluator = TradeSetupEvaluator()
    setup = evaluator.evaluate(
        series, bias, structure, breaks, liquidity, [fvg], [displacement], [ob]
    )

    assert setup is not None
    assert setup.stop < setup.entry < setup.target
    assert setup.rr >= 3.0
    assert setup.direction == Direction.BULL
    assert sum(setup.score_breakdown.values()) == pytest.approx(setup.score)


def test_neutral_bias_returns_none():
    series = make_series([(1.00, 1.01, 0.99, 1.00) for _ in range(5)])
    bias = BiasResult(bias=Bias.NEUTRAL, reason="no clear direction")
    structure = StructureState(state=MarketStructure.SIDEWAYS, reason="mixed")

    evaluator = TradeSetupEvaluator()
    setup = evaluator.evaluate(series, bias, structure, [], [], [], [], [])

    assert setup is None
    assert evaluator.last_rejection is not None


def test_low_rr_construction_returns_none():
    series = make_series([(1.00, 1.02, 0.99, 1.01) for _ in range(10)])
    bias = BiasResult(bias=Bias.BULL, reason="bullish")
    structure = StructureState(state=MarketStructure.BULLISH, reason="HH and HL")
    displacement = Displacement(
        index=3,
        timestamp=T0 + timedelta(minutes=3),
        direction=Direction.BULL,
        via_fvg=False,
        via_body=True,
        body_ratio=0.9,
        body_vs_avg=2.0,
    )
    ob = OrderBlock(
        direction=Direction.BULL,
        top=1.009,
        bottom=1.005,  # very tight zone -> tiny risk, but no liquidity target -> uses min_rr*risk anyway
        index=2,
        timestamp=T0 + timedelta(minutes=2),
        valid=True,
        displacement_index=3,
    )
    # Force rejection by requiring an absurdly high min_risk_reward that no target can satisfy
    # given a liquidity target very close to entry.
    liquidity = [
        LiquidityEvent(
            kind=LiquidityType.POOL,
            price=1.006,  # extremely close target relative to plausible stop distance
            direction=Direction.BULL,
            index=1,
            timestamp=T0 + timedelta(minutes=1),
        )
    ]
    config = ScannerConfig(min_risk_reward=3.0, min_setup_score=0.0)
    evaluator = TradeSetupEvaluator(config)

    setup = evaluator.evaluate(series, bias, structure, [], liquidity, [], [displacement], [ob])

    assert setup is None


def test_two_qualifying_zones_emit_exactly_one_setup():
    # The candle immediately before the displacement (index 5) has low=0.99,
    # which becomes the stop -- so both order block entries must sit below
    # that for the setup to price validly (stop < entry for a bullish setup).
    series = make_series([(1.00, 1.02, 0.99, 1.01) for _ in range(30)])
    bias = BiasResult(bias=Bias.BULL, reason="bullish")
    structure = StructureState(state=MarketStructure.BULLISH, reason="HH and HL")
    displacement = Displacement(
        index=6,
        timestamp=T0 + timedelta(minutes=6),
        direction=Direction.BULL,
        via_fvg=True,
        via_body=True,
        body_ratio=0.9,
        body_vs_avg=2.0,
    )
    liquidity = [
        LiquidityEvent(
            kind=LiquidityType.POOL,
            price=1.50,
            direction=Direction.BULL,
            index=10,
            timestamp=T0 + timedelta(minutes=10),
        )
    ]
    ob1 = OrderBlock(
        direction=Direction.BULL,
        top=1.005,
        bottom=1.00,
        index=4,
        timestamp=T0 + timedelta(minutes=4),
        valid=True,
        displacement_index=6,
        overlaps_fvg=True,
    )
    ob2 = OrderBlock(
        direction=Direction.BULL,
        top=1.008,
        bottom=1.003,
        index=3,
        timestamp=T0 + timedelta(minutes=3),
        valid=True,
        displacement_index=6,
        overlaps_fvg=False,
    )
    evaluator = TradeSetupEvaluator()

    setup = evaluator.evaluate(series, bias, structure, [], liquidity, [], [displacement], [ob1, ob2])

    assert setup is not None
    assert "candidate(s) considered" in setup.reasons[-1]
