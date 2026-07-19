"""Tests for Phase 2 additions to Module 9 -- TradeSetupEvaluator:
draw-based targeting (resolved domain decision 5) and the
`opposing_gap_in_path` hazard flag.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from scanner.config import ScannerConfig
from scanner.models import (
    Bias,
    BiasResult,
    Direction,
    Displacement,
    Draw,
    DrawKind,
    FVG,
    FVGGrade,
    FVGStatus,
    MarketStructure,
    OrderBlock,
    StructureState,
)
from scanner.trade_evaluator import TradeSetupEvaluator
from tests.conftest import make_series

T0 = datetime(2024, 1, 1)


def _base_setup():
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
    ob = OrderBlock(
        direction=Direction.BULL,
        top=1.005,
        bottom=1.00,
        index=4,
        timestamp=T0 + timedelta(minutes=4),
        valid=True,
        displacement_index=6,
        overlaps_fvg=True,
    )
    return series, bias, structure, displacement, ob


def test_draw_based_target_used_when_draws_provided():
    series, bias, structure, displacement, ob = _base_setup()
    draws = [Draw(price=1.50, kind=DrawKind.LIQUIDITY, tf="1D", timestamp=T0, taken=False)]

    evaluator = TradeSetupEvaluator()
    setup = evaluator.evaluate(series, bias, structure, [], [], [], [displacement], [ob], draws=draws)

    assert setup is not None
    assert setup.target == 1.50


def test_nearest_draw_extended_when_underpays_rr():
    series, bias, structure, displacement, ob = _base_setup()
    # A near draw that underpays 1:3, and a far draw that pays -- must extend.
    draws = [
        Draw(price=1.005, kind=DrawKind.LIQUIDITY, tf="1D", timestamp=T0, taken=False),
        Draw(price=1.50, kind=DrawKind.LIQUIDITY, tf="1D", timestamp=T0, taken=False),
    ]

    evaluator = TradeSetupEvaluator()
    setup = evaluator.evaluate(series, bias, structure, [], [], [], [displacement], [ob], draws=draws)

    assert setup is not None
    assert setup.target == 1.50
    assert setup.rr >= evaluator.config.min_risk_reward


def test_falls_back_to_liquidity_when_draws_none():
    series, bias, structure, displacement, ob = _base_setup()

    evaluator = TradeSetupEvaluator()
    setup_with_none = evaluator.evaluate(series, bias, structure, [], [], [], [displacement], [ob], draws=None)
    setup_without_arg = evaluator.evaluate(series, bias, structure, [], [], [], [displacement], [ob])

    assert setup_with_none is not None
    assert setup_without_arg is not None
    assert setup_with_none.target == setup_without_arg.target


def test_opposing_gap_in_path_true_when_counter_fvg_between_entry_and_target():
    series, bias, structure, displacement, ob = _base_setup()
    draws = [Draw(price=1.50, kind=DrawKind.LIQUIDITY, tf="1D", timestamp=T0, taken=False)]

    # A bearish (opposite-direction) OPEN FVG sitting between entry (~1.00) and target (1.50).
    opposing_fvg = FVG(
        direction=Direction.BEAR,
        top=1.20,
        bottom=1.15,
        midpoint=1.175,
        size=0.05,
        index=10,
        timestamp=T0 + timedelta(minutes=10),
        status=FVGStatus.OPEN,
        grade=FVGGrade.A,
    )

    evaluator = TradeSetupEvaluator()
    setup = evaluator.evaluate(
        series, bias, structure, [], [], [opposing_fvg], [displacement], [ob], draws=draws
    )

    assert setup is not None
    assert setup.opposing_gap_in_path is True


def test_opposing_gap_in_path_false_when_no_counter_fvg_in_range():
    series, bias, structure, displacement, ob = _base_setup()
    draws = [Draw(price=1.50, kind=DrawKind.LIQUIDITY, tf="1D", timestamp=T0, taken=False)]

    evaluator = TradeSetupEvaluator()
    setup = evaluator.evaluate(series, bias, structure, [], [], [], [displacement], [ob], draws=draws)

    assert setup is not None
    assert setup.opposing_gap_in_path is False


def test_opposing_gap_in_path_false_when_gap_is_invalidated():
    series, bias, structure, displacement, ob = _base_setup()
    draws = [Draw(price=1.50, kind=DrawKind.LIQUIDITY, tf="1D", timestamp=T0, taken=False)]

    # A bearish gap in the path, but INVALIDATED -- must not count as a hazard.
    dead_fvg = FVG(
        direction=Direction.BEAR,
        top=1.20,
        bottom=1.15,
        midpoint=1.175,
        size=0.05,
        index=10,
        timestamp=T0 + timedelta(minutes=10),
        status=FVGStatus.INVALIDATED,
        grade=FVGGrade.INVALID,
        inverted=True,
    )

    evaluator = TradeSetupEvaluator()
    setup = evaluator.evaluate(
        series, bias, structure, [], [], [dead_fvg], [displacement], [ob], draws=draws
    )

    assert setup is not None
    assert setup.opposing_gap_in_path is False
