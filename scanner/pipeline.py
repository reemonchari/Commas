"""Orchestrator wiring Modules 1-9 into a single pipeline.

Responsibility: composition only. Each module remains independently usable;
this class just runs them in order and collects every intermediate output.
No detection or scoring logic lives here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from .bias_confirmation import BiasConfirmation
from .bos_choch import BosChochDetector
from .candle_analyzer import CandleAnalyzer
from .config import ScannerConfig
from .displacement_fvg import DisplacementFvgDetector
from .liquidity import LiquidityDetector
from .market_structure import MarketStructureAnalyzer
from .models import (
    BiasResult,
    Candle,
    CandleMetrics,
    Displacement,
    FVG,
    LiquidityEvent,
    OrderBlock,
    StructureBreak,
    StructureState,
    Swing,
    TradeSetup,
)
from .order_blocks import OrderBlockDetector
from .swing_detector import SwingDetector
from .trade_evaluator import TradeSetupEvaluator


@dataclass
class PipelineResult:
    """Every intermediate and final output of a full pipeline run."""

    candle_metrics: List[CandleMetrics] = field(default_factory=list)
    swings: List[Swing] = field(default_factory=list)
    structure: Optional[StructureState] = None
    breaks: List[StructureBreak] = field(default_factory=list)
    bias: Optional[BiasResult] = None
    liquidity: List[LiquidityEvent] = field(default_factory=list)
    fvgs: List[FVG] = field(default_factory=list)
    displacements: List[Displacement] = field(default_factory=list)
    order_blocks: List[OrderBlock] = field(default_factory=list)
    setup: Optional[TradeSetup] = None
    rejection_reason: Optional[str] = None


class ScannerPipeline:
    """Runs Modules 1-9 in order over a candle series."""

    def __init__(self, config: ScannerConfig = None):
        self.config = config or ScannerConfig()
        self.candle_analyzer = CandleAnalyzer(self.config)
        self.swing_detector = SwingDetector(self.config)
        self.structure_analyzer = MarketStructureAnalyzer(self.config)
        self.bos_choch_detector = BosChochDetector(self.config)
        self.bias_confirmation = BiasConfirmation(self.config)
        self.liquidity_detector = LiquidityDetector(self.config)
        self.displacement_fvg_detector = DisplacementFvgDetector(self.config)
        self.order_block_detector = OrderBlockDetector(self.config)
        self.trade_evaluator = TradeSetupEvaluator(self.config)

    def run(self, candles: List[Candle]) -> PipelineResult:
        """Runs the full Module 1-9 waterfall over a candle series.

        Args:
            candles: The full candle series, in chronological order.

        Returns:
            A PipelineResult with every stage's output populated.

        Raises:
            ValueError: If candles is empty, propagated from the first
                module that requires non-empty input.
        """

        if not candles:
            raise ValueError("candles must not be empty")

        result = PipelineResult()

        result.candle_metrics = [self.candle_analyzer.analyze(c) for c in candles]
        result.swings = self.swing_detector.detect(candles)
        result.structure = self.structure_analyzer.analyze(result.swings)
        result.breaks = self.bos_choch_detector.detect(candles, result.swings)
        result.bias = self.bias_confirmation.confirm(result.structure, result.breaks)
        result.liquidity = self.liquidity_detector.detect(candles, result.swings)
        result.fvgs, result.displacements = self.displacement_fvg_detector.analyze(candles)
        result.order_blocks = self.order_block_detector.detect(
            candles,
            result.swings,
            result.displacements,
            fvgs=result.fvgs,
            bias=result.bias,
        )
        result.setup = self.trade_evaluator.evaluate(
            candles,
            result.bias,
            result.structure,
            result.breaks,
            result.liquidity,
            result.fvgs,
            result.displacements,
            result.order_blocks,
        )
        result.rejection_reason = self.trade_evaluator.last_rejection

        return result
