"""The Phase 2 day-runner: composes Modules 11-14 into a full scan.

Responsibility: composition only, mirroring `ScannerPipeline` from Phase 1.
For each NY calendar date covered by the data, run the daily bias engine,
the draw detector, the level marker, and the setup state machine in order,
collecting one SetupRecord per day that produces a trade. No detection or
scoring logic lives here.
"""

from __future__ import annotations

from datetime import datetime
from typing import List

from .config import ScannerConfig
from .daily_bias import DailyBiasEngine
from .draw_detector import DrawDetector
from .level_marker import LevelMarker
from .models import SetupRecord
from .setup_state_machine import SetupStateMachine
from .timeframes import MultiTimeframeData, NY_TZ, Timeframe


class WaterfallScanner:
    """Runs the daily bias -> draw -> level -> state machine waterfall over
    every NY calendar date in the data."""

    def __init__(self, config: ScannerConfig = None, pair: str = "SYNTH"):
        self.config = config or ScannerConfig()
        self.pair = pair
        self._bias_engine = DailyBiasEngine(self.config)
        self._draw_detector = DrawDetector(self.config)
        self._level_marker = LevelMarker(self.config)
        self._state_machine = SetupStateMachine(self.config)

    def _trading_dates(self, mtf: MultiTimeframeData) -> List:
        """Every NY calendar date present in the D1 series (falls back to
        the M15 series if no D1 data exists)."""

        source = Timeframe.D1 if mtf.has(Timeframe.D1) and mtf.full_series(Timeframe.D1) else Timeframe.M15
        candles = mtf.full_series(source)
        dates = sorted({c.timestamp.astimezone(NY_TZ).date() for c in candles})
        return dates

    def scan(self, mtf: MultiTimeframeData) -> List[SetupRecord]:
        """Scans every NY calendar date in `mtf` and returns one SetupRecord
        per day that produced a trade.

        Args:
            mtf: Multi-timeframe data covering the scan period.

        Returns:
            SetupRecord instances, one per day with a filled, labeled setup,
            in chronological order. Days with no direction, no draw, no
            level, or a killed state machine contribute nothing.
        """

        records: List[SetupRecord] = []

        for day in self._trading_dates(mtf):
            daily_open = self._daily_open(day)

            # Input C (does a draw exist?) is direction-dependent, and draws
            # are also needed for level marking and the state machine, so we
            # need a direction before those can run. Input A alone gives a
            # CANDIDATE direction without applying the full strict-AND gate;
            # `compute()` below still re-derives and enforces all four
            # inputs from scratch.
            candidate_direction = self._bias_engine.candidate_direction(mtf, day)
            if candidate_direction is None:
                continue

            draws = self._draw_detector.detect(mtf, daily_open, candidate_direction)
            bias = self._bias_engine.compute(mtf, day, draws)

            if bias.direction is None:
                continue

            level = self._level_marker.mark(mtf, daily_open, bias)
            if level is None:
                continue

            record = self._state_machine.run_day(mtf, day, bias, draws, level, pair=self.pair)
            if record is not None:
                records.append(record)

        return records

    def _daily_open(self, day):
        return datetime(day.year, day.month, day.day, 0, 0, tzinfo=NY_TZ)
