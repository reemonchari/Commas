"""Module 1 -- analyzes a single OHLC candle in isolation.

Responsibility: given one candle, validate it and derive every per-candle
metric (body, wicks, range, percentages, midpoint, directionality). No other
module's concerns (swings, structure, gaps, ...) belong here.
"""

from __future__ import annotations

from .config import ScannerConfig
from .models import Candle, CandleMetrics, is_directional


class CandleAnalyzer:
    """Analyzes a single forex candle using OHLC data."""

    def __init__(self, config: ScannerConfig = None):
        self.config = config or ScannerConfig()

    def validate(self, candle: Candle) -> None:
        """Validates that a candle's OHLC prices are physically possible.

        Args:
            candle: The candle to validate.

        Raises:
            ValueError: If the high is below the candle body, the low is
                above the candle body, or the high is below the low.
        """

        body_top = max(candle.open, candle.close)
        body_bottom = min(candle.open, candle.close)

        if candle.high < body_top:
            raise ValueError("High price cannot be lower than the candle body.")

        if candle.low > body_bottom:
            raise ValueError("Low price cannot be higher than the candle body.")

        if candle.high < candle.low:
            raise ValueError("High price cannot be lower than low price.")

    def is_bullish(self, candle: Candle) -> bool:
        """Returns True if the candle closed above where it opened."""

        return candle.close > candle.open

    def is_bearish(self, candle: Candle) -> bool:
        """Returns True if the candle closed below where it opened."""

        return candle.close < candle.open

    def is_doji(self, candle: Candle) -> bool:
        """Returns True if the candle opened and closed at the same price."""

        return candle.open == candle.close

    def calculate_body(self, candle: Candle) -> float:
        """Calculates the candle body size."""

        return abs(candle.close - candle.open)

    def calculate_upper_wick(self, candle: Candle) -> float:
        """Calculates the upper wick length."""

        return candle.high - max(candle.open, candle.close)

    def calculate_lower_wick(self, candle: Candle) -> float:
        """Calculates the lower wick length."""

        return min(candle.open, candle.close) - candle.low

    def calculate_range(self, candle: Candle) -> float:
        """Calculates the total candle range (high - low)."""

        return candle.high - candle.low

    def calculate_midpoint(self, candle: Candle) -> float:
        """Calculates the midpoint of the candle's high-low range."""

        return (candle.high + candle.low) / 2

    def _percentage_of_range(self, value: float, candle_range: float) -> float:
        """Returns `value` as a percentage of `candle_range`, or 0 if the
        range is zero."""

        if candle_range == 0:
            return 0.0

        return (value / candle_range) * 100

    def analyze(self, candle: Candle) -> CandleMetrics:
        """Performs a complete analysis of a single candle.

        Args:
            candle: The candle to analyze.

        Returns:
            A CandleMetrics instance with every derived metric.

        Raises:
            ValueError: If the candle's OHLC prices are not physically
                possible (see `validate`).
        """

        self.validate(candle)

        body = self.calculate_body(candle)
        upper_wick = self.calculate_upper_wick(candle)
        lower_wick = self.calculate_lower_wick(candle)
        candle_range = self.calculate_range(candle)

        ratio = 0.0 if candle_range == 0 else body / candle_range

        return CandleMetrics(
            bullish=self.is_bullish(candle),
            bearish=self.is_bearish(candle),
            doji=self.is_doji(candle),
            body=body,
            upper_wick=upper_wick,
            lower_wick=lower_wick,
            range=candle_range,
            body_pct=self._percentage_of_range(body, candle_range),
            upper_wick_pct=self._percentage_of_range(upper_wick, candle_range),
            lower_wick_pct=self._percentage_of_range(lower_wick, candle_range),
            midpoint=self.calculate_midpoint(candle),
            body_ratio=ratio,
            is_directional=is_directional(candle, self.config.body_ratio_threshold),
        )
