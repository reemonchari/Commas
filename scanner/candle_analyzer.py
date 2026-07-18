from typing import Dict


class CandleAnalyzer:
    """
    Analyzes a single forex candle using OHLC data.
    """

    def __init__(self):
        pass

    def validate_prices(
        self,
        open_price: float,
        high_price: float,
        low_price: float,
        close_price: float,
    ) -> None:
        """
        Validates that OHLC prices represent a valid candle.
        """

        if high_price < max(open_price, close_price):
            raise ValueError(
                "High price cannot be lower than the candle body."
            )

        if low_price > min(open_price, close_price):
            raise ValueError(
                "Low price cannot be higher than the candle body."
            )

        if high_price < low_price:
            raise ValueError(
                "High price cannot be lower than low price."
            )

    def is_bullish(
        self,
        open_price: float,
        close_price: float,
    ) -> bool:
        """
        Returns True if the candle is bullish.
        """

        return close_price > open_price

    def is_bearish(
        self,
        open_price: float,
        close_price: float,
    ) -> bool:
        """
        Returns True if the candle is bearish.
        """

        return close_price < open_price

    def is_doji(
        self,
        open_price: float,
        close_price: float,
    ) -> bool:
        """
        Returns True if the candle is a Doji.
        """

        return open_price == close_price

    def calculate_body(
        self,
        open_price: float,
        close_price: float,
    ) -> float:
        """
        Calculates the candle body size.
        """

        return abs(close_price - open_price)

    def calculate_upper_wick(
        self,
        high_price: float,
        open_price: float,
        close_price: float,
    ) -> float:
        """
        Calculates the upper wick.
        """

        return high_price - max(open_price, close_price)

    def calculate_lower_wick(
        self,
        low_price: float,
        open_price: float,
        close_price: float,
    ) -> float:
        """
        Calculates the lower wick.
        """

        return min(open_price, close_price) - low_price

    def calculate_range(
        self,
        high_price: float,
        low_price: float,
    ) -> float:
        """
        Calculates the total candle range.
        """

        return high_price - low_price

    def body_percentage(
        self,
        body: float,
        candle_range: float,
    ) -> float:
        """
        Returns the percentage of the candle occupied by the body.
        """

        if candle_range == 0:
            return 0

        return (body / candle_range) * 100

    def analyze_candle(
        self,
        open_price: float,
        high_price: float,
        low_price: float,
        close_price: float,
    ) -> Dict:
        """
        Performs a complete candle analysis.
        """

        self.validate_prices(
            open_price,
            high_price,
            low_price,
            close_price,
        )

        bullish = self.is_bullish(
            open_price,
            close_price,
        )

        bearish = self.is_bearish(
            open_price,
            close_price,
        )

        doji = self.is_doji(
            open_price,
            close_price,
        )

        body = self.calculate_body(
            open_price,
            close_price,
        )

        upper_wick = self.calculate_upper_wick(
            high_price,
            open_price,
            close_price,
        )

        lower_wick = self.calculate_lower_wick(
            low_price,
            open_price,
            close_price,
        )

        candle_range = self.calculate_range(
            high_price,
            low_price,
        )

        body_pct = self.body_percentage(
            body,
            candle_range,
        )

        return {
            "bullish": bullish,
            "bearish": bearish,
            "doji": doji,
            "body": body,
            "upper_wick": upper_wick,
            "lower_wick": lower_wick,
            "range": candle_range,
            "body_percentage": body_pct,
        }