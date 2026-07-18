from scanner.candle_analyzer import CandleAnalyzer

analyzer = CandleAnalyzer()

candle = analyzer.analyze_candle(
    open_price=1.2000,
    high_price=1.2080,
    low_price=1.1980,
    close_price=1.2060,
)

for key, value in candle.items():
    print(f"{key}: {value}")