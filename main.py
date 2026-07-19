"""Demo: runs the full ICT scanner pipeline over a hand-crafted candle series.

The series is built deterministically to contain, in order: a clean uptrend
with fractal swings, an equal-highs liquidity cluster, a sweep of that
cluster, a displacement leg that leaves a Fair Value Gap and an order block,
and a retrace back into the zone. Stdlib only -- no third-party dependencies.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from scanner import Candle, ScannerPipeline


def _bar(open_price: float, close_price: float, upper_wick: float = 0.0002, lower_wick: float = 0.0002):
    """Builds an (o, h, l, c) tuple that is always a valid candle: high is
    the higher of open/close plus a positive wick, low is the lower of
    open/close minus a positive wick.
    """

    body_top = max(open_price, close_price)
    body_bottom = min(open_price, close_price)
    return (open_price, body_top + upper_wick, body_bottom - lower_wick, close_price)


def build_demo_candles() -> list:
    """Builds a reproducible ~200-candle series exercising every stage of
    the pipeline: swings, structure, BOS/CHoCH, liquidity (equal highs +
    sweep), displacement, FVG, and an order block leading into a setup.
    """

    ohlc = []

    # Phase 1: a clean uptrend as an explicit zigzag of impulse/pullback
    # legs. Each leg is 5 candles (2 rising, a peak/trough with an
    # exaggerated wick, 2 falling/rising back) so the turning candle is
    # unambiguously the local extreme under a swing_lookback=2 fractal --
    # no tied highs/lows at the turn.
    price = 1.2000
    for leg in range(6):
        # Rise into the peak.
        for step in (0.0008, 0.0012):
            close = price + step
            ohlc.append(_bar(price, close, upper_wick=0.0001, lower_wick=0.0001))
            price = close
        # Peak candle: a small up-close with a pronounced upper wick, so its
        # high clears every neighbor within the lookback window.
        close = price + 0.0003
        ohlc.append(_bar(price, close, upper_wick=0.0015, lower_wick=0.0001))
        price = close
        # Fall away from the peak.
        for step in (0.0008, 0.0006):
            close = price - step
            ohlc.append(_bar(price, close, upper_wick=0.0001, lower_wick=0.0001))
            price = close
        # Trough candle: a small down-close with a pronounced lower wick, so
        # its low clears every neighbor within the lookback window, and it
        # sits above the previous leg's trough (higher low).
        close = price - 0.0003
        ohlc.append(_bar(price, close, upper_wick=0.0001, lower_wick=0.0015))
        price = close
        # Rise back before the next leg's impulse, keeping the trend intact.
        for step in (0.0006, 0.0004):
            close = price + step
            ohlc.append(_bar(price, close, upper_wick=0.0001, lower_wick=0.0001))
            price = close

    # Phase 2: two near-equal swing highs (equal-highs liquidity cluster).
    level = price + 0.0050
    ohlc.append(_bar(price, price + 0.0005))
    price = price + 0.0005
    ohlc.append(_bar(price, level, upper_wick=0.0002, lower_wick=0.0003))  # swing high #1
    price = level
    ohlc.append(_bar(price, price - 0.0025))
    price = price - 0.0025
    ohlc.append(_bar(price, price - 0.0005))
    price = price - 0.0005
    ohlc.append(_bar(price, level + 0.0002, upper_wick=0.0002, lower_wick=0.0003))  # swing high #2 (~equal)
    price = level + 0.0002

    # Phase 3: pull back to build a swing low (the future order block
    # candle's context), then sweep the equal-highs level with a wick that
    # closes back below it.
    ohlc.append(_bar(price, price - 0.0030))
    price = price - 0.0030
    ohlc.append(_bar(price, price - 0.0030))
    price = price - 0.0030
    swing_low_open = price
    swing_low_close = price - 0.0010
    ohlc.append(_bar(swing_low_open, swing_low_close, upper_wick=0.0002, lower_wick=0.0040))  # swing low
    price = swing_low_close

    # Bearish OB candle: closes lower, sits just above the swept swing low.
    ob_open = price + 0.0005
    ob_close = price
    ohlc.append(_bar(ob_open, ob_close, upper_wick=0.0002, lower_wick=0.0005))
    ob_low = min(ob_open, ob_close) - 0.0005
    price = ob_close

    # Sweep candle: wicks above the equal-highs level, closes back below it.
    sweep_open = price
    sweep_close = price + 0.0005
    ohlc.append((sweep_open, level + 0.0025, min(sweep_open, sweep_close) - 0.0003, sweep_close))
    price = sweep_close

    # Phase 4: displacement leg up -- strong body, leaves a bullish FVG.
    fvg_a_open = price
    fvg_a_close = fvg_a_open + 0.0004
    ohlc.append(_bar(fvg_a_open, fvg_a_close, upper_wick=0.0002, lower_wick=0.0002))
    fvg_a_high = max(fvg_a_open, fvg_a_close) + 0.0002

    disp_open = fvg_a_close
    disp_close = disp_open + 0.0090  # big displacement body
    ohlc.append(_bar(disp_open, disp_close, upper_wick=0.0005, lower_wick=0.0002))

    fvg_c_open = disp_close
    fvg_c_close = fvg_c_open + 0.0015
    fvg_c_low = fvg_a_high + 0.0010  # stays above candle-1's high -> confirms bullish FVG
    ohlc.append((fvg_c_open, fvg_c_close + 0.0003, fvg_c_low, fvg_c_close))
    price = fvg_c_close

    # Phase 5: continuation, then a retrace back toward the FVG/OB zone.
    for i in range(15):
        step = 0.0012 if i % 3 != 2 else -0.0006
        close = price + step
        ohlc.append(_bar(price, close))
        price = close

    retrace_close = price - 0.0010
    retrace_low = fvg_a_high + 0.0005
    ohlc.append((price, price + 0.0005, retrace_low, retrace_close))
    price = retrace_close

    for i in range(20):
        step = 0.0010 if i % 3 != 2 else -0.0005
        close = price + step
        ohlc.append(_bar(price, close))
        price = close

    t0 = datetime(2024, 1, 1, 8, 0)
    return [
        Candle(timestamp=t0 + timedelta(minutes=i), open=o, high=h, low=l, close=c)
        for i, (o, h, l, c) in enumerate(ohlc)
    ]


def main() -> None:
    candles = build_demo_candles()
    pipeline = ScannerPipeline()
    result = pipeline.run(candles)

    print(f"Candles analyzed: {len(result.candle_metrics)}")
    print()

    print(f"Swings detected: {len(result.swings)}")
    print(f"  highs: {sum(1 for s in result.swings if s.kind.value == 'high')}")
    print(f"  lows:  {sum(1 for s in result.swings if s.kind.value == 'low')}")
    print()

    print(f"Market structure: {result.structure.state.value}")
    print(f"  reason: {result.structure.reason}")
    print()

    print(f"Structure breaks: {len(result.breaks)}")
    for b in result.breaks:
        print(f"  {b.kind.value} ({b.direction.value}) confirmed at index {b.confirm_index}")
    print()

    print(f"Bias: {result.bias.bias.value}")
    print(f"  reason: {result.bias.reason}")
    print(f"  CHoCH warning: {result.bias.choch_warning}")
    print()

    print(f"Liquidity events: {len(result.liquidity)}")
    for kind in ("equal_highs", "equal_lows", "pool", "sweep"):
        count = sum(1 for e in result.liquidity if e.kind.value == kind)
        print(f"  {kind}: {count}")
    print()

    print(f"Fair Value Gaps: {len(result.fvgs)}")
    for grade in ("a", "b", "c", "invalid"):
        count = sum(1 for f in result.fvgs if f.grade.value == grade)
        print(f"  grade {grade}: {count}")
    print()

    print(f"Displacement candles: {len(result.displacements)}")
    print()

    print(f"Order blocks: {len(result.order_blocks)}")
    valid_obs = sum(1 for ob in result.order_blocks if ob.valid)
    print(f"  valid: {valid_obs} / {len(result.order_blocks)}")
    print()

    if result.setup is not None:
        setup = result.setup
        print("Trade setup found:")
        print(f"  direction: {setup.direction.value}")
        print(f"  score: {setup.score:.1f}/100")
        print(f"  entry: {setup.entry:.5f}  stop: {setup.stop:.5f}  target: {setup.target:.5f}")
        print(f"  risk:reward: 1:{setup.rr:.2f}")
        print(f"  entry_kind: {setup.entry_kind.value}")
        print("  score breakdown:")
        for component, value in setup.score_breakdown.items():
            print(f"    {component}: {value:.1f}")
    else:
        print("No trade setup found.")
        print(f"  rejection reason: {result.rejection_reason}")


if __name__ == "__main__":
    main()
