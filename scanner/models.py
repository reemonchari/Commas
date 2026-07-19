"""Shared data model and pure-arithmetic helpers used by every scanner module.

This module owns the types that flow between pipeline stages (Candle, Swing,
FVG, OrderBlock, TradeSetup, ...) and the small set of stateless calculations
(ATR, body ratio, directional test) that more than one module needs. No
detection logic lives here -- only shapes and arithmetic every detector shares.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from datetime import date as date_cls
from datetime import datetime
from enum import Enum
from typing import Optional, Sequence

# NOTE: models.py is foundational and must not import scanner.timeframes (that
# module imports Candle from here -- importing Timeframe back would create a
# cycle). Any dataclass field that names a timeframe stores its `.label`
# string (e.g. "4H", "15m") rather than the Timeframe enum itself.


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class Direction(str, Enum):
    """A trading direction."""

    BULL = "bull"
    BEAR = "bear"


class Bias(str, Enum):
    """A bias outcome, direction plus the neutral case."""

    BULL = "bull"
    BEAR = "bear"
    NEUTRAL = "neutral"


class SwingType(str, Enum):
    """Whether a swing point is a high or a low."""

    HIGH = "high"
    LOW = "low"


class MarketStructure(str, Enum):
    """Overall structure classification."""

    BULLISH = "bullish"
    BEARISH = "bearish"
    SIDEWAYS = "sideways"
    UNKNOWN = "unknown"


class BreakType(str, Enum):
    """Break of Structure vs Change of Character."""

    BOS = "bos"
    CHOCH = "choch"


class LiquidityType(str, Enum):
    """Kind of liquidity event."""

    EQUAL_HIGHS = "equal_highs"
    EQUAL_LOWS = "equal_lows"
    POOL = "pool"
    SWEEP = "sweep"


class FVGStatus(str, Enum):
    """Lifecycle status of a Fair Value Gap."""

    OPEN = "open"
    PARTIAL = "partial"
    FILLED = "filled"
    INVALIDATED = "invalidated"


class FVGGrade(str, Enum):
    """Respect grade of a Fair Value Gap (handoff spec section 3.2)."""

    A = "a"
    B = "b"
    C = "c"
    INVALID = "invalid"


class EntryKind(str, Enum):
    """What kind of zone a trade setup enters from."""

    ORDER_BLOCK = "order_block"
    FVG = "fvg"
    INVERSION = "inversion"
    BREAKER = "breaker"


class DrawKind(str, Enum):
    """What kind of price target a draw represents (handoff spec Stage 2)."""

    LIQUIDITY = "liquidity"
    FVG = "fvg"


class LevelKind(str, Enum):
    """What kind of level price must touch before the move (Stage 3)."""

    FVG_TIP = "fvg_tip"
    SWING = "swing"
    INVERSION = "inversion"


def _to_dict(obj) -> dict:
    """Flatten a dataclass to a JSON-safe dict.

    Nested dataclasses are recursively flattened; enums become their `.value`;
    tuples/lists of dataclasses become tuples of flattened dicts.
    """

    out = {}
    for f in fields(obj):
        value = getattr(obj, f.name)
        out[f.name] = _flatten_value(value)
    return out


def _flatten_value(value):
    if hasattr(value, "__dataclass_fields__"):
        return _to_dict(value)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (tuple, list)):
        return tuple(_flatten_value(v) for v in value)
    if isinstance(value, datetime):
        return value.isoformat()
    return value


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Candle:
    """A single OHLC price bar."""

    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0

    def to_dict(self) -> dict:
        return _to_dict(self)


@dataclass(frozen=True)
class CandleMetrics:
    """Output of Module 1 -- all derived metrics for one candle."""

    bullish: bool
    bearish: bool
    doji: bool
    body: float
    upper_wick: float
    lower_wick: float
    range: float
    body_pct: float
    upper_wick_pct: float
    lower_wick_pct: float
    midpoint: float
    body_ratio: float
    is_directional: bool

    def to_dict(self) -> dict:
        return _to_dict(self)


@dataclass(frozen=True)
class Swing:
    """A confirmed swing high or low."""

    index: int
    timestamp: datetime
    price: float
    kind: SwingType

    def to_dict(self) -> dict:
        return _to_dict(self)


@dataclass(frozen=True)
class StructureState:
    """Output of Module 3 -- the current market structure classification."""

    state: MarketStructure
    reason: str
    swings_used: tuple = field(default_factory=tuple)

    def to_dict(self) -> dict:
        return _to_dict(self)


@dataclass(frozen=True)
class StructureBreak:
    """A confirmed Break of Structure or Change of Character."""

    kind: BreakType
    direction: Direction
    broken_swing: Swing
    confirm_index: int
    confirm_timestamp: datetime
    confirm_close: float

    def to_dict(self) -> dict:
        return _to_dict(self)


@dataclass(frozen=True)
class BiasResult:
    """Output of Module 5 -- the combined structure+break bias."""

    bias: Bias
    reason: str
    choch_warning: bool = False

    def to_dict(self) -> dict:
        return _to_dict(self)


@dataclass(frozen=True)
class LiquidityEvent:
    """A detected liquidity condition: equal levels, a pool, or a sweep."""

    kind: LiquidityType
    price: float
    direction: Direction
    index: int
    timestamp: datetime
    swings: tuple = field(default_factory=tuple)

    def to_dict(self) -> dict:
        return _to_dict(self)


@dataclass(frozen=True)
class FVG:
    """A Fair Value Gap and its lifecycle state."""

    direction: Direction
    top: float
    bottom: float
    midpoint: float
    size: float
    index: int
    timestamp: datetime
    status: FVGStatus = FVGStatus.OPEN
    grade: FVGGrade = FVGGrade.A
    inverted: bool = False

    @property
    def tip(self) -> float:
        """The entry-side edge of the gap -- the price a retrace must touch.

        For a bearish FVG this is the `bottom`: the high that gets swept from
        below on a lower timeframe before price drops into the gap (the
        domain insight "the tip of a 4H FVG IS a swing high on the 15m
        chart", handoff spec section 3.3/Stage 3). For a bullish FVG this is
        the `top`, the mirror case.
        """

        return self.bottom if self.direction == Direction.BEAR else self.top

    def to_dict(self) -> dict:
        return _to_dict(self)


@dataclass(frozen=True)
class Displacement:
    """A displacement (strong directional push) candle."""

    index: int
    timestamp: datetime
    direction: Direction
    via_fvg: bool
    via_body: bool
    body_ratio: float
    body_vs_avg: Optional[float]

    def to_dict(self) -> dict:
        return _to_dict(self)


@dataclass(frozen=True)
class OrderBlock:
    """An ICT order block zone."""

    direction: Direction
    top: float
    bottom: float
    index: int
    timestamp: datetime
    valid: bool
    displacement_index: int
    aligned_with_bias: Optional[bool] = None
    overlaps_fvg: bool = False

    def to_dict(self) -> dict:
        return _to_dict(self)


@dataclass(frozen=True)
class TradeSetup:
    """Output of Module 9 -- a fully scored, priced trade setup."""

    direction: Direction
    score: float
    score_breakdown: dict
    entry: float
    stop: float
    target: float
    rr: float
    entry_kind: EntryKind
    stop_distance_atr: Optional[float]
    timestamp: datetime
    reasons: tuple = field(default_factory=tuple)
    opposing_gap_in_path: bool = False

    def to_dict(self) -> dict:
        out = _to_dict(self)
        out["score_breakdown"] = dict(self.score_breakdown)
        return out


# ---------------------------------------------------------------------------
# Phase 2 dataclasses -- the multi-timeframe waterfall
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DailyBias:
    """Output of the daily bias engine (handoff spec section 4, Stage 1).

    Per the resolved domain decision, `direction` is only set when ALL FOUR
    inputs fire (a strict AND); the four flags and `bias_score` are always
    recorded individually regardless, so a future ablation study can judge
    each input's contribution independently of the live AND gate.
    """

    date: date_cls
    direction: Optional[Direction]
    input_a_daily_directional: bool
    input_b_htf_gap_persists: bool
    input_c_draw_exists: bool
    input_d_invalidation_flip: bool
    bias_score: int
    reason: str

    def to_dict(self) -> dict:
        return _to_dict(self)


@dataclass(frozen=True)
class Draw:
    """An untaken price target (handoff spec Stage 2)."""

    price: float
    kind: DrawKind
    tf: str
    timestamp: datetime
    taken: bool = False

    def to_dict(self) -> dict:
        return _to_dict(self)


@dataclass(frozen=True)
class Level:
    """The level price must touch before the anticipated move (Stage 3)."""

    price: float
    kind: LevelKind
    tf: str
    timestamp: datetime

    def to_dict(self) -> dict:
        return _to_dict(self)


@dataclass(frozen=True)
class Breaker:
    """A breaker block: a failed impulse leg whose origin becomes a level in
    the opposite direction (handoff spec section 3.5)."""

    direction: Direction
    top: float
    bottom: float
    index: int
    timestamp: datetime
    valid: bool = True

    def to_dict(self) -> dict:
        return _to_dict(self)


@dataclass(frozen=True)
class SetupRecord:
    """One row of `setups.csv` -- the final output of the Phase 2 waterfall."""

    pair: str
    date: date_cls

    bias_direction: Optional[Direction]
    bias_input_a_daily_directional: bool
    bias_input_b_htf_gap_persists: bool
    bias_input_c_draw_exists: bool
    bias_input_d_invalidation_flip: bool
    bias_score: int

    draw_type: DrawKind
    draw_price: float
    draw_distance_atr: Optional[float]
    approached_prior_day: bool

    level_type: LevelKind
    level_tf: str
    level_price: float
    swept_tip: bool

    sweep_time: datetime
    sweep_session: str
    entry_time: datetime
    entry_hour: int

    confirm_type: str
    confirm_bos: bool
    displacement_type: str
    displacement_strength_atr: Optional[float]
    displacement_volume_ratio: float

    entry_kind: EntryKind
    entry_tf: str
    entry_price: float
    stop_price: float
    stop_distance_atr: Optional[float]
    target_price: float
    rr_available: float
    grade: FVGGrade

    opposing_gap_in_path: bool

    win: Optional[bool]
    r_multiple: Optional[float]
    bars_held: Optional[int]
    mfe_after_stop: Optional[bool]

    def to_dict(self) -> dict:
        return _to_dict(self)


# ---------------------------------------------------------------------------
# Shared pure-arithmetic helpers
# ---------------------------------------------------------------------------


def true_range(candle: Candle, prev_candle: Optional[Candle]) -> float:
    """Computes the True Range of a candle (handoff spec section 3.8).

    Args:
        candle: The candle to compute True Range for.
        prev_candle: The immediately preceding candle, or None if `candle`
            is the first bar in the series.

    Returns:
        The True Range value.
    """

    if prev_candle is None:
        return candle.high - candle.low

    return max(
        candle.high - candle.low,
        abs(candle.high - prev_candle.close),
        abs(candle.low - prev_candle.close),
    )


def atr(candles: Sequence[Candle], period: int = 14) -> list:
    """Computes a rolling Average True Range series.

    Args:
        candles: The candle series, in chronological order.
        period: The rolling window size.

    Returns:
        A list the same length as `candles`, where index `i` holds the ATR
        computed over the trailing `period` True Range values ending at `i`,
        or None where fewer than `period` True Range values are available yet.

    Raises:
        ValueError: If period is not a positive integer.
    """

    if period <= 0:
        raise ValueError("period must be a positive integer")

    trs = [true_range(c, candles[i - 1] if i > 0 else None) for i, c in enumerate(candles)]

    result: list = [None] * len(candles)
    for i in range(len(candles)):
        if i + 1 < period:
            continue
        window = trs[i + 1 - period : i + 1]
        result[i] = sum(window) / period

    return result


def body_ratio(candle: Candle) -> float:
    """Computes the fraction of a candle's range occupied by its body.

    Args:
        candle: The candle to measure.

    Returns:
        `abs(close - open) / (high - low)`, or 0.0 when the candle has zero
        range.
    """

    candle_range = candle.high - candle.low
    if candle_range == 0:
        return 0.0
    return abs(candle.close - candle.open) / candle_range


def is_directional(candle: Candle, threshold: float) -> bool:
    """Tests whether a candle is a genuine directional close vs a rejection wick.

    This is the single shared implementation of the "real move vs rejection"
    test described in the handoff spec section 3.7. All modules that need this
    test (candle metrics, bias, displacement, order blocks, trade evaluation)
    call this function rather than re-deriving it.

    Args:
        candle: The candle to test.
        threshold: The minimum body ratio (0-1) required to call the candle
            directional.

    Returns:
        True if `body_ratio(candle) >= threshold`.
    """

    return body_ratio(candle) >= threshold
