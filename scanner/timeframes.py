"""The multi-timeframe engine: timeframe metadata, the anti-lookahead gate,
and resampling between timeframes.

Responsibility: this module owns everything needed to reason about MORE THAN
ONE candle series at once, safely. `MultiTimeframeData.as_of()` is the single
gate every higher-timeframe lookup in Phase 2 must go through (handoff spec
section 2) -- it is what prevents a 4H bar that hasn't closed yet from leaking
into a decision made on the 15m chart. No detection logic lives here.
"""

from __future__ import annotations

from datetime import date as date_cls
from datetime import datetime, time, timedelta
from enum import Enum
from typing import Dict, List, Optional

try:
    from zoneinfo import ZoneInfo
except ImportError:  # Python 3.8 has no stdlib zoneinfo.
    from backports.zoneinfo import ZoneInfo

from .models import Candle

NY_TZ = ZoneInfo("America/New_York")

# NY wall-clock session boundaries (handoff spec: session-dependent strategy).
_LONDON_START = time(3, 0)
_NY_START = time(8, 0)
_NY_END = time(17, 0)
_ASIA_START = time(18, 0)


class Timeframe(Enum):
    """A candle timeframe, carrying its bar duration and display label."""

    D1 = ("1D", timedelta(days=1))
    H4 = ("4H", timedelta(hours=4))
    H1 = ("1H", timedelta(hours=1))
    M15 = ("15m", timedelta(minutes=15))
    M5 = ("5m", timedelta(minutes=5))
    M1 = ("1m", timedelta(minutes=1))

    def __init__(self, label: str, duration: timedelta):
        self.label = label
        self.duration = duration

    def __lt__(self, other: "Timeframe") -> bool:
        return self.duration < other.duration


def _ensure_ny_aware(candles: List[Candle], tf: Timeframe) -> None:
    """Validates that every candle timestamp is timezone-aware and, if not
    already in America/New_York, convertible to it -- and that the series is
    chronologically sorted with no duplicate timestamps.

    Raises:
        ValueError: On a naive timestamp, an out-of-order series, or a
            duplicate timestamp, naming the offending timeframe.
    """

    prev: Optional[datetime] = None
    for candle in candles:
        ts = candle.timestamp
        if ts.tzinfo is None:
            raise ValueError(
                f"{tf.label}: candle at {ts} has a naive timestamp; "
                "all Phase 2 timestamps must be timezone-aware"
            )
        if prev is not None:
            if ts < prev:
                raise ValueError(f"{tf.label}: candles are not chronologically sorted")
            if ts == prev:
                raise ValueError(f"{tf.label}: duplicate timestamp {ts}")
        prev = ts


class MultiTimeframeData:
    """Holds aligned candle series across multiple timeframes and enforces
    the no-lookahead rule for every cross-timeframe lookup.
    """

    def __init__(self, series: Dict[Timeframe, List[Candle]]):
        """Builds a MultiTimeframeData container.

        Args:
            series: A mapping from Timeframe to its chronologically sorted,
                timezone-aware candle list.

        Raises:
            ValueError: If any series has naive timestamps, is out of order,
                or contains duplicate timestamps.
        """

        for tf, candles in series.items():
            _ensure_ny_aware(candles, tf)

        self._series: Dict[Timeframe, List[Candle]] = dict(series)

    def has(self, tf: Timeframe) -> bool:
        """Returns True if data exists for `tf` (may still be an empty list)."""

        return tf in self._series

    def full_series(self, tf: Timeframe) -> List[Candle]:
        """Returns the complete (unfiltered) series for `tf`.

        Use `as_of` instead for anything that makes a trading decision --
        this method exists for setup/inspection code only.
        """

        return self._series.get(tf, [])

    def as_of(self, tf: Timeframe, t: datetime) -> List[Candle]:
        """Returns only the bars of `tf` that are FULLY CLOSED at or before `t`.

        This is the anti-lookahead gate (handoff spec section 2): a bar
        closes at `bar.timestamp + tf.duration`. A bar is included only when
        that close time is `<= t`. Every higher-timeframe lookup in Phase 2
        must go through this method -- direct indexing into `full_series` for
        a decision is a lookahead bug even if it happens to be correct today.

        Args:
            tf: The timeframe to query.
            t: The evaluation timestamp (must be timezone-aware).

        Returns:
            The closed-bar prefix of the series, in chronological order.

        Raises:
            ValueError: If `t` is naive.
        """

        if t.tzinfo is None:
            raise ValueError("as_of() requires a timezone-aware timestamp")

        candles = self._series.get(tf, [])
        return [c for c in candles if c.timestamp + tf.duration <= t]

    def latest_closed(self, tf: Timeframe, t: datetime) -> Optional[Candle]:
        """Returns the most recently closed bar of `tf` at or before `t`, or
        None if no bar has closed yet."""

        closed = self.as_of(tf, t)
        return closed[-1] if closed else None

    def day_slice(self, tf: Timeframe, day: date_cls) -> List[Candle]:
        """Returns all bars of `tf` whose NY wall-clock date is `day`."""

        return [
            c
            for c in self._series.get(tf, [])
            if c.timestamp.astimezone(NY_TZ).date() == day
        ]

    @staticmethod
    def session_of(t: datetime) -> str:
        """Classifies a timestamp into 'asia', 'london', or 'ny' by NY
        wall-clock time.

        Boundaries (NY time): asia 18:00-02:59, london 03:00-07:59,
        ny 08:00-16:59.

        Args:
            t: A timezone-aware timestamp.

        Returns:
            One of "asia", "london", "ny".

        Raises:
            ValueError: If `t` is naive.
        """

        if t.tzinfo is None:
            raise ValueError("session_of() requires a timezone-aware timestamp")

        wall = t.astimezone(NY_TZ).time()

        if _NY_START <= wall < _NY_END:
            return "ny"
        if _LONDON_START <= wall < _NY_START:
            return "london"
        return "asia"


def resample(candles: List[Candle], target: Timeframe, source: Optional[Timeframe] = None) -> List[Candle]:
    """Aggregates a finer candle series into a coarser target timeframe.

    Buckets are aligned to NY wall-clock boundaries (e.g. 5m buckets start on
    the 5-minute mark, 1D buckets start at NY midnight). Only fully-populated
    trailing buckets are considered complete; an incomplete final bucket is
    dropped so the output never contains a bar that hasn't actually closed in
    the source data.

    Args:
        candles: The source candle series, chronologically sorted and
            timezone-aware.
        target: The timeframe to aggregate into.
        source: The source timeframe, used only to validate that `target` is
            strictly coarser. If omitted, no such check is made.

    Returns:
        The aggregated candle series: open = first open, high = max high,
        low = min low, close = last close, volume = summed volume.

    Raises:
        ValueError: If `source` is given and is not strictly finer than
            `target`, or if any source timestamp is naive.
    """

    if source is not None and not (source.duration < target.duration):
        raise ValueError(
            f"resample source ({source.label}) must be finer than target ({target.label})"
        )

    if not candles:
        return []

    _ensure_ny_aware(candles, target)

    def bucket_start(ts: datetime) -> datetime:
        ny = ts.astimezone(NY_TZ)
        if target == Timeframe.D1:
            aligned = ny.replace(hour=0, minute=0, second=0, microsecond=0)
        elif target == Timeframe.H4:
            aligned_hour = (ny.hour // 4) * 4
            aligned = ny.replace(hour=aligned_hour, minute=0, second=0, microsecond=0)
        elif target == Timeframe.H1:
            aligned = ny.replace(minute=0, second=0, microsecond=0)
        else:
            minutes = target.duration.total_seconds() // 60
            aligned_minute = int((ny.minute // minutes) * minutes)
            aligned = ny.replace(minute=aligned_minute, second=0, microsecond=0)
        return aligned

    buckets: Dict[datetime, List[Candle]] = {}
    order: List[datetime] = []
    for c in candles:
        start = bucket_start(c.timestamp)
        if start not in buckets:
            buckets[start] = []
            order.append(start)
        buckets[start].append(c)

    result: List[Candle] = []
    for i, start in enumerate(order):
        bucket = buckets[start]
        bucket_end = start + target.duration
        is_last = i == len(order) - 1
        last_source_ts = bucket[-1].timestamp

        if is_last and (last_source_ts + timedelta(microseconds=1)) < bucket_end:
            # The final bucket doesn't reach the bucket's close time yet --
            # the source data simply hasn't produced that bar's last tick.
            continue

        result.append(
            Candle(
                timestamp=start,
                open=bucket[0].open,
                high=max(c.high for c in bucket),
                low=min(c.low for c in bucket),
                close=bucket[-1].close,
                volume=sum(c.volume for c in bucket),
            )
        )

    return result
