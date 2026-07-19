"""Module 14 -- runs one trading day through Stages 4-7 of the waterfall and
labels the outcome (handoff spec section 4).

Responsibility: given a day's bias and level, walk that day's M15/M5/M1 bars
in chronological order and decide whether a trade actually happens, using
only bars closed at or before the moment being evaluated:

    AWAIT_TOUCH -> AWAIT_CONFIRM -> AWAIT_DISPLACEMENT -> AWAIT_ENTRY -> FILLED -> DONE

with a KILLED(reason) terminal for every way a day can die without a trade.
At most one SetupRecord is ever produced per day (resolved domain decision 4).
"""

from __future__ import annotations

from datetime import date as date_cls
from datetime import datetime
from typing import List, Optional

from .breaker_detector import BreakerDetector
from .config import ScannerConfig
from .displacement_fvg import DisplacementFvgDetector
from .models import (
    Bias,
    DailyBias,
    Direction,
    Draw,
    DrawKind,
    EntryKind,
    FVGGrade,
    FVGStatus,
    Level,
    LevelKind,
    SetupRecord,
    atr,
    is_directional,
)
from .order_blocks import OrderBlockDetector
from .swing_detector import SwingDetector
from .timeframes import MultiTimeframeData, NY_TZ, Timeframe

_BIAS_TO_DIRECTION = {Bias.BULL: Direction.BULL, Bias.BEAR: Direction.BEAR}


class SetupStateMachine:
    """Runs Stages 4-7 for one day and returns at most one SetupRecord."""

    def __init__(self, config: ScannerConfig = None):
        self.config = config or ScannerConfig()
        self._swing_detector = SwingDetector(self.config)
        self._displacement_detector = DisplacementFvgDetector(self.config)
        self._ob_detector = OrderBlockDetector(self.config)
        self._breaker_detector = BreakerDetector(self.config)

    # -- Stage 4: touch --------------------------------------------------

    def _find_touch(self, m15, direction: Direction, level: Level):
        """Finds the first 15m candle whose WICK reaches the level (decision
        3). A 15m candle that CLOSES through the level first kills the day
        (the level broke before it could be swept and rejected).

        Returns:
            (touch_index, killed_reason) -- exactly one is None.
        """

        for i, candle in enumerate(m15):
            if direction == Direction.BEAR:
                closed_through = candle.close > level.price
                wicked = candle.high >= level.price
            else:
                closed_through = candle.close < level.price
                wicked = candle.low <= level.price

            if closed_through:
                return None, "level_broken"
            if wicked:
                return i, None

        return None, None  # not touched yet within available data

    # -- Stage 5: 15m confirmation ---------------------------------------

    def _find_confirmation(self, m15, touch_index: int, direction: Direction):
        """Finds a body-dominant 15m close in `direction`, single candle or
        a short engulfing sequence, after the touch. Returns
        (confirm_index, confirm_type, confirm_bos) or (None, None, False).
        """

        max_seq = self.config.engulf_max_candles
        threshold = self.config.body_ratio_threshold

        for i in range(touch_index, len(m15)):
            candle = m15[i]
            if is_directional(candle, threshold):
                correct_direction = (
                    candle.close < candle.open if direction == Direction.BEAR else candle.close > candle.open
                )
                if correct_direction:
                    confirm_bos = self._confirms_bos(m15, i, direction)
                    return i, "single", confirm_bos

            # Sequence check: from i to i+seq-1, net move is directional and
            # engulfs the touch candle's body.
            for seq_len in range(2, max_seq + 1):
                end = i + seq_len - 1
                if end >= len(m15):
                    break
                touch_candle = m15[touch_index]
                seq_open = m15[i].open
                seq_close = m15[end].close
                touch_body_top = max(touch_candle.open, touch_candle.close)
                touch_body_bottom = min(touch_candle.open, touch_candle.close)

                if direction == Direction.BEAR:
                    engulfs = seq_close < touch_body_bottom and seq_close < seq_open
                else:
                    engulfs = seq_close > touch_body_top and seq_close > seq_open

                if engulfs:
                    confirm_bos = self._confirms_bos(m15, end, direction)
                    return end, "sequence", confirm_bos

        return None, None, False

    def _confirms_bos(self, m15, index: int, direction: Direction) -> bool:
        """Bonus flag: did the confirmation candle also break a 15m swing in
        `direction`? Never required (resolved domain decision 6), only
        recorded."""

        window = m15[: index + 1]
        swings = self._swing_detector.detect(window)
        wanted_kind = "low" if direction == Direction.BEAR else "high"
        relevant = [s for s in swings if s.kind.value == wanted_kind and s.index < index]
        if not relevant:
            return False
        latest = max(relevant, key=lambda s: s.index)
        candle = m15[index]
        if direction == Direction.BEAR:
            return candle.close < latest.price
        return candle.close > latest.price

    # -- Stage 6: 5m displacement -----------------------------------------

    def _find_displacement_and_zone(self, m5, confirm_time: datetime, direction: Direction):
        """Finds the first 5m displacement after `confirm_time` in
        `direction` that has a discoverable evidence zone (FVG, else order
        block, else breaker), and returns that zone.

        A displacement leg often spans several adjacent candles (the body-
        dominant push, then the candle whose close confirms the resulting
        FVG) -- each may independently qualify as a `Displacement` event, so
        every candidate is tried in order rather than assuming the FIRST
        candidate is the one carrying the zone.
        """

        displacements = self._displacement_detector.detect_displacement(m5)
        confirm_idx_in_m5 = None
        for i, c in enumerate(m5):
            if c.timestamp >= confirm_time:
                confirm_idx_in_m5 = i
                break
        if confirm_idx_in_m5 is None:
            return None

        candidate_displacements = [
            d for d in displacements if d.direction == direction and d.index >= confirm_idx_in_m5
        ]
        if not candidate_displacements:
            return None

        fvgs = self._displacement_detector.detect_fvgs(m5)
        fvgs = self._displacement_detector.update_lifecycle(fvgs, m5)

        for displacement in candidate_displacements:
            matching_fvgs = [f for f in fvgs if f.direction == direction and f.index == displacement.index]
            if matching_fvgs:
                fvg = matching_fvgs[0]
                return {
                    "kind": EntryKind.FVG,
                    "entry": fvg.tip,
                    "displacement": displacement,
                    "grade": fvg.grade,
                    "fvg": fvg,
                }

            swings = self._swing_detector.detect(m5[: displacement.index + 1])
            obs = self._ob_detector.detect(m5, swings, [displacement])
            if obs:
                ob = obs[0]
                entry = ob.bottom if direction == Direction.BULL else ob.top
                return {
                    "kind": EntryKind.ORDER_BLOCK,
                    "entry": entry,
                    "displacement": displacement,
                    "grade": FVGGrade.A if ob.valid else FVGGrade.B,
                    "ob": ob,
                }

            breakers = self._breaker_detector.detect(m5[: displacement.index + 1], swings)
            matching_breakers = [b for b in breakers if b.direction == direction]
            if matching_breakers:
                breaker = matching_breakers[-1]
                entry = breaker.bottom if direction == Direction.BULL else breaker.top
                return {
                    "kind": EntryKind.BREAKER,
                    "entry": entry,
                    "displacement": displacement,
                    "grade": FVGGrade.A if breaker.valid else FVGGrade.B,
                    "breaker": breaker,
                }

        return None

    # -- Stage 7: entry, stop, target --------------------------------------

    def _pick_target(self, direction: Direction, entry: float, draws: List[Draw]) -> Optional[float]:
        """Nearest untaken draw beyond entry, extended to the next if RR <
        min_risk_reward (resolved domain decision 5). Requires the stop to
        be known to test RR, so this returns candidate distances only; the
        caller computes RR with the actual stop."""

        candidates = [d.price for d in draws if not d.taken]
        if direction == Direction.BEAR:
            ahead = sorted([p for p in candidates if p < entry], reverse=True)
        else:
            ahead = sorted([p for p in candidates if p > entry])
        return ahead

    def _in_session(self, t: datetime) -> bool:
        if not self.config.session_filter:
            return True
        wall = t.astimezone(NY_TZ).time()
        return self.config.session_entry_start <= wall <= self.config.session_entry_end

    def run_day(
        self,
        mtf: MultiTimeframeData,
        day: date_cls,
        bias: DailyBias,
        draws: List[Draw],
        level: Level,
        pair: str = "SYNTH",
    ) -> Optional[SetupRecord]:
        """Runs one trading day through Stages 4-7.

        Args:
            mtf: Multi-timeframe data.
            day: The NY calendar date being evaluated.
            bias: The day's DailyBias (must have a direction).
            draws: Untaken draws in the bias direction (see DrawDetector).
            level: The level to watch (see LevelMarker).
            pair: Instrument label for the output row.

        Returns:
            A SetupRecord if the day produced a filled, labeled trade, else
            None (the day was killed at some stage -- no row is emitted for
            a killed day).
        """

        direction = _BIAS_TO_DIRECTION.get(bias.direction)
        if direction is None or level is None:
            return None

        m15 = mtf.day_slice(Timeframe.M15, day)
        m5 = mtf.day_slice(Timeframe.M5, day)
        if not m15 or not m5:
            return None

        # Kill condition: draw already hit before any touch.
        untaken_draws = [d for d in draws if not d.taken]
        if not untaken_draws:
            return None

        touch_index, kill_reason = self._find_touch(m15, direction, level)
        if kill_reason is not None or touch_index is None:
            return None

        touch_candle = m15[touch_index]
        sweep_time = touch_candle.timestamp
        sweep_session = MultiTimeframeData.session_of(sweep_time)

        confirm_index, confirm_type, confirm_bos = self._find_confirmation(m15, touch_index, direction)
        if confirm_index is None:
            return None
        confirm_time = m15[confirm_index].timestamp + Timeframe.M15.duration

        zone = self._find_displacement_and_zone(m5, confirm_time, direction)
        if zone is None:
            return None

        entry_price = zone["entry"]
        displacement = zone["displacement"]

        pre_index = max(0, displacement.index - 1)
        pre_candle = m5[pre_index]
        atr_values_m5 = atr(m5, period=self.config.atr_period)
        atr_at_disp = atr_values_m5[displacement.index]
        padding = self.config.stop_padding_atr * (atr_at_disp or 0.0)

        if direction == Direction.BEAR:
            stop_price = pre_candle.high + padding
        else:
            stop_price = pre_candle.low - padding

        risk = abs(entry_price - stop_price)
        if risk <= 0:
            return None

        candidate_targets = self._pick_target(direction, entry_price, untaken_draws)
        target_price = None
        rr = 0.0
        for candidate in candidate_targets:
            candidate_rr = abs(candidate - entry_price) / risk
            target_price = candidate
            rr = candidate_rr
            if candidate_rr >= self.config.min_risk_reward:
                break

        if target_price is None or rr < self.config.min_risk_reward:
            return None

        # Entry fires on the first 5m bar (at/after the zone forms) whose
        # wick touches entry_price, gated to the session window.
        entry_time = None
        entry_index = None
        for i, candle in enumerate(m5):
            if candle.timestamp <= displacement.timestamp:
                continue
            touched = candle.low <= entry_price <= candle.high
            if not touched:
                continue
            if not self._in_session(candle.timestamp):
                if candle.timestamp.astimezone(NY_TZ).time() > self.config.session_entry_end:
                    return None  # expired
                continue
            entry_time = candle.timestamp
            entry_index = i
            break

        if entry_time is None or entry_index is None:
            return None

        approached_prior_day = any(d.timestamp < touch_candle.timestamp for d in untaken_draws)

        draw_distance_atr = None
        daily = mtf.as_of(Timeframe.D1, touch_candle.timestamp)
        if daily:
            atr_d1 = atr(daily, period=self.config.atr_period)
            last_atr = next((v for v in reversed(atr_d1) if v is not None), None)
            if last_atr:
                draw_distance_atr = abs(target_price - entry_price) / last_atr

        stop_distance_atr = (risk / atr_at_disp) if atr_at_disp else None

        opposing_gap_in_path = self._has_opposing_gap(m5, direction, entry_price, target_price)

        win, r_multiple, bars_held, mfe_after_stop = self._label_outcome(
            m5, entry_index, direction, entry_price, stop_price, target_price, rr
        )

        draw_type = DrawKind.LIQUIDITY
        for d in untaken_draws:
            if d.price == target_price:
                draw_type = d.kind
                break

        return SetupRecord(
            pair=pair,
            date=day,
            bias_direction=bias.direction,
            bias_input_a_daily_directional=bias.input_a_daily_directional,
            bias_input_b_htf_gap_persists=bias.input_b_htf_gap_persists,
            bias_input_c_draw_exists=bias.input_c_draw_exists,
            bias_input_d_invalidation_flip=bias.input_d_invalidation_flip,
            bias_score=bias.bias_score,
            draw_type=draw_type,
            draw_price=target_price,
            draw_distance_atr=draw_distance_atr,
            approached_prior_day=approached_prior_day,
            level_type=level.kind,
            level_tf=level.tf,
            level_price=level.price,
            swept_tip=(level.kind == LevelKind.FVG_TIP),
            sweep_time=sweep_time,
            sweep_session=sweep_session,
            entry_time=entry_time,
            entry_hour=entry_time.astimezone(NY_TZ).hour,
            confirm_type=confirm_type,
            confirm_bos=confirm_bos,
            displacement_type=(
                "both" if displacement.via_fvg and displacement.via_body
                else "fvg" if displacement.via_fvg
                else "body"
            ),
            displacement_strength_atr=(
                displacement.body_ratio / atr_at_disp if atr_at_disp else None
            ),
            displacement_volume_ratio=0.0,
            entry_kind=zone["kind"],
            entry_tf=Timeframe.M5.label,
            entry_price=entry_price,
            stop_price=stop_price,
            stop_distance_atr=stop_distance_atr,
            target_price=target_price,
            rr_available=rr,
            grade=zone["grade"],
            opposing_gap_in_path=opposing_gap_in_path,
            win=win,
            r_multiple=r_multiple,
            bars_held=bars_held,
            mfe_after_stop=mfe_after_stop,
        )

    def _has_opposing_gap(self, m5, direction: Direction, entry: float, target: float) -> bool:
        """An open/partial FVG in the OPPOSITE direction sitting strictly
        between entry and target -- a hazard, never a gate (handoff spec
        section 5)."""

        opposite = Direction.BEAR if direction == Direction.BULL else Direction.BULL
        fvgs = self._displacement_detector.detect_fvgs(m5)
        fvgs = self._displacement_detector.update_lifecycle(fvgs, m5)

        low_bound, high_bound = sorted([entry, target])
        for fvg in fvgs:
            if fvg.direction != opposite or fvg.inverted:
                continue
            if fvg.status not in (FVGStatus.OPEN, FVGStatus.PARTIAL):
                continue
            if fvg.bottom <= high_bound and fvg.top >= low_bound:
                return True
        return False

    def _label_outcome(self, m5, entry_index, direction, entry, stop, target, rr):
        """Walks 5m bars after entry to label win/loss, r_multiple,
        bars_held, and mfe_after_stop. A bar that touches both stop and
        target in the same candle is conservatively labeled a loss."""

        lookahead = self.config.mfe_lookahead_bars

        for offset, candle in enumerate(m5[entry_index + 1 :], start=1):
            if direction == Direction.BEAR:
                hit_stop = candle.high >= stop
                hit_target = candle.low <= target
            else:
                hit_stop = candle.low <= stop
                hit_target = candle.high >= target

            if hit_stop and hit_target:
                mfe = self._mfe_after_stop(
                    m5, entry_index + offset, direction, target, lookahead
                )
                return False, -1.0, offset, mfe

            if hit_stop:
                mfe = self._mfe_after_stop(
                    m5, entry_index + offset, direction, target, lookahead
                )
                return False, -1.0, offset, mfe

            if hit_target:
                return True, rr, offset, None

        return None, None, None, None

    def _mfe_after_stop(self, m5, stop_index, direction, target, lookahead) -> bool:
        for candle in m5[stop_index + 1 : stop_index + 1 + lookahead]:
            if direction == Direction.BEAR and candle.low <= target:
                return True
            if direction == Direction.BULL and candle.high >= target:
                return True
        return False
