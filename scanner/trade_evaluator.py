"""Module 9 -- assembles, scores, and prices a complete trade setup.

Responsibility: combine every upstream module's output into a single scored,
priced TradeSetup, or reject outright when the setup is incomplete or weak.
Rules find the setup; this module scores and prices what the rules found --
it does not invent new detection logic (handoff spec framing: "rules find
the setup, model learns the odds" -- this module is still "the rules" side).

Per the resolved domain decision, at most one TradeSetup is ever emitted per
`evaluate()` call: when multiple entry zones qualify, the highest-scoring one
wins and the rest are noted in `reasons`.
"""

from __future__ import annotations

from typing import List, Optional

from .config import ScannerConfig
from .models import (
    Bias,
    BiasResult,
    Direction,
    Displacement,
    Draw,
    EntryKind,
    FVG,
    FVGGrade,
    FVGStatus,
    LiquidityEvent,
    LiquidityType,
    OrderBlock,
    StructureBreak,
    BreakType,
    StructureState,
    TradeSetup,
    atr,
)

_BIAS_TO_DIRECTION = {Bias.BULL: Direction.BULL, Bias.BEAR: Direction.BEAR}

_FVG_GRADE_CREDIT = {
    FVGGrade.A: 1.0,
    FVGGrade.B: 0.7,
    FVGGrade.C: 0.4,
    FVGGrade.INVALID: 0.0,
}


class _Candidate:
    """An internal, not-yet-scored entry-zone candidate."""

    def __init__(self, entry_kind: EntryKind, entry: float, source_top: float, source_bottom: float,
                 fvg: Optional[FVG] = None, order_block: Optional[OrderBlock] = None):
        self.entry_kind = entry_kind
        self.entry = entry
        self.source_top = source_top
        self.source_bottom = source_bottom
        self.fvg = fvg
        self.order_block = order_block


class TradeSetupEvaluator:
    """Assembles, scores, and prices a complete ICT trade setup."""

    def __init__(self, config: ScannerConfig = None):
        self.config = config or ScannerConfig()
        self.last_rejection: Optional[str] = None

    def _reject(self, reason: str) -> None:
        self.last_rejection = reason

    def _candidates_for_direction(
        self,
        direction: Direction,
        fvgs: List[FVG],
        order_blocks: List[OrderBlock],
    ) -> List[_Candidate]:
        """Builds entry-zone candidates in the bias direction from valid
        order blocks and open/inverted FVGs."""

        candidates: List[_Candidate] = []

        for ob in order_blocks:
            if ob.direction != direction or not ob.valid:
                continue
            entry = ob.bottom if direction == Direction.BULL else ob.top
            candidates.append(
                _Candidate(
                    entry_kind=EntryKind.ORDER_BLOCK,
                    entry=entry,
                    source_top=ob.top,
                    source_bottom=ob.bottom,
                    order_block=ob,
                )
            )

        for fvg in fvgs:
            usable = fvg.status in (FVGStatus.OPEN, FVGStatus.PARTIAL) or fvg.inverted
            if not usable:
                continue
            # An inverted gap now acts as a level in the opposite direction.
            effective_direction = (
                (Direction.BEAR if fvg.direction == Direction.BULL else Direction.BULL)
                if fvg.inverted
                else fvg.direction
            )
            if effective_direction != direction:
                continue

            entry = fvg.bottom if direction == Direction.BULL else fvg.top
            kind = EntryKind.INVERSION if fvg.inverted else EntryKind.FVG
            candidates.append(
                _Candidate(
                    entry_kind=kind,
                    entry=entry,
                    source_top=fvg.top,
                    source_bottom=fvg.bottom,
                    fvg=fvg,
                )
            )

        return candidates

    def _nearest_liquidity_target(
        self,
        direction: Direction,
        entry: float,
        liquidity: List[LiquidityEvent],
    ) -> Optional[float]:
        """Finds the nearest liquidity price beyond `entry` in `direction`."""

        candidates = [
            e.price
            for e in liquidity
            if e.kind in (LiquidityType.EQUAL_HIGHS, LiquidityType.EQUAL_LOWS, LiquidityType.POOL)
        ]

        if direction == Direction.BULL:
            ahead = [p for p in candidates if p > entry]
            return min(ahead) if ahead else None

        ahead = [p for p in candidates if p < entry]
        return max(ahead) if ahead else None

    def _draw_based_target(
        self,
        direction: Direction,
        entry: float,
        risk: float,
        draws: List[Draw],
    ) -> Optional[float]:
        """Picks the nearest untaken draw beyond `entry`, extending to the
        next untaken draw if the nearest underpays `min_risk_reward`
        (resolved domain decision 5). Returns None if no draw qualifies at
        all, letting the caller fall back to liquidity-cluster targeting."""

        candidates = [d.price for d in draws if not d.taken]
        if direction == Direction.BULL:
            ahead = sorted(p for p in candidates if p > entry)
        else:
            ahead = sorted((p for p in candidates if p < entry), reverse=True)

        if not ahead:
            return None

        for price in ahead:
            if risk > 0 and abs(price - entry) / risk >= self.config.min_risk_reward:
                return price

        # Nothing reaches the minimum RR -- return the farthest candidate so
        # the caller's RR check can reject the setup with the real number.
        return ahead[-1]

    def _has_opposing_gap_in_path(
        self,
        direction: Direction,
        entry: float,
        target: float,
        fvgs: List[FVG],
    ) -> bool:
        """Hazard flag: an open/partial FVG in the OPPOSITE direction sitting
        strictly between entry and target. Never gates a setup -- only
        recorded (handoff spec section 5)."""

        opposite = Direction.BEAR if direction == Direction.BULL else Direction.BULL
        low_bound, high_bound = sorted([entry, target])

        for fvg in fvgs:
            if fvg.direction != opposite or fvg.inverted:
                continue
            if fvg.status not in (FVGStatus.OPEN, FVGStatus.PARTIAL):
                continue
            if fvg.bottom <= high_bound and fvg.top >= low_bound:
                return True
        return False

    def _stop_price(
        self,
        direction: Direction,
        displacement: Displacement,
        candles,
        atr_values,
    ) -> float:
        """Prices the stop at the extreme immediately before the
        displacement, padded by `config.stop_padding_atr` * ATR."""

        pre_index = max(0, displacement.index - 1)
        pre_candle = candles[pre_index]
        atr_value = atr_values[displacement.index] or 0.0
        padding = self.config.stop_padding_atr * atr_value

        if direction == Direction.BULL:
            return pre_candle.low - padding
        return pre_candle.high + padding

    def _score_candidate(
        self,
        direction: Direction,
        bias: BiasResult,
        breaks: List[StructureBreak],
        liquidity: List[LiquidityEvent],
        displacement: Displacement,
        candidate: _Candidate,
    ) -> tuple:
        """Scores one candidate 0-100 against `config.score_weights`.

        Returns:
            A tuple `(score, breakdown_dict)`.
        """

        weights = self.config.score_weights
        breakdown = {}

        bias_direction = _BIAS_TO_DIRECTION.get(bias.bias)
        if bias_direction == direction:
            breakdown["bias_alignment"] = weights["bias_alignment"] * (
                0.5 if bias.choch_warning else 1.0
            )
        else:
            breakdown["bias_alignment"] = 0.0

        latest_break = breaks[-1] if breaks else None
        if (
            latest_break is not None
            and latest_break.kind == BreakType.BOS
            and latest_break.direction == direction
        ):
            breakdown["structure_break"] = weights["structure_break"]
        else:
            breakdown["structure_break"] = 0.0

        opposite = Direction.BEAR if direction == Direction.BULL else Direction.BULL
        sweep_before = any(
            e.kind == LiquidityType.SWEEP
            and e.direction == opposite
            and e.index <= displacement.index
            for e in liquidity
        )
        breakdown["liquidity_sweep"] = weights["liquidity_sweep"] if sweep_before else 0.0

        if displacement.direction == direction:
            if displacement.via_fvg and displacement.via_body:
                breakdown["displacement"] = weights["displacement"]
            elif displacement.via_fvg or displacement.via_body:
                breakdown["displacement"] = weights["displacement"] * 0.7
            else:
                breakdown["displacement"] = 0.0
        else:
            breakdown["displacement"] = 0.0

        if candidate.fvg is not None:
            grade = candidate.fvg.grade if not candidate.fvg.inverted else FVGGrade.A
            breakdown["fvg_entry"] = weights["fvg_entry"] * _FVG_GRADE_CREDIT[grade]
        elif candidate.order_block is not None and candidate.order_block.overlaps_fvg:
            breakdown["fvg_entry"] = weights["fvg_entry"] * _FVG_GRADE_CREDIT[FVGGrade.B]
        else:
            breakdown["fvg_entry"] = 0.0

        if candidate.order_block is not None and candidate.order_block.valid:
            breakdown["ob_confluence"] = weights["ob_confluence"]
        elif candidate.fvg is not None:
            # An FVG candidate can still carry partial OB confluence credit
            # if the underlying displacement produced no separate OB check
            # here; default to zero since no OB was supplied for this entry.
            breakdown["ob_confluence"] = 0.0
        else:
            breakdown["ob_confluence"] = 0.0

        score = sum(breakdown.values())
        return score, breakdown

    def evaluate(
        self,
        candles,
        bias: BiasResult,
        structure: StructureState,
        breaks: List[StructureBreak],
        liquidity: List[LiquidityEvent],
        fvgs: List[FVG],
        displacements: List[Displacement],
        order_blocks: List[OrderBlock],
        draws: Optional[List[Draw]] = None,
    ) -> Optional[TradeSetup]:
        """Assembles, scores, and prices a complete trade setup.

        Args:
            candles: The full candle series.
            bias: The combined bias result (Module 5 output).
            structure: The current market structure (Module 3 output; used
                for context/logging, the decision itself runs off `bias`).
            breaks: Confirmed structure breaks (Module 4 output).
            liquidity: Liquidity events (Module 6 output).
            fvgs: Fair Value Gaps with lifecycle applied (Module 7 output).
            displacements: Displacement events (Module 7 output).
            order_blocks: Order blocks (Module 8 output).
            draws: Optional untaken draws (see `DrawDetector`). When
                provided, targeting uses the nearest untaken draw beyond
                entry, extending to the next if RR underpays
                `config.min_risk_reward` (resolved domain decision 5).
                When None, targeting falls back to the Phase 1
                liquidity-cluster behavior.

        Returns:
            The single highest-scoring TradeSetup that clears
            `config.min_setup_score` and `config.min_risk_reward`, or None
            if no candidate qualifies. Rejection reasons are recorded on
            `self.last_rejection`.

        Raises:
            ValueError: If candles is empty.
        """

        if not candles:
            raise ValueError("candles must not be empty")

        self.last_rejection = None

        direction = _BIAS_TO_DIRECTION.get(bias.bias)
        if direction is None:
            self._reject("bias is neutral: no direction to trade")
            return None

        direction_displacements = [d for d in displacements if d.direction == direction]
        if not direction_displacements:
            self._reject(f"no displacement in bias direction ({direction.value})")
            return None

        candidates = self._candidates_for_direction(direction, fvgs, order_blocks)
        if not candidates:
            self._reject(
                f"no valid order block or open/inverted FVG in bias direction ({direction.value})"
            )
            return None

        atr_values = atr(candles, period=self.config.atr_period)
        latest_displacement = direction_displacements[-1]

        scored = []
        for candidate in candidates:
            score, breakdown = self._score_candidate(
                direction, bias, breaks, liquidity, latest_displacement, candidate
            )
            scored.append((score, breakdown, candidate))

        scored.sort(key=lambda item: item[0], reverse=True)

        for score, breakdown, candidate in scored:
            entry = candidate.entry
            stop = self._stop_price(direction, latest_displacement, candles, atr_values)

            if direction == Direction.BULL and stop >= entry:
                continue
            if direction == Direction.BEAR and stop <= entry:
                continue

            risk = abs(entry - stop)

            target = None
            if draws:
                target = self._draw_based_target(direction, entry, risk, draws)
            if target is None:
                target = self._nearest_liquidity_target(direction, entry, liquidity)
            if target is None:
                target = entry + self.config.min_risk_reward * risk if direction == Direction.BULL \
                    else entry - self.config.min_risk_reward * risk

            rr = abs(target - entry) / risk if risk > 0 else 0.0

            if rr < self.config.min_risk_reward:
                continue

            if score < self.config.min_setup_score:
                continue

            atr_value = atr_values[latest_displacement.index]
            stop_distance_atr = (risk / atr_value) if atr_value else None

            opposing_gap = self._has_opposing_gap_in_path(direction, entry, target, fvgs)

            runners_up = len(scored) - 1
            reasons = (
                f"direction={direction.value}",
                f"entry_kind={candidate.entry_kind.value}",
                bias.reason,
                f"{runners_up} other candidate(s) considered, highest score selected",
            )

            return TradeSetup(
                direction=direction,
                score=score,
                score_breakdown=breakdown,
                entry=entry,
                stop=stop,
                target=target,
                rr=rr,
                entry_kind=candidate.entry_kind,
                stop_distance_atr=stop_distance_atr,
                timestamp=candles[-1].timestamp,
                reasons=reasons,
                opposing_gap_in_path=opposing_gap,
            )

        self._reject("no candidate cleared minimum score/RR thresholds")
        return None
