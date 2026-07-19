# ICT Scanner — Module Build Spec (for Claude Code / Sonnet)

**Repo:** `Commas` · **Branch:** `module-development`
**Companion document:** `ICT_HANDOFF_SPEC.md` — the domain source of truth. Where this
file says "see handoff §X", the definition there is authoritative — **except** where
Section 0.1 below overrides it. **Read it before writing any code.**

---

## 0. Mission and current state

Build a modular, OOP, ICT-based forex scanner in `scanner/`. Nine modules transform raw
OHLC candles into scored trade-setup objects ready for ML feature engineering.

Current repo state:

| Path | State |
|---|---|
| `scanner/candle_analyzer.py` | Implemented, but must be **refactored** (see Module 1) |
| `scanner/swing_detector.py` | Empty stub — implement |
| `scanner/market_structure.py` | Empty stub — implement |
| `scanner/bos_choch.py` | Empty stub — implement |
| `scanner/bias_confirmation.py` | Empty stub — implement |
| `scanner/liquidity.py` | Empty stub — implement |
| `scanner/displacement_fvg.py` | Empty stub — implement |
| `scanner/order_blocks.py` | Empty stub — implement |
| `scanner/trade_evaluator.py` | Empty stub — implement |
| `scanner/__init__.py` | Empty — export public classes |
| `main.py` | Rewrite as a demo pipeline (Section 5) |

**Scope of this pass:** modules + shared models/config + pytest suite + synthetic-data
demo pipeline. **Do NOT** download real data, wire up Dukascopy, or build any ML in
this pass. Section 8 records what comes next.

### 0.1 Resolved domain decisions — AUTHORITATIVE

The four open questions in handoff §12 have been answered by the domain expert
(Kiptoo). These rulings are final and override anything in `ICT_HANDOFF_SPEC.md`
that hedges on them:

1. **Bias is a strict AND.** The daily bias direction only fires when **all four**
   bias inputs (A–D, handoff Stage 1) fire. 3-of-4 is not enough — `direction` is
   `None` and there is no trading that day. **Still compute and record all four
   flags and `bias_score` separately** in every output row: the ablation study
   (handoff §7) needs them even though the live gate is AND.
2. **Draw tie-break: liquidity wins.** When both a swing high/low (liquidity) and
   an unfilled HTF FVG qualify as draws, pick the **swing high/low**, regardless of
   which is nearer. Distance only breaks ties **within** a type (nearest wins among
   liquidity draws; nearest wins among FVG draws).
3. **Level touch = wick touch.** A wick reaching into a level counts as the
   touch/sweep — no close inside the level is required. (A **close through** the
   level is still a break/invalidation, never a touch — that distinction stands
   everywhere in the codebase.)
4. **One setup per day.** If price sweeps both a 1H level and a 4H level on the
   same day, that is **one** setup, not two. The one-setup-per-pair-per-day cap in
   the handoff spec is confirmed.

Decisions 1, 2, and 4 bind Phase 2 (Section 8). Decision 3 binds **this pass** —
it is wired into Modules 4, 6, 7, and 8 below.

---

## 1. Global engineering rules

1. **OOP + SRP.** One class per module, one responsibility. Small private helpers over
   long methods. One public orchestration method per class.
2. **Type hints and docstrings everywhere.** Google-style docstrings. Public methods
   document args, returns, and raised exceptions.
3. **DRY.** Shared concepts (candle metrics, ATR, directional test) live in one place
   and are imported — never re-implemented per module.
4. **No lookahead.** A pattern is only confirmed once its confirming candle has
   **closed**. Detectors may only use candles at indices `<= i` when emitting a signal
   at index `i`. Per decision 0.1-3: a **touch/sweep** needs only a wick; anything
   that **breaks or invalidates** needs a close (handoff §2 explains why this
   matters).
5. **Never guess.** When data is insufficient for a determination (too few candles,
   too few swings), return an explicit `UNKNOWN`/`None`-style result with a reason —
   never a fabricated answer.
6. **Config, not magic numbers.** Every threshold comes from `scanner/config.py`
   (Section 4) with the defaults listed there.
7. **Validation and errors.** Each module validates its inputs (empty lists, too-short
   series, invalid candles) and raises `ValueError` with a clear message, or returns an
   explicit insufficient-data result where the spec below says so.
8. **Independently testable.** Every module must be constructible and runnable with
   nothing but a list of `Candle` objects (plus config), with no hidden coupling to the
   other modules except the explicit typed inputs listed below.

---

## 2. Shared foundation (build first)

### 2.1 `scanner/models.py` — frozen dataclasses

All inter-module data flows through these. Use `@dataclass(frozen=True)` and
`Enum`/`Literal` for the categorical fields. Every dataclass gets a `to_dict()` method
(flat, JSON-safe) — that is the ML feature-engineering escape hatch.

```python
Candle:        timestamp: datetime, open: float, high: float, low: float,
               close: float, volume: float = 0.0
CandleMetrics: (output of Module 1 — fields in Module 1 spec)
Swing:         index: int, timestamp: datetime, price: float,
               kind: SwingType  # HIGH | LOW
StructureState: state: MarketStructure enum (BULLISH|BEARISH|SIDEWAYS|UNKNOWN),
               reason: str, swings_used: tuple[Swing, ...]
StructureBreak: kind: BreakType (BOS | CHOCH), direction: Direction (BULL|BEAR),
               broken_swing: Swing, confirm_index: int, confirm_timestamp: datetime,
               confirm_close: float
BiasResult:    bias: Direction | NEUTRAL, reason: str, choch_warning: bool
LiquidityEvent: kind: LiquidityType (EQUAL_HIGHS|EQUAL_LOWS|POOL|SWEEP),
               price: float, direction: Direction, index: int, timestamp: datetime,
               swings: tuple[Swing, ...]
FVG:           direction: Direction, top: float, bottom: float, midpoint: float,
               size: float, index: int, timestamp: datetime,
               status: FVGStatus (OPEN|PARTIAL|FILLED|INVALIDATED),
               grade: FVGGrade (A|B|C|INVALID), inverted: bool
Displacement:  index: int, timestamp: datetime, direction: Direction,
               via_fvg: bool, via_body: bool, body_ratio: float,
               body_vs_avg: float
OrderBlock:    direction: Direction, top: float, bottom: float, index: int,
               timestamp: datetime, valid: bool, displacement_index: int
TradeSetup:    (output of Module 9 — fields in Module 9 spec)
```

Mutable lifecycle state (FVG fill status, OB validity) is handled by the detectors
returning **updated copies** (`dataclasses.replace`), keeping the dataclasses frozen.

### 2.2 Shared helpers (put in `scanner/models.py` or a small `scanner/utils.py`)

- `true_range(candle, prev_candle) -> float` and
  `atr(candles, period=ATR_PERIOD) -> list[float | None]` — handoff §3.8. `None` for
  the warm-up indices. Distances/sizes in outputs are expressed in ATR units wherever
  an `_atr` field appears below.
- `body_ratio(candle) -> float` = `abs(close - open) / (high - low)` (0.0 when
  range is 0).
- `is_directional(candle, threshold) -> bool` — handoff §3.7. This is the single
  shared implementation of the "real directional candle vs rejection wick" test;
  Modules 1, 5, 7, 8, 9 all import it, none redefine it.

### 2.3 `scanner/config.py`

`@dataclass ScannerConfig` with the defaults in Section 4. Every module takes an
optional `config: ScannerConfig = ScannerConfig()` in its constructor.

---

## 3. The nine modules

### Module 1 — `candle_analyzer.py` · `CandleAnalyzer` (REFACTOR)

**Responsibility:** metrics for exactly one candle.

Refactor the existing class:
- Public API becomes `analyze(candle: Candle) -> CandleMetrics`. Internal helpers
  operate on the `Candle` instead of loose floats.
- Keep the existing validation logic (high ≥ body top, low ≤ body bottom,
  high ≥ low) — move it to a `validate(candle)` helper that raises `ValueError`
  for impossible candles.
- `CandleMetrics` fields: `bullish`, `bearish`, `doji`, `body`, `upper_wick`,
  `lower_wick`, `range`, `body_pct`, `upper_wick_pct`, `lower_wick_pct`,
  `midpoint` (= `(high + low) / 2`), `body_ratio`, `is_directional`
  (via the shared helper, threshold `BODY_RATIO_THRESHOLD`).
- Percentages are of total range; when range is 0, all percentages are 0.
- Update `main.py` usage accordingly (Section 5 rewrites it anyway).

### Module 2 — `swing_detector.py` · `SwingDetector`

**Responsibility:** swing highs/lows only.

- `detect(candles: list[Candle]) -> list[Swing]`.
- Fractal definition with configurable `lookback` (candles on each side):
  index `i` is a swing high if `high[i]` is strictly greater than the highs of the
  `lookback` candles on both sides; mirror for lows. `lookback=1` is the 3-candle
  swing; default `SWING_LOOKBACK = 2` (5-candle window, matching handoff §3.4).
- Ties (equal highs within the window) do **not** qualify as swings — they are
  liquidity, Module 6's job.
- The last `lookback` candles can never be confirmed swings (right side not closed
  yet) — this is the no-lookahead rule, not a bug. Fewer than `2*lookback + 1`
  candles → return `[]`.
- Output sorted by index; a candle may be both a swing high and swing low only in
  degenerate data — allow it, don't crash.

### Module 3 — `market_structure.py` · `MarketStructureAnalyzer`

**Responsibility:** classify structure from swings only.

- `analyze(swings: list[Swing]) -> StructureState`.
- Needs ≥ 2 swing highs **and** ≥ 2 swing lows; otherwise `UNKNOWN` with reason
  `"insufficient swings"` — never guess.
- Compare the last two highs and last two lows:
  - HH + HL → `BULLISH`
  - LH + LL → `BEARISH`
  - Mixed (HH+LL or LH+HL) → `SIDEWAYS`
  - Any equality → treat as neither higher nor lower; if that leaves the pattern
    ambiguous, `SIDEWAYS` with a reason stating the equal swings.
- `reason` is human-readable and cites the actual prices, e.g.
  `"HH (1.2080 > 1.2050) and HL (1.2010 > 1.1990)"`. `swings_used` carries the four
  swings compared.

### Module 4 — `bos_choch.py` · `BosChochDetector`

**Responsibility:** structure breaks with close confirmation.

- `detect(candles: list[Candle], swings: list[Swing]) -> list[StructureBreak]`.
- A swing high at price `p` is broken when a later candle **closes** above `p`.
  Wick-only pokes through a swing are **never** breaks (per decision 0.1-3 they are
  touches/sweeps — Module 6's domain). Mirror for lows.
- First close through wins as the confirmation candle; a swing can only be broken
  once.
- Classification requires tracking the prevailing direction as breaks accumulate:
  - **BOS**: break in the same direction as the current internal trend (bullish
    trend breaking a swing high = bullish BOS).
  - **CHoCH**: first break **against** the current trend (bullish trend, close
    below the last confirmed swing low = bearish CHoCH). After a CHoCH the internal
    trend flips; subsequent breaks in the new direction are BOS.
  - Before any trend exists, the first break establishes direction and is labeled
    BOS.
- Store: `broken_swing`, `direction`, `kind`, `confirm_index`,
  `confirm_timestamp`, `confirm_close`.

### Module 5 — `bias_confirmation.py` · `BiasConfirmation`

**Responsibility:** combine structure + breaks into one bias.

- `confirm(structure: StructureState, breaks: list[StructureBreak]) -> BiasResult`.
- Rules (evaluate on the most recent break, if any):
  - Structure `BULLISH` + latest break is bullish BOS → `BULL`.
  - Structure `BEARISH` + latest break is bearish BOS → `BEAR`.
  - Latest break is a CHoCH → **warning, not a flip**: keep the pre-CHoCH bias
    but set `choch_warning=True` and say so in `reason`. Only a subsequent BOS in
    the CHoCH direction confirms the flip (then bias = that direction,
    `choch_warning=False`).
  - Structure `UNKNOWN`/`SIDEWAYS` with no confirming break, or structure and
    breaks contradicting each other → `NEUTRAL` with the contradiction spelled out
    in `reason`.
- `reason` always states which inputs produced the answer.
- Note: this is **intra-timeframe** bias from structure. The four-input **daily**
  bias engine (strict AND, decision 0.1-1) is Phase 2 and builds on top of this —
  do not conflate them.

### Module 6 — `liquidity.py` · `LiquidityDetector`

**Responsibility:** equal highs/lows, pools, sweeps.

- `detect(candles: list[Candle], swings: list[Swing]) -> list[LiquidityEvent]`.
- **Tolerance:** two swing highs are "equal" when
  `abs(p1 - p2) <= EQUAL_LEVEL_TOLERANCE_ATR * atr_at_the_later_swing`. ATR-scaled,
  not fixed pips (handoff §3.8 rationale). If ATR is not yet available (warm-up),
  skip — don't guess.
- **Equal highs/lows** (`EQUAL_HIGHS`/`EQUAL_LOWS`): ≥ 2 swings of the same kind
  within tolerance. `price` = their mean; `swings` = the members.
- **Pool** (`POOL`): ≥ `LIQUIDITY_POOL_MIN_SWINGS` (default 3) equal swings — a
  stronger magnet, emitted in addition to the equal-level event.
- **Sweep** (`SWEEP`) — implements decision 0.1-3 directly: a candle **wicks**
  through a liquidity level (`high > level` for buy-side) — that wick touch alone
  IS the sweep, provided the candle **closes back** on the original side. No close
  inside or beyond the level is required. A candle that **closes** through the
  level is a break (Module 4's domain), not a sweep — emit nothing here.
  `direction` = the side that got swept (`BULL` = buy-side/highs taken),
  `index`/`timestamp` = the sweeping candle.

### Module 7 — `displacement_fvg.py` · `DisplacementFvgDetector`

**Responsibility:** displacement candles + FVG detection + FVG lifecycle.

Definitions come straight from handoff §3.1, §3.2, §3.3, §3.6 — do not invent
alternatives.

- `detect_displacement(candles) -> list[Displacement]`: candle `i` qualifies if
  **either** (a) it completes an FVG (`via_fvg`), or (b)
  `body(i) >= DISPLACEMENT_MULTIPLIER * mean(body, last DISPLACEMENT_AVG_PERIOD candles)`
  (`via_body`; default 1.5 × 20-bar). Record both flags plus `body_ratio` and
  `body_vs_avg`. No BOS requirement — handoff §3.6 is explicit about this.
- `detect_fvgs(candles) -> list[FVG]`: 3-candle model, confirmed only when candle
  `i` closes:
  - Bullish: `high[i-2] < low[i]` → gap `(high[i-2], low[i])`
  - Bearish: `low[i-2] > high[i]` → gap `(high[i], low[i-2])`
  - Store top, bottom, midpoint, size, direction, index, timestamp. Ignore gaps
    smaller than `MIN_FVG_SIZE_ATR` × ATR (default 0 = keep all).
- `update_lifecycle(fvgs, candles) -> list[FVG]`: walk candles after each gap and
  assign status + grade per handoff §3.2. Consistent with decision 0.1-3, wicks
  reach and touch; only closes kill:
  - `OPEN`/grade `A`: midpoint never reached (wick touches count as "reached").
  - `PARTIAL`/grade `B`: traded past midpoint by **wick only**, no close beyond.
  - `PARTIAL`/grade `C`: filled ~75%+ but no candle closed fully through the far
    side.
  - `FILLED`+`INVALIDATED`/grade `INVALID`: a candle **closes** fully through the
    far side. Set `inverted=True` — a dead bullish FVG becomes a bearish level and
    vice versa (handoff §3.3). Keep it in the output; inversions are first-class.
- Orchestration method `analyze(candles)` returning both lists.

### Module 8 — `order_blocks.py` · `OrderBlockDetector`

**Responsibility:** ICT order blocks with displacement confirmation.

- `detect(candles, swings, displacements, fvgs=None, bias=None) -> list[OrderBlock]`
- Definition (handoff §3.4): **bullish OB** = the last **bearish** candle before a
  displacement **up**, where that candle (or the move into it) took out a swing low;
  mirror for bearish. Per decision 0.1-3, "took out" means a **wick** through the
  swing suffices — no close beyond it is required. Concretely: for each
  `Displacement`, walk backwards from its index to find the nearest
  opposite-direction candle; that candle's low/high must have traded through the
  most recent swing (low for bullish, high for bearish) within `OB_SWEEP_LOOKBACK`
  candles. No qualifying displacement → no OB. Zone = the OB candle's full range
  (`top`/`bottom`).
- **Confluence, not hard gates:** if `bias` is provided, mark OBs against bias; if
  `fvgs` provided, note overlap with an FVG in the same direction. Expose these as
  boolean fields or in `to_dict()` — Module 9 scores them; Module 8 does not
  silently drop them.
- **Invalidation:** an OB is `valid=False` once any later candle **closes** beyond
  its far side (below a bullish OB's bottom / above a bearish OB's top). A wick
  through the zone does not invalidate it. Keep invalidated OBs in the list with
  `valid=False`.

### Module 9 — `trade_evaluator.py` · `TradeSetupEvaluator`

**Responsibility:** assemble, score, and price a complete setup.

- `evaluate(candles, bias, structure, breaks, liquidity, fvgs, displacements,
  order_blocks) -> TradeSetup | None`.
- **Hard rejections** (return `None`, with the reason available via a
  `last_rejection: str | None` attribute or logged reason — pick one and document
  it): bias `NEUTRAL`; no valid OB or open/inverted FVG in the bias direction to
  enter from; no displacement in the bias direction; entry zone already invalidated;
  computed RR below `MIN_RISK_REWARD`.
- **Score (0–100)** from `SCORE_WEIGHTS` in config (defaults, must sum to 100):

  | Component | Weight | Fires when |
  |---|---|---|
  | `bias_alignment` | 25 | bias is directional and not under CHoCH warning (CHoCH warning → half credit) |
  | `structure_break` | 15 | latest confirmed break is a BOS in the bias direction |
  | `liquidity_sweep` | 20 | a sweep against the bias direction occurred before the displacement (stop-hunt fuel) |
  | `displacement` | 15 | displacement in bias direction; `via_fvg and via_body` → full, one of them → 70% |
  | `fvg_entry` | 15 | entry zone is/overlaps an FVG, graded A=100% / B=70% / C=40% of weight |
  | `ob_confluence` | 10 | valid OB overlapping the entry zone |

- **Pricing:**
  - Entry: origin edge of the entry zone — OB open-side edge or FVG tip
    (handoff Stage 7: "where it started from").
  - Stop: the extreme immediately before the displacement (swing low below entry
    for longs, swing high above for shorts), padded by `STOP_PADDING_ATR` × ATR.
  - Target: nearest liquidity pool/equal-level in the bias direction beyond entry
    (per decision 0.1-2, a swing-based liquidity target outranks an FVG target
    when both exist); if none, `MIN_RISK_REWARD` × risk from entry.
  - `rr = abs(target - entry) / abs(entry - stop)`; reject if `< MIN_RISK_REWARD`.
- `TradeSetup` fields: `direction`, `score`, `score_breakdown: dict[str, float]`,
  `entry`, `stop`, `target`, `rr`, `entry_kind` (`OB`/`FVG`/`INVERSION`),
  `stop_distance_atr`, `timestamp`, `reasons: tuple[str, ...]`, plus `to_dict()`
  flattening everything (ML-ready — flat scalars only, matching the spirit of the
  handoff §5 schema).
- Setups scoring below `MIN_SETUP_SCORE` (default 60) are rejected, with the score
  in the rejection reason.
- **At most one `TradeSetup` per evaluation call** (decision 0.1-4: one setup per
  day). If multiple entry zones qualify, pick the highest-scoring one and record
  the runners-up count in `reasons` — never emit two setups for the same run.

### `scanner/__init__.py`

Export the nine classes, `ScannerConfig`, and all dataclasses/enums. `__all__`
defined.

### `scanner/pipeline.py` · `ScannerPipeline` (orchestrator)

One class wiring modules 1→9 in order, `run(candles: list[Candle]) ->
PipelineResult` (a dataclass carrying every intermediate output plus the final
`TradeSetup | None`). Each module remains usable standalone; the pipeline is just
composition — no logic of its own beyond passing outputs along.

---

## 4. Config defaults (`scanner/config.py`)

| Name | Default | Used by |
|---|---|---|
| `SWING_LOOKBACK` | 2 | M2 |
| `BODY_RATIO_THRESHOLD` | 0.5 | M1, shared `is_directional` |
| `DISPLACEMENT_MULTIPLIER` | 1.5 | M7 |
| `DISPLACEMENT_AVG_PERIOD` | 20 | M7 |
| `ATR_PERIOD` | 14 | shared |
| `EQUAL_LEVEL_TOLERANCE_ATR` | 0.1 | M6 |
| `LIQUIDITY_POOL_MIN_SWINGS` | 3 | M6 |
| `MIN_FVG_SIZE_ATR` | 0.0 | M7 |
| `OB_SWEEP_LOOKBACK` | 10 | M8 |
| `STOP_PADDING_ATR` | 0.1 | M9 |
| `MIN_RISK_REWARD` | 3.0 | M9 (handoff Stage 7: 1:3 minimum) |
| `MIN_SETUP_SCORE` | 60 | M9 |
| `SCORE_WEIGHTS` | table in Module 9 | M9 (validate sum == 100 at construction) |

---

## 5. Demo pipeline — rewrite `main.py`

- Generate ~200 synthetic candles that deterministically contain: an uptrend with
  clean swings, equal highs, a sweep, a displacement leg leaving an FVG and an OB,
  and a retrace into the zone. Seeded (`random.seed(42)`) or hand-crafted so output
  is reproducible.
- Run `ScannerPipeline.run()`, print each stage's headline output (structure state +
  reason, bias + reason, counts of swings/FVGs/OBs/liquidity events) and the final
  `TradeSetup` (or the rejection reason).
- Must run clean with `python main.py` and no third-party dependencies (stdlib
  only for this pass — no pandas/numpy needed yet).

---

## 6. Tests (`tests/`)

pytest, stdlib + pytest only. `tests/conftest.py` holds candle-builder fixtures
(`make_candle(o, h, l, c)`, trending series builders). Per module, cover at minimum:

- **M1:** valid metrics; impossible candles raise (`high < low`, high below body,
  low above body); doji/zero-range → percentages 0, no ZeroDivisionError.
- **M2:** known swing in a hand-built series found at the right index; `lookback`
  respected; last `lookback` candles never emitted; short series → `[]`.
- **M3:** each of the four states from crafted swing lists; < 2 highs or lows →
  `UNKNOWN`; equal swings → `SIDEWAYS` path.
- **M4:** wick through a swing high without close → **no** break; close through →
  break at the correct candle; CHoCH labeling after a trend flip; swing broken only
  once.
- **M5:** BOS-aligned → directional bias; CHoCH → warning without flip; CHoCH +
  confirming BOS → flipped bias; contradictions → `NEUTRAL`.
- **M6:** equal highs within ATR tolerance detected, just-outside not; pool at 3+;
  **wick-touch sweep** (wick through, close back) emits `SWEEP`; close through
  emits nothing (it's a break) — this pair of tests locks in decision 0.1-3.
- **M7:** bullish and bearish FVG detection on the 3-candle pattern; no FVG on
  overlapping candles; lifecycle transitions to each grade A/B/C/INVALID with
  crafted follow-up candles (wick past midpoint → B, close through far side →
  INVALID); invalidated gap has `inverted=True`; displacement via body-multiple
  and via FVG each detected independently.
- **M8:** OB found behind a displacement with a swept swing (wick-only take-out
  qualifies); no displacement → no OB; wick through zone keeps `valid=True`;
  close through zone → `valid=False`.
- **M9:** full synthetic bullish setup produces a setup with `rr >= 3`,
  `stop < entry < target`, score components matching the weights; neutral bias →
  `None`; low-RR construction → `None`; two qualifying zones → exactly one setup
  emitted (the higher-scoring); weights not summing to 100 → raises at config
  construction.
- **Pipeline:** `ScannerPipeline.run()` on the demo series returns a
  `PipelineResult` with every stage populated.

Target: every test passes via `python -m pytest tests/ -q`.

---

## 7. Build order & acceptance

Build in this order, running the relevant tests as each lands:

1. `models.py` + `config.py` + shared helpers (+ their tests)
2. Module 1 refactor → 2 → 3 → 4 → 5 → 6 → 7 → 8 → 9 (each with tests)
3. `pipeline.py` + `__init__.py` exports
4. `main.py` demo + pipeline test

**Done means:** all tests pass, `python main.py` prints a full pipeline run ending in
a scored `TradeSetup` on the synthetic data, no module imports another module's
internals (only `models`/`config`/`utils` + explicit typed inputs), and no lookahead
anywhere (every confirmation cites a closed candle at or before the signal index).

---

## 8. Phase 2 — NOT in this pass (context only)

Do **not** build any of this now. It is recorded here so this pass's interfaces
leave room for it, with the resolved decisions from Section 0.1 already applied:

- **Multi-timeframe waterfall** (handoff §4, Stages 1–7): daily bias → draw →
  level → session gate → 15m confirm → 5m displacement → entry.
  - Stage 1 bias = **strict AND of inputs A–D** (decision 1), flags recorded
    individually for the §7 ablation.
  - Stage 2 draw selection: **liquidity outranks FVG** when both qualify;
    nearest-wins only within a type (decision 2).
  - Stage 4 level touch: **wick touch counts**, any session; entry still gated to
    NY 08:30–12:00 (decision 3 + handoff §4b).
  - **Max one setup per pair per day**, even when multiple levels sweep
    (decision 4).
- `as_of()` cross-timeframe alignment (handoff §2) — mandatory before any HTF
  lookup exists.
- Dukascopy data pull, NY-timezone normalization, `setups.csv` (handoff §5
  schema), the §7 diagnostics gate, and only then ML (handoff §8).
