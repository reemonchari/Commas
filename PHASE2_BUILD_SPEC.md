# ICT Scanner — Phase 2 Build Spec: The Multi-Timeframe Waterfall (for Claude Code / Sonnet)

**Repo:** `Commas` · **Branch:** `module-development`
**Companion documents:**
- `ICT_HANDOFF_SPEC.md` — the domain source of truth (§2 lookahead, §3 primitives, §4 the staged waterfall, §5 the output schema). **Read §2 and §4 before writing any code.**
- `MODULE_BUILD_SPEC.md` — Phase 1, already implemented. Do not rebuild anything it built.

Where this file conflicts with the handoff spec, **Section 0.1 below wins** — it records
the domain expert's final rulings.

---

## 0. Mission and current state

Phase 1 is complete: nine single-timeframe modules in `scanner/`, a `ScannerPipeline`,
59 passing tests in `tests/`, and a working `main.py` demo. Those modules are the
**primitive layer** and survive untouched except for the small edits in Section 3.

Phase 2 builds the layer that makes the scanner trade the way the domain expert
actually trades: the **multi-timeframe staged waterfall** (handoff §4). Daily bias →
draw → level → session gate → 15m confirmation → 5m displacement → entry → outcome,
emitting one `setups.csv` row per qualifying day.

### The model being encoded (bearish example — mirror everything for bullish)

1. **Bias:** yesterday's daily candle closed bearish with body dominance, an untaken
   low sits below (the draw), and yesterday's move left bearish FVGs on the 4H/1H.
2. **Level:** the tip (lower edge) of that 4H/1H bearish FVG — which IS a swing high
   on the 15m. Price is expected to wick up and take that high.
3. **Clock:** the sweep can happen any time (London sweeps are valid); the **entry**
   only happens 08:30–12:00 NY.
4. **Confirm (15m):** strong rejection at the level — engulfing candle or displacement.
5. **Trigger + entry (5m/1m):** the rejection leaves an FVG / order block / breaker;
   entry is the retrace touch of that zone's origin edge.
6. **Target:** the untaken low(s). While bearish, every bullish signal is noise —
   but an opposing gap in the path is recorded as a *hazard*.

### Environment (verified in Phase 1 — do not fight it)

- Use the existing venv: `.venv/bin/python` (Python **3.8**) and `.venv/bin/pytest`.
- Python 3.8 rules: every file starts with `from __future__ import annotations`;
  use `typing.List/Optional/Dict/Tuple` where runtime types are needed.
- **3.8 has no `zoneinfo`.** Install the backport into the venv (the ONLY new
  dependency allowed this pass):
  `.venv/bin/pip install backports.zoneinfo`
  Then in code: `try: from zoneinfo import ZoneInfo` / `except ImportError: from backports.zoneinfo import ZoneInfo`.
  Put that fallback in ONE place (`scanner/timeframes.py`) and import it from there.
- No pandas, no numpy, no dukascopy this pass. Stdlib + pytest + the zoneinfo backport.

**Scope of this pass:** the multi-timeframe engine, the six new modules, small edits
to three existing files, a synthetic-day demo, and tests. **Do NOT** download real
data, run the §7 diagnostics, or build any ML. Section 8 records what comes next.

### 0.1 Resolved domain decisions — AUTHORITATIVE

Rulings 1–4 were resolved before Phase 1 (recorded in `MODULE_BUILD_SPEC.md`);
rulings 5–8 are new. All eight are final:

1. **Bias is a strict AND.** Daily bias fires only when all four inputs (A–D) fire.
   3-of-4 → `direction=None`, no trading today. **Still record all four flags and
   `bias_score` in every row** — the future ablation study needs them.
2. **Draw tie-break: liquidity wins.** A swing high/low outranks an unfilled FVG as
   the draw regardless of distance. Nearest-wins applies only within a type.
3. **Level touch = wick touch.** A wick into the level is the touch/sweep; a close
   through is a break/invalidation, never a touch. Applies at every timeframe.
4. **One setup per pair per day.** Two levels swept the same day is still one setup.
5. **Target = nearest untaken low/high, extend if RR < 3.** Target the nearest
   untaken draw; if it pays less than 1:3 from the entry, extend to the next untaken
   draw; if none reaches 1:3, the day is skipped (no row emitted for the entry —
   see kill conditions).
6. **15m confirmation: rejection is enough.** A body-dominant close or engulfing
   sequence at the level confirms. **No 15m BOS required** — record
   `confirm_bos: bool` as a bonus flag so the data can adjudicate later.
7. **Entry window opens 08:30 NY, configurable.** Hard window
   `[session_entry_start, session_entry_end]` = 08:30–12:00 NY by default;
   `session_entry_start` is a config knob (09:00 will be tested in the ablation).
   The whole gate sits behind the `session_filter` toggle. No news calendar in
   this pass.
8. **Level timeframe: 4H first, 1H fallback.** When both left a qualifying FVG, the
   4H gap's tip is the level; the 1H is used only when no 4H gap exists. Exception:
   if bias Input D fired (invalidation flip), the resulting **inversion is the
   level**, outranking both. Record `level_tf` on every row.

---

## 1. Global engineering rules

All Phase 1 rules carry over (OOP+SRP, type hints, Google docstrings, DRY, config
over magic numbers, validation with clear `ValueError`s, independent testability).
New rules for Phase 2:

1. **Every HTF lookup goes through `as_of()`. No exceptions.** When evaluating at
   time `t`, only bars whose close time is `<= t` may be used, on every timeframe.
   This is the #1 failure mode of the whole project (handoff §2). Any direct index
   into a higher-timeframe list from intraday code is a bug even if the result is
   currently correct.
2. **All timestamps are timezone-aware, America/New_York.** Naive datetimes are
   rejected at the `MultiTimeframeData` boundary with a `ValueError`. DST is
   handled by ZoneInfo, not by fixed offsets.
3. **Wick touches, close kills** (ruling 3) — at every timeframe, in every module.
4. **The waterfall is a gate, not a scorer.** A stage either passes or the day dies.
   There are no "weak setups" in the output — a row exists only because every gate
   fired (handoff §4 preamble). The Phase 1 evaluator's 0–100 score is NOT part of
   the waterfall; it stays in the single-timeframe pipeline.
5. **Reuse the primitive layer.** The new modules call `SwingDetector`,
   `DisplacementFvgDetector`, `OrderBlockDetector`, `LiquidityDetector` etc. on
   per-timeframe slices. Re-implementing any primitive inside a Phase 2 module is
   a spec violation.

---

## 2. The multi-timeframe engine — `scanner/timeframes.py` (build first)

### 2.1 `Timeframe` enum

`D1, H4, H1, M15, M5, M1`, each carrying its `duration: timedelta` and a
`label: str` ("1D", "4H", "1H", "15m", "5m", "1m").

### 2.2 `MultiTimeframeData`

Container holding `Dict[Timeframe, List[Candle]]`.

- Constructor validates every series: chronologically sorted, timezone-aware
  timestamps (convert to America/New_York if aware-but-different; raise on naive),
  no duplicate timestamps. Raises `ValueError` with the offending timeframe named.
- `as_of(tf: Timeframe, t: datetime) -> List[Candle]` — returns only bars fully
  closed at or before `t`: `bar.timestamp + tf.duration <= t`. This is THE
  anti-lookahead gate; its docstring must say so.
- `latest_closed(tf, t) -> Optional[Candle]` — convenience for the last closed bar.
- `day_slice(tf, date) -> List[Candle]` — bars belonging to NY calendar date `date`.
- `session_of(t: datetime) -> str` — `"asia" | "london" | "ny"` from NY wall-clock
  time (asia 18:00–02:59 [prior evening], london 03:00–07:59, ny 08:00–16:59;
  put the boundaries in module-level constants, not inline).

### 2.3 `resample(candles: List[Candle], target: Timeframe) -> List[Candle]`

Aggregates a finer series into a coarser one (open = first open, high = max, low =
min, close = last close, volume = sum), bucketing by NY wall-clock boundaries.
Only complete buckets are emitted. This is how tests and the demo build consistent
multi-timeframe data from one synthetic 1m series — and how real 1m data can be
expanded later. Raise `ValueError` if the source timeframe is not finer than the
target.

### 2.4 The zoneinfo shim

`NY_TZ = ZoneInfo("America/New_York")` lives here, with the 3.8 import fallback.
Every other module imports `NY_TZ` from `scanner.timeframes`.

---

## 3. Edits to existing files (small, surgical)

### 3.1 `scanner/models.py`

- `FVG`: add a `tip` property — the entry-side edge: `bottom` for a bearish gap
  (the high that gets swept from below), `top` for a bullish gap. One property,
  documented with the "the 4H tip IS a 15m high" insight.
- Add the new frozen dataclasses (all with `to_dict()`):

```python
DailyBias:  date, direction: Optional[Direction],
            input_a_daily_directional: bool, input_b_htf_gap_persists: bool,
            input_c_draw_exists: bool, input_d_invalidation_flip: bool,
            bias_score: int, reason: str
Draw:       price: float, kind: DrawKind (LIQUIDITY | FVG), tf: Timeframe,
            timestamp: datetime, taken: bool
Level:      price: float, kind: LevelKind (FVG_TIP | SWING | INVERSION),
            tf: Timeframe, timestamp: datetime
Breaker:    direction: Direction, top: float, bottom: float, index: int,
            timestamp: datetime, valid: bool
SetupRecord: (the setups.csv row — full field list in Section 5)
```

- `Candle` itself is unchanged (tz enforcement happens in `MultiTimeframeData`,
  so Phase 1 tests with naive timestamps keep passing).

### 3.2 `scanner/config.py`

New fields on `ScannerConfig` (validated in `__post_init__` like the rest):

| Name | Default | Meaning |
|---|---|---|
| `session_entry_start` | `time(8, 30)` | NY entry-window open (ruling 7, configurable) |
| `session_entry_end` | `time(12, 0)` | NY entry-window close / setup expiry |
| `session_filter` | `True` | master toggle for the gate (ablation switch) |
| `draw_lookback_days` | `7` | recency window for draws |
| `level_tf_priority` | `(Timeframe.H4, Timeframe.H1)` | ruling 8 |
| `mfe_lookahead_bars` | `24` | 5m bars after a stop-out to check `mfe_after_stop` |
| `engulf_max_candles` | `3` | max candles in a 15m confirmation sequence |

Validate: `session_entry_start < session_entry_end`, `draw_lookback_days >= 1`,
`mfe_lookahead_bars >= 1`, `engulf_max_candles >= 1`.

### 3.3 `scanner/trade_evaluator.py`

Two additions (do not restructure the class):

- `evaluate(...)` gains an optional `draws: Optional[List[Draw]] = None` parameter.
  When provided, targeting uses ruling 5 (nearest untaken draw in the bias
  direction beyond entry; extend to the next if RR < `min_risk_reward`; only fall
  back to the existing liquidity-cluster targeting when `draws` is None).
- Compute `opposing_gap_in_path: bool` — an open/partial FVG in the opposite
  direction lying strictly between entry and target — and include it in the
  `TradeSetup.reasons` and `to_dict()` output. It never gates; it is a recorded
  hazard (handoff §5).

Existing Phase 1 tests must still pass unmodified.

---

## 4. The new modules

### Module 10 — `scanner/breaker_detector.py` · `BreakerDetector`

**Responsibility:** breaker blocks only (handoff §3.5).

- `detect(candles: List[Candle], swings: List[Swing]) -> List[Breaker]`.
- A **bearish breaker**: an impulse leg originated at a swing low (the leg = the
  candles from the swing low up to the subsequent swing high), and price later
  **closed below** that origin swing low — the failed leg's origin range (the
  candle at the swing low: its full high/low range) becomes resistance. Mirror
  for bullish.
- `valid=False` once a later candle closes through the far side (same convention
  as order blocks). Wick touches never invalidate.
- Same constructor/config pattern as the other detectors.

### Module 11 — `scanner/daily_bias.py` · `DailyBiasEngine`

**Responsibility:** the four-input daily bias (handoff §4 Stage 1), computed once
per trading day at the daily open, using only data closed before that open.

- `compute(mtf: MultiTimeframeData, date, draws: List[Draw]) -> DailyBias`.
  `t0` = the NY daily open of `date` (constant in the module, default 18:00 prior
  evening is NOT used — use 00:00 NY of `date` for v1 simplicity and document it).
  Every lookup below goes through `mtf.as_of(..., t0)`.
- **Input A — yesterday's daily was directional:** last closed D1 candle passes
  `is_directional` (shared helper, `body_ratio_threshold`). Its direction is the
  candidate bias direction. If not directional (rejection wick), A fails.
- **Input B — HTF gap persists:** an unfilled (OPEN or PARTIAL, not inverted)
  4H-or-1H FVG in the candidate direction exists among gaps confirmed before `t0`
  (run `DisplacementFvgDetector` on the `as_of` slice).
- **Input C — a draw exists:** `draws` contains at least one untaken draw in the
  candidate direction (below price for bearish) within `draw_lookback_days`.
- **Input D — invalidation flip:** during yesterday's session an FVG in the
  *opposite-of-candidate* direction was INVALIDATED (its inversion now points in
  the candidate direction). D is a *confirming* input for the candidate direction.
- `direction` = candidate direction **iff all four fire** (ruling 1); else `None`.
  `bias_score` = count of fired inputs (0–4). `reason` names which inputs fired
  and cites the daily candle's direction and body ratio.
- **Never guess:** no closed daily candle available → all flags False,
  `direction=None`, reason `"insufficient data"`.

### Module 12 — `scanner/draw_detector.py` · `DrawDetector`

**Responsibility:** find and rank untaken draws (handoff §4 Stage 2).

- `detect(mtf: MultiTimeframeData, t: datetime, direction: Direction) -> List[Draw]`.
- Candidates, all via `as_of(..., t)` and within `draw_lookback_days` of `t`:
  - **Liquidity draws:** confirmed D1 swing lows (bearish bias) / highs (bullish)
    from `SwingDetector` on the daily, plus the prior calendar day's low/high and
    the prior ISO-week's low/high (computed directly from day/week extremes —
    these are the expert's stated targets).
  - **FVG draws:** unfilled (OPEN/PARTIAL) 4H or 1H FVGs whose gap lies in the
    bias direction relative to current price (below price for bearish).
- A draw is **taken** when any later closed candle (any timeframe ≤ H1 available)
  has wicked through it (ruling 3: a wick takes liquidity). Taken draws are
  excluded from the returned list but the check must be lookahead-safe (only
  candles closed at or before `t`).
- Ordering (ruling 2 + ruling 5): all liquidity draws before all FVG draws;
  within each type, nearest to current price first. Deduplicate draws closer than
  `equal_level_tolerance_atr × ATR(D1)` to each other (keep the nearer).
- Returns `[]` when nothing qualifies — the caller treats that as "no trading".

### Module 13 — `scanner/level_marker.py` · `LevelMarker`

**Responsibility:** mark the level price must touch before the move (Stage 3).

- `mark(mtf: MultiTimeframeData, t: datetime, bias: DailyBias) -> Optional[Level]`.
- Priority (ruling 8): if `bias.input_d_invalidation_flip`, the level is the
  yesterday-inverted gap's tip → `LevelKind.INVERSION`. Else the tip of the
  nearest unfilled counter-side FVG on `level_tf_priority[0]` (4H), else on
  `level_tf_priority[1]` (1H) → `LevelKind.FVG_TIP`. Else the most recent
  unswept 15m swing high (bearish) / low (bullish) → `LevelKind.SWING`.
- "Counter-side" means the gap price retraces INTO before the move: for bearish
  bias, a bearish 4H FVG *above* current price; entry-side edge = its `tip`.
- No qualifying level → `None` → no trading today.

### Module 14 — `scanner/setup_state_machine.py` · `SetupStateMachine`

**Responsibility:** run one trading day through Stages 4–7 and label the outcome.
This is the module that makes the scanner trade like the expert trades. It is a
state machine over the day's M15/M5/M1 bars in strict chronological order —
process bars one at a time; never look at a bar before its close time.

States: `AWAIT_TOUCH → AWAIT_CONFIRM → AWAIT_DISPLACEMENT → AWAIT_ENTRY → FILLED
→ DONE`, plus terminal `KILLED(reason)`.

- `run_day(mtf, date, bias: DailyBias, draws: List[Draw], level: Level)
  -> Optional[SetupRecord]`.
- **AWAIT_TOUCH** — any time of day, any session (London sweeps are valid; the
  setup is made in London, NY provides the entry). Touch = a 15m or 5m bar's wick
  reaches the level (ruling 3). Record `sweep_time`, `sweep_session`
  (`mtf.session_of`), and `swept_tip=True` when the level is an FVG tip. A 15m
  **close** through the level (beyond it in the counter-bias direction) kills the
  day: `KILLED("level_broken")`.
- **AWAIT_CONFIRM** (15m, ruling 6) — after the touch, wait for a body-dominant
  15m close in the bias direction (`is_directional` + correct direction), either
  a single candle or a sequence of ≤ `engulf_max_candles` candles whose combined
  open-to-close move is directional and engulfs the touch candle's body. Record
  `confirm_type` (`single`/`sequence`) and `confirm_bos: bool` (did the confirm
  close also break a 15m swing? — recorded, never required).
- **AWAIT_DISPLACEMENT** (5m) — run `DisplacementFvgDetector` incrementally on
  the day's closed 5m bars; need a displacement in the bias direction after the
  confirmation. Its evidence zone, first found of: 5m FVG left by the push, else
  order block (`OrderBlockDetector`), else breaker (`BreakerDetector`). Record
  `displacement_type` (`fvg`/`body`/`both`) and `entry_kind` (`FVG`/`OB`/`BRK`).
  If M1 data exists, refine: a 1m FVG/OB inside the 5m zone narrows the entry
  zone to the 1m one; record `entry_tf` (`5m`/`1m`).
- **AWAIT_ENTRY** — entry price = the zone's **origin edge** (FVG tip / OB
  open-side edge, handoff Stage 7). Entry fills when a later bar's wick touches
  that price (ruling 3), **only** while NY wall-clock time is within
  `[session_entry_start, session_entry_end]` (ruling 7) — when `session_filter`
  is False the clock gate is skipped (ablation). A touch outside the window does
  NOT fill and does not kill; the level/zone remains armed until expiry.
- **Pricing at fill:** stop = the day's extreme immediately before the
  displacement (max high between touch and displacement for bearish; min low for
  bullish) padded by `stop_padding_atr × ATR(M5)`. Target per ruling 5: nearest
  untaken draw beyond entry; extend to next if RR < `min_risk_reward`; if none
  reaches it → `KILLED("no_target_pays_minimum_rr")`.
- **Kill conditions** (any state before FILLED):
  - a draw in the bias direction is wicked before entry → `KILLED("draw_hit_first")`
  - NY time passes `session_entry_end` → `KILLED("expired")`
  - level closed through → `KILLED("level_broken")`
  Killed days return `None`. **At most one SetupRecord per day** (ruling 4): the
  machine stops after the first fill.
- **Outcome labeling (FILLED → DONE)** — walk the remaining 5m bars of the day
  (and, if the day ends first, stop at the last bar and label with what's known):
  `win` = target wicked before stop wicked (a bar hitting both in one candle
  counts as a **loss** — conservative rule, document it); `r_multiple`
  (+rr on win, −1.0 on loss); `bars_held`; for losses, `mfe_after_stop` = did
  price reach the target within `mfe_lookahead_bars` 5m bars after the stop-out.
  Compute `opposing_gap_in_path` at fill time (open counter-direction FVG
  strictly between entry and target).

### Module 15 — `scanner/setups_writer.py` · `SetupsWriter`

**Responsibility:** serialize `SetupRecord`s to `setups.csv` (stdlib `csv`).

- `write(records: List[SetupRecord], path: str) -> None` and
  `append(record, path)`. Header written once; column order fixed as in
  Section 5. Floats formatted plainly (no scientific notation); times as
  `HH:MM`; dates ISO.

### The day-runner — `scanner/waterfall.py` · `WaterfallScanner`

Composition only (like `ScannerPipeline`): for each NY calendar date in the data
range: `DrawDetector` → `DailyBiasEngine` → (direction None? skip day) →
`LevelMarker` → (no level? skip) → `SetupStateMachine.run_day` → collect
`SetupRecord`s. `scan(mtf) -> List[SetupRecord]`. Also update
`scanner/__init__.py` exports for everything new.

---

## 5. `SetupRecord` — the setups.csv row

One frozen dataclass, `to_dict()` flat and CSV-safe. Columns (handoff §5, plus
Phase 2 fields):

`pair, date,`
`bias_direction, bias_input_a_daily_directional, bias_input_b_htf_gap_persists,`
`bias_input_c_draw_exists, bias_input_d_invalidation_flip, bias_score,`
`draw_type, draw_price, draw_distance_atr, approached_prior_day,`
`level_type, level_tf, level_price, swept_tip,`
`sweep_time, sweep_session, entry_time, entry_hour,`
`confirm_type, confirm_bos, displacement_type, displacement_strength_atr,`
`displacement_volume_ratio,`
`entry_kind, entry_tf, entry_price, stop_price, stop_distance_atr,`
`target_price, rr_available, grade,`
`opposing_gap_in_path,`
`win, r_multiple, bars_held, mfe_after_stop`

Notes:
- `pair` is a constructor argument of `WaterfallScanner` (default `"SYNTH"` for
  now; real pairs arrive in Phase 3).
- `approached_prior_day`: yesterday moved toward the draw but didn't reach it
  (compare yesterday's extreme against the draw, lookahead-safe).
- `displacement_strength_atr` = displacement bar body ÷ ATR(M5) at that bar.
- `displacement_volume_ratio` = displacement bar volume ÷ trailing 20-bar M5
  average volume; `0.0` when volume data is absent (synthetic data has none —
  the column must exist anyway; it's a stated hypothesis to test on real data).
- `grade` = the entry FVG's respect grade at fill time (`A`/`B`/`C`); for
  OB/breaker entries use `A` when the zone was untouched before fill, else `B`.
- ATR-unit fields use the shared `atr` helper on the relevant timeframe.

---

## 6. Demo — `demo_waterfall.py` (repo root; keep `main.py` as the Phase 1 demo)

Build ONE synthetic 1m series (stdlib only, deterministic, tz-aware NY
timestamps) spanning three NY calendar days that deterministically produces
**exactly one bearish setup on day 3**, matching the expert's narrative:

- Day 1: establishes a low that stays untaken (the draw).
- Day 2: a bearish, body-dominant daily candle whose afternoon push leaves a
  bearish 4H FVG above the close; the day moves toward day 1's low without
  reaching it (`approached_prior_day=True`).
- Day 3 (the setup day): price wicks up into the 4H gap tip during the London
  window (sweep, `sweep_session="london"`), a 15m body-dominant rejection
  follows, a 5m displacement down leaves a 5m FVG, price retraces to the FVG tip
  at ~09:15 NY (entry inside the window), then sells off through day 1's low
  (win, RR ≥ 3).

Use `resample()` to derive M5/M15/H1/H4/D1 from the 1m series, run
`WaterfallScanner.scan`, print each stage's outcome per day (bias flags, draw,
level, state transitions, kill reasons for days 1–2, the fill on day 3), write
`demo_setups.csv`, and print the row. Reuse the `_bar`-style constructor pattern
from `main.py` (generous wicks at turning points — Phase 1 learned that tied
highs silently fail strict fractal tests).

Building this series is the hardest part of the demo. Author it leg by leg with
named constants (prices as module constants, not magic numbers inline), and
assert the intended structure inside the builder (e.g.
`assert day2_close < day2_open`) so a construction slip fails loudly at build
time, not as a silent no-setup scan.

---

## 7. Tests (`tests/`) — pytest, same conventions as Phase 1

Phase 1's 59 tests must still pass unmodified. New coverage, at minimum:

- **timeframes:** `as_of` excludes a bar whose close time is 1 second after `t`
  and includes one closing exactly at `t` (THE lookahead test); naive timestamps
  raise; `resample` 1m→5m bucket boundaries and OHLCV aggregation correct;
  incomplete trailing bucket dropped; `session_of` boundaries (07:59 london,
  08:00 ny); a DST-transition date resolves without error.
- **breaker_detector:** bearish breaker after a failed bullish leg; no breaker
  while the origin low holds; close through far side → `valid=False`, wick
  through → still valid.
- **daily_bias:** all four inputs firing → direction set; each input
  individually withheld → `direction=None` but that input's flag False and the
  other three True, `bias_score==3` (this locks in ruling 1's AND + the
  record-everything requirement); no closed daily → insufficient-data result.
- **draw_detector:** liquidity draw ordered before a nearer FVG draw (ruling 2);
  nearest-first within type; a wicked-through draw excluded (`taken`); a draw
  outside `draw_lookback_days` excluded; lookahead: a draw only "taken" by bars
  closed after `t` is still returned as untaken.
- **level_marker:** 4H tip chosen over 1H when both exist (ruling 8); 1H used
  when no 4H; inversion outranks both when Input D fired; none → `None`.
- **state_machine:** happy path fills and wins (build a small deterministic
  multi-TF day); London sweep + NY entry is valid; touch at 08:15 with
  `session_entry_start=08:30` does not fill but the same touch after 08:30
  does; `session_filter=False` fills outside the window; expiry at 12:00 →
  killed; draw wicked pre-entry → killed; 15m close through level → killed;
  wick through level → NOT killed (ruling 3 pair); one setup max even when a
  second zone forms; stop-out day with target reached within
  `mfe_lookahead_bars` → `mfe_after_stop=True`; both-hit-in-one-bar labeled
  loss; RR extension: near draw pays 2.1R → target extends to the further draw
  (ruling 5); no draw pays 3R → killed.
- **trade_evaluator additions:** draw-based targeting with extension;
  `opposing_gap_in_path` True/False cases; all Phase 1 evaluator tests untouched
  and green.
- **setups_writer:** header + row round-trip via `csv.DictReader`; column order
  stable.
- **waterfall + demo:** `WaterfallScanner.scan` on the demo series returns
  exactly ONE record, `bias_score==4`, `sweep_session=="london"`,
  `entry_hour` in window, `win==True`, `rr_available>=3`;
  `demo_waterfall.py` runs clean via `.venv/bin/python demo_waterfall.py`.

Target: `.venv/bin/python -m pytest tests/ -q` fully green.

---

## 8. Build order & acceptance

1. `pip install backports.zoneinfo` into `.venv`; `timeframes.py` (+ tests) —
   **`as_of` first, everything depends on it.**
2. `models.py` + `config.py` edits (+ tests).
3. `breaker_detector.py` → `daily_bias.py` → `draw_detector.py` →
   `level_marker.py` (each with tests).
4. `setup_state_machine.py` (+ its test battery — the largest single item).
5. `trade_evaluator.py` additions, `setups_writer.py`, `waterfall.py`,
   `__init__.py` exports.
6. `demo_waterfall.py` + the end-to-end test.

**Done means:** all Phase 1 + Phase 2 tests green; `demo_waterfall.py` prints the
three-day narrative and emits exactly one winning bearish SetupRecord with
`bias_score=4`, a London sweep, an in-window NY entry, and RR ≥ 3; every HTF
access in Phase 2 code goes through `as_of()` (grep for direct cross-timeframe
indexing must come up empty); no naive datetimes cross the `MultiTimeframeData`
boundary; rulings 1–8 each have at least one test that would fail if the ruling
were violated.

**Out of scope (Phase 3):** Dukascopy pull + NY normalization of real data,
multi-pair scanning, the §7 diagnostics (setup count, `mfe_after_stop` summary,
ablation table), parameter sweeps, news calendar, SMT divergence, and ML. The
ablation hooks this pass must leave behind: `session_filter`,
`session_entry_start`, and the recorded bias flags.
