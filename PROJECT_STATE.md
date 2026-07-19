# ICT Scanner — Project State, Verification Report & Roadmap

**Date:** 2026-07-19 · **Branch:** `module-development` · **Status:** Phase 1 + Phase 2 complete and verified; Phase 3 (real data) not started.

This document explains what exists, how it works, what output to expect when you run
it, what was verified today, and exactly what to build next. It assumes you have read
nothing else; where depth is needed it points at the three companion documents:

| Document | What it holds |
|---|---|
| `ICT_HANDOFF_SPEC.md` | The domain source of truth: trading definitions, the staged waterfall, the diagnostics gate, the ML plan |
| `MODULE_BUILD_SPEC.md` | Phase 1 build spec (the nine single-timeframe modules) |
| `PHASE2_BUILD_SPEC.md` | Phase 2 build spec (the multi-timeframe waterfall) + all 8 resolved domain rulings |

---

## 1. What this project is

A research pipeline that encodes one trader's ICT-based strategy as **deterministic
rules**, scans historical forex data for the setups those rules define, records each
setup's outcome, and — only if the rules demonstrably have an edge — trains a model
to estimate each setup's win probability.

The governing principle (handoff spec, "the one thing that governs everything"):

> **Rules find the setup. Model learns the odds.**

The rules are hard-coded and finished (that is what Phases 1–2 built). The model is
not built yet and must not be built until the Section-7 diagnostics gate passes on
real data (Phase 3).

```
OHLC data ──▶ Phase 1 primitives ──▶ Phase 2 waterfall ──▶ setups.csv ──▶ diagnostics gate ──▶ ML
              (candles, swings,       (daily bias → draw →                 (§7: counts,         (only if
               FVGs, OBs, sweeps,      level → session gate →               mfe_after_stop,      the gate
               breakers, structure)    confirm → displace →                 ablation table)      passes)
                                       entry → outcome)
```

---

## 2. Repository map

```
scanner/                          the package (21 modules)
│
│  ── shared foundation ──
├─ models.py          every dataclass/enum that flows between modules (Candle, Swing, FVG,
│                     OrderBlock, Breaker, DailyBias, Draw, Level, SetupRecord, ...) plus the
│                     shared arithmetic: atr(), body_ratio(), is_directional(), true_range()
├─ config.py          ScannerConfig — every tunable threshold in one validated dataclass
├─ timeframes.py      the multi-timeframe engine: Timeframe enum, MultiTimeframeData with
│                     as_of() (THE anti-lookahead gate), resample(), NY_TZ, session_of()
│
│  ── Phase 1: single-timeframe primitives (Modules 1–9) ──
├─ candle_analyzer.py    M1: per-candle metrics (body, wicks, %, midpoint, directionality)
├─ swing_detector.py     M2: fractal swing highs/lows, configurable lookback
├─ market_structure.py   M3: HH/HL/LH/LL → BULLISH/BEARISH/SIDEWAYS/UNKNOWN, never guesses
├─ bos_choch.py          M4: close-confirmed structure breaks, BOS vs CHoCH trend tracking
├─ bias_confirmation.py  M5: intra-timeframe bias (structure + breaks, CHoCH = warning)
├─ liquidity.py          M6: equal highs/lows (ATR tolerance), pools, wick-touch sweeps
├─ displacement_fvg.py   M7: displacement (FVG-or-1.5×-body), FVG detection + A/B/C/INVALID
│                        lifecycle + inversion tracking
├─ order_blocks.py       M8: OBs behind displacements, wick take-outs qualify, close invalidates
├─ trade_evaluator.py    M9: single-TF setup scoring (0–100) + pricing; Phase 2 added
│                        draw-based targeting and the opposing_gap_in_path hazard flag
├─ pipeline.py           ScannerPipeline — runs M1→M9 over one candle list
│
│  ── Phase 2: the multi-timeframe waterfall (Modules 10–15) ──
├─ breaker_detector.py      M10: failed impulse legs → breaker blocks
├─ daily_bias.py            M11: the four-input daily bias engine (strict AND)
├─ draw_detector.py         M12: untaken targets — D1 swing lows/highs, raw prior-day and
│                           prior-week extremes, unfilled 4H/1H gaps; liquidity outranks FVG
├─ level_marker.py          M13: the level to sweep — inversion ▸ 4H gap tip ▸ 1H gap tip ▸ 15m swing
├─ setup_state_machine.py   M14: the day-runner (Stages 4–7 + outcome labeling) — the module
│                           that makes the scanner trade the way the expert trades
├─ setups_writer.py         M15: SetupRecord → setups.csv
└─ waterfall.py             WaterfallScanner — bias→draws→level→state-machine per calendar day

main.py               Phase 1 demo: synthetic single-TF series → scored TradeSetup
demo_waterfall.py     Phase 2 demo: 3-day synthetic scenario → one winning SetupRecord + CSV
tests/                134 tests (16 files) — all passing
.venv/                Python 3.8 virtualenv (pytest 8.3.5, backports.zoneinfo)
```

---

## 3. How the system works

### 3.1 The eight domain rulings (all encoded, all tested)

Every ambiguity in the strategy was resolved by the domain expert and is now locked
into code and guarded by at least one test that fails if violated:

1. **Daily bias is a strict AND** — direction fires only when all four inputs fire;
   all four flags + `bias_score` are still recorded per row for the future ablation.
2. **Draw tie-break: liquidity beats FVG**, regardless of distance; nearest-first
   applies only within a type.
3. **Touch = wick; kill = close.** A wick through a level is a sweep/touch. Only a
   candle *closing* through breaks/invalidates. Applied uniformly: sweeps (M6),
   structure breaks (M4), FVG lifecycle (M7), OB/breaker invalidation (M8/M10),
   level touches and draw take-outs (Phase 2).
4. **One setup per pair per day**, no matter how many levels sweep.
5. **Target = nearest untaken draw; extend to the next if RR < 3; skip the day if
   none pays 1:3.**
6. **15m confirmation = body-dominant rejection or engulfing sequence.** No BOS
   required; `confirm_bos` recorded as a bonus flag.
7. **Entry window 08:30–12:00 NY, configurable** (`session_entry_start`), whole gate
   behind the `session_filter` ablation toggle. The *sweep* may happen any time, any
   session — London sweep + NY entry is explicitly valid.
8. **Level timeframe: 4H first, 1H fallback; an Input-D inversion outranks both.**

### 3.2 A trading day through the waterfall

For each NY calendar date, `WaterfallScanner` runs this sequence — every
higher-timeframe lookup goes through `MultiTimeframeData.as_of(tf, t)`, which only
returns bars *fully closed* at time `t` (the anti-lookahead gate, handoff §2):

**Stage 1 — Daily bias** (`daily_bias.py`, computed once at 00:00 NY):
- **Input A:** yesterday's D1 candle closed directional (body ratio ≥ 0.5). Its
  direction becomes the candidate direction. Not directional → no trading today.
- **Input B:** an unfilled 4H-or-1H FVG in the candidate direction persists.
- **Input C:** at least one untaken draw exists in the candidate direction.
- **Input D:** an opposite-direction gap was invalidated recently — its inversion
  now points the candidate way (the "flip" signal from the handoff worked example).
- Direction is set **iff score == 4**. Everything is recorded either way.

**Stage 2 — Draws** (`draw_detector.py`): candidate targets in the bias direction —
confirmed D1 swing extremes, the raw prior-day low/high, the prior-week low/high,
and unfilled 4H/1H gap tips — all inside `draw_lookback_days` (7), all checked
untaken (no wick has reached them, lookahead-safe), ordered liquidity-first then
nearest-first.

**Stage 3 — Level** (`level_marker.py`): the price the market must sweep before the
move. Priority: Input-D inversion tip ▸ nearest unfilled 4H gap tip ▸ 1H gap tip ▸
most recent unswept 15m swing. This encodes the core insight that *the tip of a 4H
FVG is a swing high on the 15m chart*.

**Stages 4–7 — The state machine** (`setup_state_machine.py`), walking the day's
15m/5m bars strictly forward:

```
AWAIT_TOUCH        15m wick reaches the level (any session; London counts).
                   15m CLOSE through the level → KILLED("level_broken").
AWAIT_CONFIRM      body-dominant 15m close in the bias direction — single candle
                   or ≤3-candle engulfing sequence. confirm_bos recorded, not required.
AWAIT_DISPLACEMENT first 5m displacement (FVG-or-1.5×-body) after confirmation, in
                   the bias direction, that left evidence: a 5m FVG, else an order
                   block, else a breaker. That evidence zone's origin edge = entry price.
AWAIT_ENTRY        first later 5m bar whose wick touches the entry price WHILE NY
                   time is inside [session_entry_start, session_entry_end].
                   Touch after 12:00 → expired. Touch before 08:30 → keeps waiting.
FILLED → DONE      stop = pre-displacement extreme ± ATR padding; target = nearest
                   untaken draw (RR-extension per ruling 5); outcome labeled by
                   walking the remaining 5m bars.
```

Kill conditions at any point: draw already taken, level closed through, window
expired, no target pays 1:3. Killed days emit **nothing** — a row exists only
because every gate fired.

**Outcome labeling:** `win` (target wicked before stop), `r_multiple` (+RR / −1.0),
`bars_held`, and for losses `mfe_after_stop` — did price still reach the target
within 24 five-minute bars after stopping out? A bar hitting both stop and target is
conservatively a **loss**. `opposing_gap_in_path` (an open counter-direction FVG
between entry and target) is recorded as a hazard, never a gate.

### 3.3 What Phase 1's pipeline is for now

`ScannerPipeline` (M1→M9 on one candle list) remains independently useful for
single-timeframe analysis and is the primitive layer the waterfall calls into
per-timeframe. Its 0–100 scored `TradeSetup` output is **not** part of the
waterfall — the waterfall is a pure gate by design.

---

## 4. Verification report (all run fresh on 2026-07-19)

### 4.1 Test suite — `134 passed`

```
.venv/bin/python -m pytest tests/ -q        →  134 passed
```

| Area | Files | What's locked in |
|---|---|---|
| Phase 1 modules (M1–M9) | 10 files, 66 tests | validation, swings, structure, close-confirmed breaks, CHoCH warnings, ATR-tolerance liquidity, wick-sweep vs close-break pair, FVG grades A/B/C/INVALID + inversion, OB wick-qualify/close-invalidate, scoring/pricing/one-setup rule |
| Multi-TF engine | test_timeframes.py, 13 | **the lookahead test** (bar closing 1s after `t` excluded; exactly at `t` included), naive-timestamp rejection, resample OHLCV + incomplete-bucket drop, session boundaries, DST date |
| Phase 2 models/config | 2 files, 15 | FVG.tip both directions, SetupRecord round-trip, session-window validation, all new knobs |
| Breakers | 5 | failed-leg detection, origin holds → nothing, close-invalidates vs wick-survives |
| Daily bias | 6 | all-four-fire → direction; each input withheld individually → direction None but flags recorded (ruling 1) |
| Draws | 5 | liquidity-before-nearer-FVG (ruling 2), nearest within type, taken excluded, lookback window, future-bars-don't-take (lookahead) |
| Level marker | 4 | 4H over nearer 1H (ruling 8), 1H fallback, inversion outranks, None when no direction |
| State machine | 12 | happy path (London sweep → NY entry → win), 08:15 no-fill / 08:35 fill pair (ruling 7), session_filter off, 12:00 expiry, draw-hit kill, close-through-level kill vs wick-no-kill pair (ruling 3), mfe_after_stop, both-hit-same-bar = loss, RR extension (ruling 5), no-target kill |
| Evaluator additions | 6 | draw targeting + extension, fallback when draws=None, opposing-gap true/false/invalidated |
| Writer + waterfall | 2 files, 9 | CSV round-trip, header-once, plain floats; 3-day scan → exactly 1 setup with score 4/4, London sweep, NY entry, win, RR ≥ 3 |

### 4.2 Demo outputs (this is the output you should expect)

**`​.venv/bin/python main.py`** (Phase 1, single-TF synthetic uptrend) ends with:

```
Trade setup found:
  direction: bull        score: 65.5/100
  entry: 1.23590  stop: 1.23587  target: 1.23598      risk:reward: 1:3.00
  entry_kind: fvg
  breakdown: bias 25.0 · structure 15.0 · sweep 0.0 · displacement 10.5 · fvg 15.0 · ob 0.0
```

**`​.venv/bin/python demo_waterfall.py`** (Phase 2, the expert's 3-day narrative)
prints per-day diagnostics — day 1 dies at 2/4 bias inputs, day 2 at Input A — then:

```
=== 2024-01-03 ===  bias: bear, 4/4 (A ✓ B ✓ C ✓ D ✓)
  draws: liquidity @1.2050 (1D) · liquidity @1.2000 (1W) · fvg @1.2010 (4H)
  level: inversion @ 1.2300 (4H)

=== Scan complete: 1 setup(s) found ===
  sweep:  03:30 NY (london)          ← level swept in London
  entry:  09:15 NY (in the window)   ← NY provides the entry
  confirm: sequence (bos=False)      displacement: both
  entry=1.2210  stop=1.2222  target=1.2050  rr=13.86
  outcome: win=True, r_multiple=13.86, bars_held=2
Wrote 1 row(s) to demo_setups.csv
```

This is the domain expert's stated model reproduced end-to-end: untaken low as the
draw, bearish daily + HTF gap + invalidation flip as bias, London sweep of the 4H
level, 15m rejection, 5m displacement leaving the FVG, retrace entry in the NY
window, sell-off through the draw.

### 4.3 Exploratory checks beyond the suite (run today, all passed)

- **Bullish mirror:** a hand-built bullish day through the state machine produces a
  correct long (stop < entry < target, London sweep, 09:15 entry, win). The suite
  leans bearish, so this was worth confirming independently.
- **Random-walk robustness:** 10 days of seeded Gaussian 1m noise, resampled to all
  six timeframes, through the full `WaterfallScanner`: **0 setups, no crashes**.
  The strict-AND gate stack correctly rejects structureless noise.
- **Ablation knobs work end-to-end:** on the demo scenario —
  `session_entry_start=09:30` → 0 setups (the 09:15 touch correctly refuses to
  fill); `session_filter=False` → 1 setup. These are the exact toggles the Phase 3
  ablation study will sweep.

### 4.4 How to run everything

```bash
.venv/bin/python -m pytest tests/ -q     # full suite (134 tests, <1s)
.venv/bin/python main.py                 # Phase 1 demo
.venv/bin/python demo_waterfall.py       # Phase 2 demo → demo_setups.csv
```

Environment notes: the venv is **Python 3.8** (the only python on this machine with
working pip), so every module uses `from __future__ import annotations`;
`backports.zoneinfo` supplies the `America/New_York` timezone (imported through one
shim in `scanner/timeframes.py` only).

---

## 5. The output contract: `setups.csv`

One row per setup-day (max one/day by ruling 4). Written by `SetupsWriter`; column
order fixed by the `SetupRecord` dataclass. Groups:

| Group | Columns | Notes |
|---|---|---|
| Identity | `pair, date` | |
| Bias | `bias_direction, bias_input_a…d, bias_score` | flags recorded individually even though the live gate is AND — the ablation needs them |
| Draw | `draw_type, draw_price, draw_distance_atr, approached_prior_day` | ATR-normalized distance |
| Level | `level_type, level_tf, level_price, swept_tip` | |
| Clock | `sweep_time, sweep_session, entry_time, entry_hour` | sweep may be london/asia; entry is always in-window when `session_filter` is on |
| Confirm/Displace | `confirm_type, confirm_bos, displacement_type, displacement_strength_atr, displacement_volume_ratio` | volume ratio is 0.0 on synthetic data — populated only when real tick-volume data arrives |
| Entry | `entry_kind, entry_tf, entry_price, stop_price, stop_distance_atr, target_price, rr_available, grade` | |
| Hazard | `opposing_gap_in_path` | recorded, never gates — suspected stop-out predictor |
| Outcome | `win, r_multiple, bars_held, mfe_after_stop` | `mfe_after_stop` is **the single most valuable column**: on losses, did price reach the target anyway within 24×5m bars? A high rate means the read was right and the *entry timing* was wrong — which reframes what the ML should learn |

On real data, expect **~200–500 rows per pair for 2020–2026** (handoff §7.1). Under
100 → add pairs; over 5,000 → a gate is broken, debug before anything else.

---

## 6. Known limitations (honest list — none block Phase 3)

1. **Synthetic data only so far.** Every result above is on hand-crafted or random
   candles. The system has never seen a real market. That is the entire point of
   Phase 3.
2. **`displacement_volume_ratio` is always 0.0** until real tick-volume data flows in.
   The column exists so the expert's volume hypothesis is testable on day one.
3. **1m entry refinement is not implemented.** The spec allows narrowing the entry
   zone via a 1m FVG/OB inside the 5m zone; `entry_tf` is currently always `"5m"`.
   Deferred, low risk — the 5m zone is the spec'd default.
4. **`swept_tip` is only True for `FVG_TIP` levels.** A swept inversion level reports
   False even though the sweep mechanics are identical. Cosmetic/semantic; worth a
   one-line widening when convenient.
5. **The daily open is 00:00 NY** (documented v1 simplification in `daily_bias.py`).
   ICT convention sometimes uses 17:00/18:00 NY as the daily boundary; revisit when
   real data makes the difference measurable.
6. **Weekend gaps are untested.** Real forex data has ~48h holes; `resample` and the
   date-iteration logic should handle them, but a dedicated test belongs in Phase 3's
   loader work (the README research already flags this).
7. **Two real bugs were found and fixed during Phase 2 testing** (recorded here for
   history): a lookahead leak in `draw_distance_atr` (used the full D1 series instead
   of `as_of`) and a zone-matching bug (only the first displacement candidate was
   checked for an evidence zone). Both now have regression coverage.

---

## 7. What to do next (Phase 3, in order)

The README already contains the data-source research (Dukascopy: free, tick-level,
no API key). The build order:

### Step 1 — `scanner/data_loader.py` (the only new module needed)
- `pip install dukascopy-python pandas pyarrow` **into `.venv`** (check Python 3.8
  compatibility first; if the library needs 3.9+, this is the moment to bite the
  bullet and rebuild the venv on a newer Python — `apt install python3.12-venv` —
  and re-run the suite, which is version-clean).
- Fetch **M5 bid** bars per pair/date-range; cache to parquet (downloads are one
  HTTP request per hour of ticks — cache once, reload instantly).
- Convert rows → `Candle` objects; **convert UTC → `NY_TZ` here**, at the boundary
  (the engine rejects naive timestamps and assumes NY wall-clock everywhere).
- Derive M15/H1/H4/D1 via the existing `resample()` so all series are mutually
  consistent and flow through `as_of()`.
- Add the weekend-gap test (a 48h hole must not corrupt buckets or day iteration).

### Step 2 — First real scan
- USDCAD (per handoff §1 scope) or EURUSD, 2020–2026, → `setups.csv` via
  `WaterfallScanner` + `SetupsWriter`. Sanity-check the row count against §7.1
  (200–500 expected). Eyeball a handful of rows against a chart.

### Step 3 — The diagnostics gate (handoff §7 — **before any ML**)
- Report: total setups, win rate vs the **25% breakeven** (1:3 RR), and the
  `mfe_after_stop` rate among losses — report that number first.
- Run the **ablation table**: full chain baseline, then re-scan with
  `session_filter=False`, `session_entry_start=09:00`, draw requirement relaxed,
  etc. The config knobs for this are already verified working end-to-end.
- Decision per §7.5: gates that don't move the win rate aren't earning their keep;
  if everything lands at ~25% regardless, **do not build the model** — fix the
  encoding or revisit the beliefs. That is a valid, valuable outcome.

### Step 4 — Only then, the model (handoff §8)
- LightGBM/XGBoost on the setups table. **Split by time** (train 2020–2023, test
  2024–2026), never shuffle. Target: `win`. The bigger prize is feature importance —
  which of the expert's beliefs actually predict outcomes.

### Deferred (explicitly out of scope until after Step 3)
News-calendar filter · SMT divergence · weekly timeframe in the bias stack ·
1m entry refinement · re-entries · live execution.

---

## 8. One-paragraph summary for a new contributor

This repo encodes an ICT forex strategy as a deterministic, anti-lookahead-hardened
scanning pipeline. Phase 1 built nine tested single-timeframe primitives; Phase 2
composed them into a multi-timeframe state machine that reproduces the domain
expert's exact trading day (bias → draw → level → London sweep → 15m rejection →
5m displacement → NY-window retrace entry → outcome), emitting one ML-ready CSV row
per qualifying day. 134 tests pass; both demos reproduce deterministic expected
output; random noise yields zero setups. The next unit of work is a Dukascopy data
loader, then a first real scan, then the §7 diagnostics gate — and only if that gate
passes, the model.
