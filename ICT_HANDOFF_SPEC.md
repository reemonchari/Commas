# ICT Setup Scanner + Predictive Model — Engineering Spec

**Owner:** Kiptoo (domain expert — trading rules)
**Builder:** Data scientist (pipeline + model)
**Version:** 1.0

---

## READ THIS FIRST

You do not need to know anything about forex trading to build this.

The trading logic is **fully specified below as deterministic rules**. Your job is not
to discover the strategy — the strategy is given. Your job is to:

1. Encode the rules exactly as written (Section 4) → produces `setups.csv`
2. Run the diagnostics in Section 7 → tells us whether the strategy has an edge
3. **Only if Section 7 passes**, train a model (Section 8)

**Do not skip to step 3.** Section 7 is a gate. If it fails, the model is worthless
and we need to fix the rules, not the ML.

### The one thing that governs everything

There are two separate systems and blurring them is the primary failure mode:

| | What it is | How it's built |
|---|---|---|
| **The rules** | What a setup *is* | **HARD-CODED.** Given below. Not learned. |
| **The model** | Which *valid* setups are worth taking | **LEARNED** from outcomes |

The model does not learn what a Fair Value Gap is. It learns *what happens to* the
setups the rules already found.

> **Rules find the setup. Model learns the odds.**

Anything that violates this split is a design error.

---

## 1. DATA

### Source
**Dukascopy.** Free, no API key, no account, tick-level quality.

```bash
pip install dukascopy-python pandas numpy scikit-learn lightgbm
```

### What to pull
Per pair, six timeframes: `1D, 4H, 1H, 15m, 5m, 1m`
Columns: `timestamp, open, high, low, close, volume`

**Timestamps must be timezone-aware and normalized to New York time.** The entire
strategy is session-dependent (Section 4, Gate 4). Getting this wrong invalidates
everything downstream. Dukascopy returns UTC — convert, and account for DST.

**Volume** = tick count (number of price updates in the bar). Forex is OTC so there
is no true exchange volume; tick volume is the standard proxy and is what we use.

### Scope
- **v1:** USDCAD, 2020–2026
- **v2:** Add majors (EURUSD, GBPUSD, AUDUSD, USDJPY, NZDUSD, USDCHF). Same rules apply
  to all — no per-pair logic.

### Date range and split
- **Train:** 2020–2023
- **Test:** 2024–2026

**Split by TIME. Never randomly shuffle.** Random splits mean training on the future
to predict the past, which produces a beautiful and meaningless model.

---

## 2. THE FATAL RISK: LOOKAHEAD BIAS

**This is the #1 killer of backtested trading models. Read this section twice.**

The strategy is multi-timeframe: it asks questions like "at 09:15 on the 5m chart,
what is the 4-hour bias?"

The 4H candle covering 09:15 **has not closed yet.** Using it means using information
from the future. The model will look brilliant and be worthless.

### The rule
> When evaluating at timestamp `t`, you may only use bars from any higher timeframe
> that have **already CLOSED at or before `t`**.

### Enforce it in code
Write a single function and route **every** cross-timeframe lookup through it:

```python
def as_of(htf_df: pd.DataFrame, t: pd.Timestamp) -> pd.DataFrame:
    """Return only HTF bars fully closed at or before t."""
    return htf_df[htf_df.index + htf_df.timeframe_duration <= t]
```

Cross-timeframe alignment is precisely where leakage sneaks in. Every single HTF
reference in the scanner must go through `as_of()`. No exceptions.

---

## 3. PRIMITIVES (the building blocks)

These are the atomic patterns. Everything in Section 4 is built from them.
All are pure OHLC arithmetic — no images, no indicators, no discretion.

### 3.1 Fair Value Gap (FVG)
A 3-candle pattern where the middle candle moved so fast it left a price range
untraded.

- **Bullish FVG:** `high[i-2] < low[i]` → the gap is the range `(high[i-2], low[i])`
- **Bearish FVG:** `low[i-2] > high[i]` → the gap is the range `(high[i], low[i-2])`
- Only confirmed when candle `i` **closes**.

Store: `top`, `bottom`, `midpoint`, `size`, `direction`, `timestamp`, `timeframe`.

**Interpretation (for your intuition):** a gap is mechanical proof that price moved
faster than the market could fill. It is evidence of force. Price tends to return to
these gaps later (they act as magnets) and often reverses from them (they act as
support/resistance).

### 3.2 FVG lifecycle — respect grades
Once an FVG exists, track what price does when it returns:

| Grade | Condition | Meaning |
|---|---|---|
| **A** | Price never reached the midpoint | Strongest |
| **B** | Reached past mid, but **wicks only** (no close beyond mid) | Strong |
| **C** | Filled to ~75% or deeper but **held** (no full close through) | Weak but alive |
| **INVALID** | A candle **CLOSES fully through** the far side | Gap is dead |

### 3.3 Inversion (critical — a dead gap is not a dead level)
When an FVG is INVALIDATED, it **flips direction** and becomes a level in the
opposite direction.

A dead bullish FVG becomes a **bearish** level. A dead bearish FVG becomes a
**bullish** level.

```
FVG forms → respected (A/B/C)
          ↘ INVALIDATED → becomes INVERSION → inversion can be traded
```

This is a first-class part of the strategy, not an edge case. See Section 4, Bias
Input D — an invalidation is itself a *bias signal*.

### 3.4 Order Block (OB)
- **Bullish OB:** the last **bearish** candle that took out a swing low, immediately
  before an up-move.
- **Bearish OB:** the last **bullish** candle that took out a swing high, immediately
  before a down-move.

Use a swing window of 5 bars (tunable — see Section 9).

### 3.5 Breaker
An impulse leg that originated from a swing low, where price **later closed below**
that origin low (i.e. the leg failed). That origin leg is now a **bearish breaker**
(resistance). Mirror for bullish.

### 3.6 Displacement (the most important primitive)
A strong, fast, directional move. **This is the trigger for every entry.**

Two ways to detect it — a move qualifies if **either** fires:

```python
# Signature 1: it left a gap (preferred — gaps are proof of speed)
left_fvg = detect_fvg(bars, i) is not None

# Signature 2: body dominance vs recent norm
body = abs(close[i] - open[i])
strong_body = body >= 1.5 * rolling_mean(body, 20)
```

**Do not require Break of Structure.** BOS is *one artifact* of displacement, not the
definition. A violent move leaves gaps, breaks structure, and orphans candles — you
need the move, then you enter on whatever it left behind. If a strong push leaves a
clean 5m FVG but there was no nearby swing low to break, it is still valid.

### 3.7 Body dominance ("is this a real directional candle?")
Used to distinguish a genuine directional close from a rejection wick.

```python
body_ratio = abs(close - open) / (high - low)
is_directional = body_ratio >= 0.5
is_bearish_directional = is_directional and close < open
```

A bearish candle with a huge upper wick and a tiny body is a **rejection**, not a
bearish signal. This distinction matters and is used in the bias engine.

### 3.8 ATR (Average True Range) — the normalizer
```python
tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
atr = rolling_mean(tr, 14)
```

**Every distance and size in the output must be expressed in ATR units, not pips.**
Gap size, distance to target, displacement magnitude, stop distance.

**Why this matters:** a 15-pip gap is significant on USDCAD and noise on GBPJPY.
Without ATR normalization, a model pooled across pairs learns nothing. This single
decision is what makes multi-pair training possible later. **Build it in from day one
even though v1 is one pair.**

---

## 4. THE STRATEGY — THE STAGED WATERFALL

**This is the core of the spec.** The strategy is a sequential state machine. A setup
is only emitted when **every stage fires in order.** If any stage fails, there is no
setup — not a low-quality setup, *no setup*, and nothing is written to `setups.csv`.

**Higher timeframes always dominate lower ones.** A bullish 15m signal inside a
bearish daily context is noise, not a trade. The entire architecture exists to enforce
this.

```
STAGE 1: BIAS          What direction are we trading today? (daily decision)
   ↓
STAGE 2: DRAW          Where is price going? (the target must exist)
   ↓
STAGE 3: LEVEL         Where will we look for entry? (marked in advance)
   ↓
STAGE 4: GATE          Price arrives at the level + session/time rules
   ↓
STAGE 5: CONFIRM 15m   Is the level actually rejecting?
   ↓
STAGE 6: DISPLACE 5m   Has the move actually started?
   ↓
STAGE 7: ENTRY         Enter on what the displacement left behind
   ↓
OUTCOME                Win / loss / R multiple
```

---

### STAGE 1 — BIAS (evaluated once per day, at the daily open)

Bias = the single direction we will trade today. **Signals in the opposite direction
are ignored entirely.** This is the highest-authority decision in the system.

Four inputs. Compute each, and store each **separately** in the output — we need to
test which ones actually matter.

**Input A — Yesterday's daily close was directional**
Use `body_ratio >= 0.5` (Section 3.7). A daily close that is bearish with body
dominance → bearish signal. A bearish close that is mostly upper wick → **not** a
bearish signal (it's a rejection).

**Input B — 4H gap persistence**
The move that created yesterday's close left an imprint on the 4H. If there is an
unfilled 4H FVG in the bias direction, bias persists.

Logic: *"Unless that gap is invalidated, we are still bearish."*

**Input C — An untaken draw exists** (see Stage 2)
If there is no target to reach for, bias is weak regardless of what the candles look
like. Price needs somewhere to go.

**Input D — Yesterday's invalidation (the flip signal)**
If a gap in the *prior* bias direction was INVALIDATED yesterday, that is strong
evidence the bias has **flipped**.

Worked example: we were bearish, we had a bearish 4H FVG, price closed above it and
killed it. That invalidating day will look strongly bullish, often engulfing. So today
opens **bullish**, and the dead bearish gap becomes an **inversion** — now a bullish
level, and the primary level to watch (Stage 3).

**Output of Stage 1:**
```python
{
  'direction': 'bear' | 'bull' | None,
  'input_a_daily_directional': bool,
  'input_b_htf_gap_persists': bool,
  'input_c_draw_exists': bool,
  'input_d_invalidation_flip': bool,
  'bias_score': int   # how many of A-D fired
}
```

If `direction is None` → **no trading today.** Stop. Next day.

> **Open research question (for Kiptoo and the data):** is bias a strict AND of all
> four inputs, or a score where 3-of-4 is enough? **Build it as a score.** Record all
> four flags separately. The ablation in Section 7 will tell us which inputs are
> load-bearing and which are decoration.

---

### STAGE 2 — DRAW (where is price going?)

The **draw** is the target — the thing price is gravitating toward. **A setup with no
draw is not a setup.** If there's nowhere for price to go, don't trade.

Two types of draw, and they are **equal rank**:

1. **Liquidity** — an untaken swing high or low
2. **Unfilled HTF FVG** — price returns to fill gaps

*Why equal rank:* they are the same object at different scales. A weekly FVG **is** a
4H swing low. Do not build a priority ladder between them.

**Selection rules:**
- Must be in the **bias direction** (bearish bias → the draw is below current price)
- **Recency: within the last week.** Must be visible on a daily chart.
- Pick the **nearest** qualifying draw. That is the target.

**High-value signal:** if yesterday moved *toward* the draw but did not reach it,
today's probability of reaching it is **higher**. Encode as a feature:
`approached_prior_day: bool`.

**Output:** `draw_price`, `draw_type` (`liquidity` | `fvg`), `draw_distance_atr`,
`approached_prior_day`

If no draw exists → **no trading today.**

---

### STAGE 3 — LEVEL (where we'll look for entry)

The **level** is where we expect price to reject before it moves toward the draw.
Marked **in advance**, before price gets there.

Candidate levels, in the bias direction:
- Tip of an unfilled HTF FVG (4H or 1H)
- A swing high/low (liquidity to be swept)
- **An inverted dead gap** (from Bias Input D — often the highest-priority level)

**Key structural insight — encode this:**
> The tip of a 4H FVG *is* a swing high on the 15m chart.

So when the 15m touches the 4H FVG tip, that **is** a liquidity sweep. A high gets
taken and immediately rejected → that high is now unlikely to be retaken. This is one
of the strongest signals in the strategy. Record `swept_tip: bool`.

**Output:** `level_price`, `level_type`, `level_tf`

---

### STAGE 4 — GATE (arrival + time)

**Two separate clocks. Do not conflate them.**

#### 4a. Level touch — ANY TIME
Price touching the level is a **price event**. It does not care about session. It can
happen at 02:00. It counts.

Record `sweep_time`.

#### 4b. Entry — **NEW YORK SESSION ONLY, 08:30–12:00 NY**

This is a **hard gate** on the entry, not the touch.

| Time (NY) | Action |
|---|---|
| Before 08:30 | **No entry.** Level may be touched; setup stays alive. |
| 08:30 – 12:00 | **Entry window.** 09:00–12:00 is prime. |
| After 12:00 | **Setup expires.** No entry. |

**Why:** the NY session is when bank volume enters. Volume is what actually moves price
to the places identified. A touch without volume behind it is a touch that means
nothing.

**Critical case (do not get this wrong):**
The level can be swept in **London**, displacement can happen in London, and NY comes
in, retraces, and *then* drops. **The setup is made in London; NY provides the entry.**
These are valid setups. Do not discard them.

#### 4c. Kill conditions
- **Draw already hit before entry** → day is dead. No trade. (This bounds the dataset:
  **max one setup per pair per day.**)
- **12:00 NY reached with no entry** → setup expires, log nothing.

#### 4d. News — **v1: do not encode**
News releases are unpredictable and cause slippage. Kiptoo avoids trading through them.
Encoding this properly requires an economic calendar (a second data source, not in
Dukascopy).

**v1 approach:** the 08:30 floor already excludes most US releases by construction —
that is when they land. Build without a calendar. Then examine losses in the test set
and check whether they cluster on release days. If they do, we go get calendar data.
If they don't, we saved a week of work. **Do not build the calendar integration
speculatively.**

**Make the whole session gate a toggle:** `SESSION_FILTER = True/False`. It is a
hypothesis, and we will test it (Section 7).

---

### STAGE 5 — CONFIRM (15-minute)

Price is at the level. Now: **is it actually rejecting?**

**Rule:** a body-dominant directional close on the 15m, in the bias direction.
- Section 3.7: `body_ratio >= 0.5` and correct direction
- May be **one candle or a sequence** (e.g. an engulfing pattern)
- **No Break of Structure required at this stage** — at 15m there may be no nearby
  swing to break

Bearish bias → we need a convincing bearish 15m close at the level.

If confirmation never comes → keep waiting until the 12:00 expiry.

---

### STAGE 6 — DISPLACE (5-minute) — **THE TRIGGER**

**This is the single most important gate in the system.**

Wait for a **strong directional push** on the 5m, in the bias direction. Use the
displacement definition from Section 3.6 (leaves an FVG **OR** body ≥ 1.5× the
20-bar average).

Displacement **leaves evidence behind**:
- An FVG
- An inversion (a counter-direction gap that just got broken)
- An order block
- A breaker
- Broken structure (BOS)

**These are not five different entry conditions. They are five artifacts of one event.**
The push is the trigger. The evidence is the entry level.

**Record `displacement_volume_ratio`** = tick volume of the displacement bar ÷ trailing
20-bar average volume.

> **This is a specific hypothesis from Kiptoo worth testing directly:** stop-outs
> cluster where displacement volume was weak. If true, this feature will be a strong
> predictor and should gate entries in v2.

---

### STAGE 7 — ENTRY, STOP, TARGET

**Entry:** the **origin edge** of whatever the displacement left — "where it started
from." The tip of the 5m/1m FVG, inversion, OB, or breaker. This is the price level
that price must return to touch.

**Stop:** the high (bearish setup) / low (bullish setup) **immediately before the
displacement.** In practice this is the day's extreme, because the sweep of the level
made it so.

**Target:** the **draw** (Stage 2). Secondary: minimum 1:3 risk-reward.

**Breakeven winrate at 1:3 is 25%.** Any result must beat 25% to mean anything at all.
This is the number every diagnostic gets compared against.

---

## 5. OUTPUT: `setups.csv`

One row per setup. This is the deliverable of the scanner and the input to everything
else.

| Column | Type | Notes |
|---|---|---|
| `pair` | str | |
| `date` | date | |
| **Bias (Stage 1)** | | |
| `bias_direction` | str | bull/bear |
| `bias_input_a_daily_directional` | bool | |
| `bias_input_b_htf_gap_persists` | bool | |
| `bias_input_c_draw_exists` | bool | |
| `bias_input_d_invalidation_flip` | bool | |
| `bias_score` | int | 0–4 |
| **Draw (Stage 2)** | | |
| `draw_type` | str | liquidity / fvg |
| `draw_distance_atr` | float | **ATR units** |
| `approached_prior_day` | bool | |
| **Level (Stage 3)** | | |
| `level_type` | str | fvg_tip / swing / inversion |
| `level_tf` | str | 4H / 1H |
| `swept_tip` | bool | |
| **Gate (Stage 4)** | | |
| `sweep_time` | time | NY — **can be London** |
| `sweep_session` | str | london / ny / asia |
| `entry_time` | time | NY — **must be 08:30–12:00** |
| `entry_hour` | int | |
| **Confirm / Displace (5–6)** | | |
| `confirm_type` | str | single / sequence |
| `displacement_type` | str | fvg / body / both |
| `displacement_strength_atr` | float | **ATR units** |
| `displacement_volume_ratio` | float | vs 20-bar avg |
| **Entry (Stage 7)** | | |
| `entry_kind` | str | FVG / INV / OB / BRK |
| `entry_price` | float | |
| `stop_price` | float | |
| `stop_distance_atr` | float | **ATR units** |
| `target_price` | float | |
| `rr_available` | float | |
| `grade` | str | A / B / C |
| **Hazard** | | |
| `opposing_gap_in_path` | bool | **see below — high value** |
| **Outcome** | | |
| `win` | bool | target hit before stop |
| `r_multiple` | float | |
| `bars_held` | int | |
| `mfe_after_stop` | bool | **see below — highest value** |

### The two columns that matter most

**`mfe_after_stop`** — for every **loss**: did price reach the target within N bars
*after* stopping us out? (Suggest N = 24 bars on 5m = 2 hours.)

Kiptoo's stated experience: *"the worst case is entering too early — price takes the
high, stops us, then goes lower. The direction was right; the entry came early."*

**If a large fraction of losses have `mfe_after_stop == True`, the bias engine is
working and the entry timing is the problem.** That changes what we build entirely —
the model's job becomes "did this *entry* survive," not "was this *read* correct."

**This single column may be worth more than the model.** Report it in the very first
summary table.

**`opposing_gap_in_path`** — is there an unfilled FVG in the *opposite* direction
sitting between entry and target?

Rationale: on the way to a bearish 4H gap, price may leave a bullish 1H gap behind.
Bias says ignore it as a *signal* — but it remains a **hazard**. Price may retrace into
it and take our stop before continuing down. Suspected to be a strong predictor of
stop-outs.

---

## 6. WHAT WE ARE **NOT** DOING

- ❌ **Not** training on chart images. Every concept here is OHLC arithmetic.
- ❌ **Not** feeding trading videos/transcripts to an LLM. Teaching material ≠ training data.
- ❌ **Not** building a live trading bot. This is a **research pipeline**.
- ❌ **Not** letting the model discover the rules. The rules are given. It scores them.
- ❌ **Not** implementing SMT / correlated-pair divergence in v1 (see Section 10).

---

## 7. THE CHECKPOINT — RUN THIS BEFORE ANY ML

**Do not train a model before completing this section.** These diagnostics determine
whether a model is worth building at all.

### 7.1 First — the setup count
Report the raw number of setups from the USDCAD 2020–2026 scan.

| Count | Meaning |
|---|---|
| < 100 | **Dataset too small.** Add pairs immediately before anything else. |
| 200–500 | **Expected range.** Small but workable. Plan for more pairs. |
| > 5,000 | **Something is broken.** The gates are not gating. Debug before proceeding. |

Expected: **~200–500** for a single pair, because the strategy is capped at one setup
per day (~1,500 trading days) and every gate cuts hard.

### 7.2 Second — `mfe_after_stop`
```
Of all LOSSES:
   mfe_after_stop == True   →  N  (___%)
```
Interpretation: high % → **direction is right, timing is wrong.** This reframes the
whole project. Report it first.

### 7.3 Third — the ablation table

**This replaces "does the model work?" as the central question.** Run the scanner
repeatedly with gates disabled and compare winrates against the **25% breakeven**:

| Config | Setups | Winrate | Avg R |
|---|---|---|---|
| **Full chain** (baseline) | | | |
| Drop draw requirement (Stage 2) | | | |
| Drop 4H gap persistence (Bias B) | | | |
| Drop session filter (Stage 4b) | | | |
| Drop 15m confirm (Stage 5) | | | |
| Bias = daily close only (A alone) | | | |

**How to read it:**
- A gate whose removal **doesn't hurt winrate** is not earning its keep → it is costing
  us trades for nothing.
- A gate whose removal **craters winrate** is validated → it is the edge.

**This table is the audit of the strategy.** It is worth more than the model, and it
comes for free before any ML.

### 7.4 Specific hypotheses to test in the same pass
- **Session:** do London-swept setups perform differently from NY-swept ones? (Kiptoo
  says both are valid. Verify.)
- **Volume:** do losses cluster at low `displacement_volume_ratio`? (Kiptoo's
  hypothesis. If true, this becomes a gate in v2.)
- **Hazard:** does `opposing_gap_in_path == True` predict stop-outs?

### 7.5 The decision
- **Full chain clears 25% meaningfully, ablations degrade it** → the strategy is real.
  **Build the model.**
- **Everything lands at ~25% regardless** → the rules as encoded add no measurable edge.
  **Do not build the model.** Instead ask: is the **encoding** wrong, or is the **belief**
  wrong? That is a real and valuable result — it is worth far more than a fake one.

---

## 8. THE MODEL (only after Section 7 passes)

### What it is
**Not** a price predictor. A **probability estimator.**

```
Input:  a setup that ALREADY PASSED every rule gate
Output: 0.41  ← "41% of historically similar setups hit target before stop"
```

At 1:3 RR, breakeven is 25%. So **0.41 → take it. 0.19 → skip it.**

### Setup
- **Model:** LightGBM or XGBoost. Small tabular data, ~20 features.
- **Split:** by TIME. Train 2020–2023. Test 2024–2026. **Never shuffle.**
- **Target:** `win` (binary)
- **Training time:** seconds to ~2 minutes. The bottleneck is data, not compute.

### The other output — arguably the bigger prize
**Feature importance.** The model ranks which of Kiptoo's beliefs actually predict
outcomes.

- Is `bias_input_b` (4H gap persistence) load-bearing, or decoration?
- Does `displacement_volume_ratio` predict survival?
- Is `draw_distance_atr` irrelevant? → stop caring about it

**This is the strategy, audited by data.** Some beliefs will survive. Some won't. Both
are useful.

### Honest expectations
1. The model **cannot conjure edge from nothing.** It only scores setups the rules
   found. If the rules have no edge, the model has no edge.
2. **There may be no edge.** FX is near-efficient. If the ablation table is flat at 25%,
   that's the answer.
3. **Only test-set performance counts.** Great 2020–2023 numbers mean nothing. Holding
   up on unseen 2024–2026 is the only signal.
4. **Live execution is a separate, later problem** (slippage, spread, fills).

---

## 9. TUNABLE PARAMETERS

Expose these as config, not magic numbers — Section 7 needs to sweep them.

| Parameter | Default | Notes |
|---|---|---|
| `SWING_WINDOW` | 5 | for OB/breaker detection |
| `BODY_RATIO_THRESHOLD` | 0.5 | directional-candle test |
| `DISPLACEMENT_MULTIPLIER` | 1.5 | × 20-bar avg body |
| `ATR_PERIOD` | 14 | |
| `DRAW_LOOKBACK` | 7 days | recency of the draw |
| `SESSION_START` / `SESSION_END` | 08:30 / 12:00 NY | |
| `MFE_LOOKAHEAD_BARS` | 24 | 5m bars after stop |
| `SESSION_FILTER` | True | toggle for ablation |
| `FAST_MODE` | True | limits 1m/5m to 2023+ for quick iteration |

---

## 10. KNOWN GAPS / v2

- **SMT divergence** — correlated pairs (EURUSD/GBPUSD) usually move together; when one
  makes a higher high and the other doesn't, that divergence is a signal. Real, and
  Kiptoo uses it. **Requires synchronized multi-pair state — a second engine.** Leave
  out of v1, but **scan all pairs from day one** so the data is sitting there when we
  add it.
- **Economic calendar / news filter** — see Stage 4d. Deliberately deferred.
- **Weekly timeframe** — not yet wired into the bias stack (currently 1D/4H/1H).
- **Re-entries / adding to winners** — Kiptoo does this; explicitly out of scope for v1.
- **Alternative target modes** — currently draw-based with a 1:3 minimum. Compare
  against pure-1:3 and next-HTF-FVG targets.

---

## 11. BUILD ORDER

1. **Data.** Pull USDCAD, six timeframes, 2020–2026. Normalize to NY time. **Verify DST
   handling.**
2. **Primitives.** FVG, lifecycle/grades, inversion, OB, breaker, displacement, ATR.
   Unit-test each on synthetic bars.
3. **`as_of()`.** Write it first. Route every HTF lookup through it. **This is not
   optional.**
4. **Waterfall.** Stages 1–7 as a state machine. Every gate toggleable.
5. **`setups.csv`.** Full schema from Section 5.
6. **STOP. Run Section 7.** Report the setup count, `mfe_after_stop`, and the ablation
   table.
7. **Only then** — model (Section 8).

---
 
## 12. QUESTIONS TO SEND BACK TO KIPTOO

These are genuinely ambiguous and the code cannot guess. Ask before implementing:

1. **Bias: AND or score?** Do all four inputs need to fire, or is 3-of-4 enough? (Build
   as a score, but Kiptoo's instinct is worth capturing.)
2. **Draw selection:** if there are two valid draws (a low *and* an unfilled FVG) at
   different distances, is it always the nearest? Or does the type break the tie?
3. **Sweep definition:** does the level touch require a **wick** touch, or a **close**
   inside the level?
4. **Multi-level:** if price sweeps a 1H level and a 4H level on the same day, is that
   one setup or two? (Current spec assumes one setup/day max — confirm.)
