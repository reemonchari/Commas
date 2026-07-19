What dukascopy-python actually is
Dukascopy is a Swiss bank/broker that publishes its entire historical price feed for free on a public server — no account, no API key. The raw data is stored as compressed binary files (.bi5), one file per instrument per hour, containing every individual tick (each bid/ask quote change), going back to ~2003 for the major forex pairs.

pip install dukascopy-python gives you a library that hides all that plumbing. When you call it, it:

Works out which hourly files cover your requested date range
Downloads them via HTTP from Dukascopy's data server
Decompresses (LZMA) and parses the binary tick records
Aggregates the ticks into OHLCV bars at whatever interval you ask for
Hands you a pandas DataFrame indexed by UTC timestamp with open/high/low/close/volume columns
Why it's the right fit for this scanner specifically
Wick precision. Because bars are built from raw ticks, the highs and lows are the true extremes — not a broker's rounded feed. Your liquidity module lives and dies on exact wick levels (equal highs/lows, sweep detection), so this matters more for you than for most projects.
Bid vs ask is explicit. You choose OFFER_SIDE_BID or OFFER_SIDE_ASK. Most charting platforms show bid; sweeps of highs technically happen on ask. Being able to control this is unusual for a free source.
Any interval. It can aggregate straight to 5m, 15m, 1H, 4H — matching your Timeframe enum exactly. Though the cleaner approach for you: fetch M5 only and build M15/H1/H4 with your own resample() in timeframes.py, so all four series are guaranteed to be consistent with each other and flow through your anti-lookahead gate.
Free and deep. Years of history for EURUSD, GBPUSD, gold, indices, etc. — enough to backtest the whole pipeline properly, which yfinance can't do at 5-minute resolution (it caps intraday history at ~60 days).
How we'd use it
Usage looks like this:


from datetime import datetime
import dukascopy_python
from dukascopy_python.instruments import INSTRUMENT_FX_MAJORS_EUR_USD

df = dukascopy_python.fetch(
    instrument=INSTRUMENT_FX_MAJORS_EUR_USD,
    interval=dukascopy_python.INTERVAL_MIN_5,
    offer_side=dukascopy_python.OFFER_SIDE_BID,
    start=datetime(2025, 6, 1),
    end=datetime(2025, 7, 1),
)
# df: UTC-indexed DataFrame with open, high, low, close, volume
In the project, that becomes a small scanner/data_loader.py (or data/ module) that:

Fetches M5 for a symbol/date range and caches it to a local parquet file — downloads are the slow part (one HTTP request per hour of tick data), so you download once and reload instantly afterwards
Converts DataFrame rows into your Candle(timestamp, open, high, low, close, volume) objects
Feeds them into resample() to produce the M15/H1/H4 series and hands all four to the multi-timeframe engine
Then main.py gets a second entry point: instead of build_demo_candles(), it runs the pipeline over real EURUSD data.

Two caveats to be aware of: markets close over the weekend, so there are gaps in the series (your resampler and swing logic already handle sequential candles, but "no candle for 48 hours" is a case worth a test), and everything is in UTC/GMT — fine for the scanner, just something to remember when comparing against a broker chart in another timezone (ICT killzone times will need converting from New York time to UTC).



















PHASE2_BUILD_SPEC.md is written and ready to hand to Sonnet. What it contains and the calls I made:

All eight domain rulings recorded as authoritative in Section 0.1 — the four from Phase 1 (strict-AND bias, liquidity-beats-FVG, wick-touch, one setup/day) plus your four new ones (nearest-target-with-RR-extension, rejection-suffices-on-15m with BOS as a recorded bonus flag, 08:30 configurable entry window, 4H-over-1H levels with inversions outranking both). The acceptance criteria require at least one test per ruling that would fail if the ruling were violated, so they can't silently drift.

Six new modules + one orchestrator: timeframes.py (the multi-timeframe engine with as_of() — built first, since it's the anti-lookahead gate everything depends on), breaker_detector.py (which you named and the repo lacked entirely), daily_bias.py (your four-input engine), draw_detector.py (untaken prior-day/week lows), level_marker.py (4H gap tips, the "4H tip is a 15m high" linkage), setup_state_machine.py (the day-runner: sweep-anytime, London-sweep-NY-entry valid, retrace-touch entry, kill conditions, outcome labeling with mfe_after_stop), plus setups_writer.py and waterfall.py. Only three surgical edits to existing files — the nine Phase 1 modules and their 59 tests stay untouched and must stay green.

Scope decisions worth knowing:

No real data this pass. The demo uses a deterministic synthetic 1m series resampled up to all six timeframes, scripted to reproduce your exact narrative: day-1 untaken low, day-2 bearish daily leaving a 4H gap, day-3 London sweep → 15m rejection → 5m displacement → 09:15 NY entry → sell-off through the low. Dukascopy, multi-pair, the diagnostics gate, and ML are all Phase 3.
One new dependency allowed: backports.zoneinfo, because the venv is Python 3.8 and your session logic needs real DST-aware New York time — the spec pins where the import shim lives so it doesn't spread.
The waterfall is specced as a gate, not a scorer — per the handoff spec's core principle, a row exists only because every stage fired; the Phase 1 0–100 score stays out of it.
Conservative outcome rule made explicit: a bar that hits both stop and target counts as a loss.
displacement_volume_ratio is in the schema now (zeroed on synthetic data) so your volume hypothesis is testable the moment real data arrives.
The spec ends with a build order and a hard "done" definition, including a grep-level check that no Phase 2 code bypasses as_of() — the lookahead bug is the one failure mode that would make every downstream result worthless, so it gets the most guardrails.













Summary
Phase 2 is complete. Built on top of the untouched Phase 1 primitives:

New engine: scanner/timeframes.py — Timeframe enum, MultiTimeframeData with the as_of() anti-lookahead gate (the foundation everything else depends on), and resample().

Six new modules:

breaker_detector.py — failed impulse legs → breaker blocks
daily_bias.py — the four-input strict-AND bias engine (ruling 1)
draw_detector.py — untaken lows/highs and HTF gaps, liquidity-before-FVG ordering (ruling 2), including raw prior-day/week lows alongside fractal swings
level_marker.py — 4H-first/1H-fallback level selection with inversion priority (ruling 8)
setup_state_machine.py — the full Stage 4-7 day-runner: wick-touch sweeps (ruling 3), rejection-only 15m confirmation (ruling 6), session-gated entry (ruling 7), RR-extension targeting (ruling 5), and outcome labeling including mfe_after_stop
setups_writer.py — CSV serialization
waterfall.py — orchestrates all of the above into WaterfallScanner
Surgical edits: models.py (FVG.tip, six new dataclasses), config.py (session/draw/level config), trade_evaluator.py (draw-based targeting, opposing_gap_in_path hazard flag).

134 tests pass (up from 79 Phase 1), and demo_waterfall.py reproduces your exact trading narrative end-to-end: day 1 sets an untaken low, day 2's bearish close both invalidates an earlier gap (Input D) and leaves a fresh one (Input B), day 3 sweeps the resulting level in London, confirms on 15m, displaces on 5m, enters at 09:15 NY, and wins with RR≈13.9.

Two real bugs surfaced and got fixed during testing (not just data-construction mistakes): a lookahead violation in draw_distance_atr (was reading the full D1 series instead of as_of), and a zone-matching bug in the state machine that only checked the first displacement candidate instead of iterating all candidates for a valid zone.