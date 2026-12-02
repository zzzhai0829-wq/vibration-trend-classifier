# Vibration Trend Classifier

[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/zzzhai0829-wq/vibration-trend-classifier/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/zzzhai0829-wq/vibration-trend-classifier/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Reads an irregularly sampled vibration series and identifies its underlying
trend, estimating the start of any lasting or temporary change.

## What it classifies

Given timestamps (elapsed days) and vibration amplitudes, the solver
outputs one of five labels plus an onset time for a change:

- `sustained_rise` — the baseline keeps rising through the end of the
  series (linear, accelerating, two-stage, or slowing but still rising).
- `step_stable` — a persistent step up to a higher plateau (abrupt, across
  an inactive period, or along a finite ramp).
- `spike_recovery` — a genuine multi-reading, multi-day elevation that
  peaks and then recovers fully or mostly toward the earlier baseline.
- `no_change` — the baseline is essentially unchanged (negligible drift;
  temporary effects alone do not count).
- `insufficient_data` — too few active readings (rule A: fewer than 15) or
  too short an active span (rule B: under 14 days), or a clear upward
  departure only at the very end with 2–5 elevated readings (rule C).

## How it works

Pure Python 3 standard library, deterministic, no dependencies:

1. **Floor detection** — inactive periods log very low "floor" readings;
   the largest log-gap in the sorted values separates them from active
   readings.
2. **Glitch removal** — isolated sensor spikes (a single reading far from
   both neighbouring medians while the two sides agree) are dropped.
3. **Robust smoothing** — a rolling median plus a MAD-based noise estimate
   absorbs daily/weekly cycles, heavy tails and time-correlated noise.
4. **Changepoint scan** — the best single split by two-sample t-statistic
   on the smoothed series, with confirmation rules (enough readings and
   span before and after onset) and rule-C tail handling.
5. **Shape classification** — a bounded elevation that returns to the old
   level is a spike; a post-change trend that keeps climbing is a rise;
   a plateau is a step.
6. **Onset estimation** — step: midpoint-level crossing walked back from
   the split; rise: sustained threshold crossing, or a robust line fit
   extrapolated back to the pre-change level when the rise is slow and
   steady; spike: earliest sustained crossing of a low threshold.

Restart transients (a brief decaying bump after a long gap), returns to an
earlier high regime, and lone glitches are not treated as changes.

## How to run

```sh
python3 main.py
```

The program takes no arguments. It reads a UTF-8 JSON line from each `.in`
file in the input directory and writes a UTF-8 JSON line to the matching
`.out` file in the output directory, same stem. Directories come from the
`MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR` environment variables, then
command-line arguments, then the defaults `/input` and `/output`.

Input JSON: `{"timestamps": [...], "values": [...]}` (equal-length arrays,
4–30000 readings, times in elapsed days, values positive amplitudes).

Output JSON: `{"label": "<one of the five labels>", "onset_time": <number or null>}`
— `onset_time` is a finite time within the input range for a change label,
and `null` otherwise.

The program never exits non-zero on bad input: an unreadable or invalid
file still produces a valid fallback output (`insufficient_data`).

## Verification

- Kit dev examples: 8/8 pass with the reference checker.
- Synthetic hidden-case-style tests (steps, rises, spikes, gaps, glitches,
  restart transients, rule-C tails, insufficient data): 22/23 pass — the
  one miss is a 0.8%-per-day linear rise whose onset is at the detection
  limit of the noise.
- 30,000-reading series: ~0.25 s per case (limit 1.2 s).
