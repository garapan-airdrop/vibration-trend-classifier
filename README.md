# Vibration Trend Classifier

Classifies an irregularly sampled vibration series and estimates when its
baseline changed. Reads one JSON line `{"timestamps": [...], "values": [...]}`
from a `.in` file in `MAKEFUN_INPUT_DIR` (default `/input`) and writes one
JSON line `{"label": ..., "onset_time": ...}` to the matching `.out` file in
`MAKEFUN_OUTPUT_DIR` (default `/output`).

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`. Onset is the midpoint between the last active reading
before the departure and the first active reading of it.

## Method

Log-transformed values, in log space:

1. **Floor split** — inactive (near-zero) readings are separated from active
   ones at the largest gap in the lower 60% of sorted log-values, when the
   split is real (low group interleaved in time with the high group, or the
   low group is diffuse).
2. **Glitch removal** — a reading deviating >0.5 dex from the median of its
   neighbours, with both neighbours normal, is dropped for shape analysis
   (consecutive step/ramp readings are kept).
3. **Rules A/B** — fewer than 15 active readings, or an active span under
   14 days, is `insufficient_data`.
4. **Baseline** — double-trimmed median of the first readings (top quarter
   and bottom tenth dropped); adaptive threshold `min(0.25, max(0.06,
   3×MAD))`.
5. **Departure scan** — rolling median (window 5); a departure fires on two
   consecutive smoothed values above baseline + threshold. A brief
   episode (<1 day, ≤3 readings) is a restart transient and is skipped.
   The run's start is found by walking back (within 14 days) to the first
   smoothed value above baseline + 0.9×threshold whose elevation holds
   until the firing index.
6. **Shape** — post-onset thirds: recovered → `spike_recovery`; still
   rising → `sustained_rise`; otherwise `step_stable`.
7. **Confirmation** — a change needs ≥6 readings spanning ≥10 days before
   onset and ≥7 readings spanning ≥14 days on/after it; a 2–5 reading
   elevated tail is `insufficient_data`.

Python 3.13 standard library only; deterministic (identical bytes on
repeat runs). 30,000 readings run in ~0.2 s, well under the 1.2 s/case cap.

## Local tests

8/8 public dev examples pass (worst onset error 0.81 days) and 11/11
synthetic stress cases pass (flat, linear rise, step, spike, too-few,
too-short, 2–5 reading tail, transient, step without floor, minimum
input, 30k readings).
